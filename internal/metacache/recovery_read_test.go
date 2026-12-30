// Licensed to the LF AI & Data foundation under one
// or more contributor license agreements. See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership. The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package metacache

import (
	"context"
	"fmt"
	"strconv"
	"strings"
	"testing"
	"time"
	"unsafe"

	"github.com/cockroachdb/errors"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/msgpb"
	tikvkv "github.com/milvus-io/milvus/internal/kv/tikv"
	"github.com/milvus-io/milvus/internal/metastore"
	dccatalog "github.com/milvus-io/milvus/internal/metastore/kv/datacoord"
	"github.com/milvus-io/milvus/internal/metastore/mocks"
	"github.com/milvus-io/milvus/pkg/v3/mlog"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
	"github.com/milvus-io/milvus/pkg/v3/util/conc"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
	"github.com/milvus-io/milvus/pkg/v3/util/tikv"
)

func expectListSegmentsCtx(catalog *mocks.GenericCatalog, collID any, fn func(context.Context, int64) ([]*datapb.SegmentInfo, error)) *mock.Call {
	prefix := any(mock.Anything)
	if id, ok := collID.(int64); ok {
		prefix = []string{strconv.FormatInt(id, 10)}
	}
	catalog.On("List", mock.Anything, mocks.TypeIn(
		metastore.InsertBinlogType, metastore.DeltaBinlogType,
		metastore.StatsBinlogType, metastore.BM25BinlogType,
	), prefix, mock.Anything).Return(metastore.ListResult{}, nil).Maybe()
	return catalog.On("List", mock.Anything, metastore.SegmentType, prefix, mock.Anything).
		Return(func(ctx context.Context, _ *metastore.ModelType, p []string, _ metastore.ListOptions) (metastore.ListResult, error) {
			id, err := strconv.ParseInt(p[0], 10, 64)
			if err != nil {
				return metastore.ListResult{}, err
			}
			segs, err := fn(ctx, id)
			return mocks.ListResultOf(segs), err
		})
}

func withReadConcurrency(t *testing.T, value string) {
	t.Helper()
	paramtable.Init()
	old := paramtable.Get().MetaStoreCfg.ReadConcurrency.SwapTempValue(value)
	t.Cleanup(func() {
		paramtable.Get().MetaStoreCfg.ReadConcurrency.SwapTempValue(old)
	})
}

func decodedCollectionSegment(t *testing.T, collID, segID int64, ch string) *datapb.SegmentInfo {
	t.Helper()
	seg := decodedSegment(t, segID, ch, "parquet")
	seg.CollectionID = collID
	seg.State = commonpb.SegmentState_Flushed
	return seg
}

func TestRecoveryRead_PrefetchesAllCollectionsBeforeNormalization(t *testing.T) {
	withReadConcurrency(t, "2")
	collectionIDs := []int64{1, 2, 3, 4, 5, 6}

	catalog := mocks.NewGenericCatalog(t)
	catalog.EXPECT().List(mock.Anything, metastore.ChannelCheckpointType, mock.Anything, mock.Anything).Return(
		mocks.ChannelCheckpointsResult(map[string]*msgpb.MsgPosition{
			"ch-1": {Timestamp: 100},
		}), nil,
	).Once()
	expectListSegmentsCtx(catalog, mock.Anything, func(_ context.Context, collID int64) ([]*datapb.SegmentInfo, error) {
		ch := fmt.Sprintf("by-dev-rootcoord-dml_0_%dv0", collID)
		seg := decodedCollectionSegment(t, collID, collID*10, ch)
		return []*datapb.SegmentInfo{seg}, nil
	}).Times(len(collectionIDs))

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	read := StartRecoveryRead(ctx, catalog, "", collectionIDs)
	defer read.Wait()

	// RootCoord has not supplied the collection schemas yet.
	require.NoError(t, read.await(ctx))
	for slot, id := range collectionIDs {
		require.Len(t, read.segments[slot], 1)
		require.Equal(t, id, read.segments[slot][0].GetCollectionID())
	}

	store := NewMetaStore(catalog)
	for _, collID := range collectionIDs {
		ch := strings.Clone(fmt.Sprintf("by-dev-rootcoord-dml_0_%dv0", collID))
		collectionsOf(store).Put(&CollectionInfo{
			ID:            collID,
			Schema:        fullNullCountsSchema(),
			VChannelNames: []string{ch},
		})
	}

	require.NoError(t, store.LoadFromRecovery(ctx, nil, read))
	for _, collID := range collectionIDs {
		seg, ok := store.GetSegment(collID * 10)
		require.True(t, ok)
		assert.Equal(t, map[int64]int64{102: 3}, seg.GetStats().GetNullCounts())
	}
	require.NotNil(t, store.GetChannelCheckpoint("ch-1"))
	assert.EqualValues(t, 100, store.GetChannelCheckpoint("ch-1").GetTimestamp())
}

func TestRecoveryRead_WaitsForAllCollectionsBeforeNormalization(t *testing.T) {
	withReadConcurrency(t, "2")
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	catalog := mocks.NewGenericCatalog(t)
	catalog.EXPECT().List(mock.Anything, metastore.ChannelCheckpointType, mock.Anything, mock.Anything).
		Return(mocks.ChannelCheckpointsResult(nil), nil).Once()

	// The first worker finishes collection 1 while collection 2 is blocked.
	slowStarted := make(chan struct{})
	releaseSlow := make(chan struct{})
	ch := strings.Clone("by-dev-rootcoord-dml_0_1v0")
	seg := decodedCollectionSegment(t, 1, 10, ch)
	mocks.ExpectListSegments(catalog, int64(1), []*datapb.SegmentInfo{seg}, nil).Once()
	expectListSegmentsCtx(catalog, int64(2), func(ctx context.Context, _ int64) ([]*datapb.SegmentInfo, error) {
		close(slowStarted)
		select {
		case <-releaseSlow:
			return []*datapb.SegmentInfo{{ID: 20, CollectionID: 2}}, nil
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}).Once()

	store := NewMetaStore(catalog)
	collectionsOf(store).Put(&CollectionInfo{ID: 1, Schema: fullNullCountsSchema(), VChannelNames: []string{ch}})
	read := store.StartRecoveryRead(ctx, []int64{1, 2})
	defer read.Wait()
	select {
	case <-slowStarted:
	case <-ctx.Done():
		t.Fatal("slow collection read did not start")
	}

	normalized := make(chan int64, 2)
	finishNormalization := make(chan struct{})
	load := conc.Go(func() (struct{}, error) {
		return struct{}{}, store.LoadFromRecovery(ctx, func(s *datapb.SegmentInfo) (*datapb.SegmentInfo, error) {
			normalized <- s.GetCollectionID()
			select {
			case <-finishNormalization:
				return s, nil
			case <-ctx.Done():
				return nil, ctx.Err()
			}
		}, read)
	})
	select {
	case id := <-normalized:
		cancel()
		t.Fatalf("normalized collection %d before all reads completed", id)
	case <-time.After(50 * time.Millisecond):
	}
	close(releaseSlow)
	// Both workers can normalize concurrently, but neither can publish yet.
	var started []int64
	for range 2 {
		select {
		case id := <-normalized:
			started = append(started, id)
		case <-ctx.Done():
			t.Fatal("normalization workers did not start")
		}
	}
	require.ElementsMatch(t, []int64{1, 2}, started)
	require.Empty(t, store.GetAllSegments())
	visible := store.(*metaStore).segments.Load()
	close(finishNormalization)
	require.NoError(t, load.Err())
	require.Zero(t, visible.len(), "installation must not populate the previously visible table")
	assert.Same(t, unsafe.StringData(ch), unsafe.StringData(seg.GetInsertChannel()))
	assert.Equal(t, map[int64]int64{102: 3}, seg.GetStats().GetNullCounts())
	require.Len(t, store.GetAllSegments(), 2)
}

func TestRecoveryRead_CancelAndWaitWithoutConsumer(t *testing.T) {
	withReadConcurrency(t, "2")

	started := make(chan struct{}, 2)
	catalog := mocks.NewGenericCatalog(t)
	catalog.EXPECT().List(mock.Anything, metastore.ChannelCheckpointType, mock.Anything, mock.Anything).RunAndReturn(
		func(ctx context.Context, _ *metastore.ModelType, _ []string, _ metastore.ListOptions) (metastore.ListResult, error) {
			<-ctx.Done()
			return metastore.ListResult{}, ctx.Err()
		},
	).Once()
	expectListSegmentsCtx(catalog, mock.Anything, func(ctx context.Context, _ int64) ([]*datapb.SegmentInfo, error) {
		started <- struct{}{}
		<-ctx.Done()
		return nil, ctx.Err()
	}).Times(2)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	read := StartRecoveryRead(ctx, catalog, "", []int64{1, 2, 3, 4, 5})
	for range 2 {
		select {
		case <-started:
		case <-time.After(5 * time.Second):
			t.Fatal("segment reads did not start")
		}
	}

	cancel()
	waited := conc.Go(func() (struct{}, error) {
		read.Wait()
		return struct{}{}, nil
	})
	select {
	case <-waited.Inner():
	case <-time.After(5 * time.Second):
		t.Fatal("RecoveryRead.Wait deadlocked after cancel without consumer")
	}
	require.ErrorIs(t, read.done.Err(), context.Canceled)
}

func TestRecoveryRead_NormalizerErrorDoesNotInstallPartialResults(t *testing.T) {
	sink := mlog.CaptureGlobalLogs(t, &mlog.Config{Level: "info"})
	withReadConcurrency(t, "1")
	catalog := mocks.NewGenericCatalog(t)
	catalog.EXPECT().List(mock.Anything, metastore.ChannelCheckpointType, mock.Anything, mock.Anything).
		Return(mocks.ChannelCheckpointsResult(map[string]*msgpb.MsgPosition{"ch-1": {Timestamp: 42}}), nil).Twice()
	ids := []int64{2, 1}
	expectListSegmentsCtx(catalog, mock.Anything, func(_ context.Context, id int64) ([]*datapb.SegmentInfo, error) {
		return []*datapb.SegmentInfo{{ID: id * 10, CollectionID: id, State: commonpb.SegmentState_Flushed}}, nil
	}).Times(2 * len(ids))

	store := NewMetaStore(catalog)
	read := store.StartRecoveryRead(t.Context(), ids)
	defer read.Wait()
	normErr := errors.New("bad segment")
	var normalized []int64
	err := store.LoadFromRecovery(t.Context(), func(seg *datapb.SegmentInfo) (*datapb.SegmentInfo, error) {
		normalized = append(normalized, seg.GetCollectionID())
		if seg.GetCollectionID() == 1 {
			return nil, normErr
		}
		return seg, nil
	}, read)
	require.ErrorIs(t, err, normErr)
	require.Equal(t, ids, normalized)
	require.Empty(t, store.GetAllSegments())
	require.Empty(t, store.GetChannelCheckpoints())

	require.NotContains(t, sink.String(), "metaStore LoadFromCatalog done")
	require.NotContains(t, sink.String(), "recovery metrics published")
	// A retry without prefetch uses the same normalization and install path.
	require.NoError(t, store.LoadFromCatalog(t.Context(), ids, nil))
	logs := sink.String()
	require.Equal(t, 1, strings.Count(logs, "metaStore LoadFromCatalog done"))
	for _, field := range []string{"waitForRead", "normalize", "install", "publishMetrics"} {
		require.Contains(t, logs, "["+field+"=")
	}
	require.Len(t, store.GetAllSegments(), len(ids))
	require.EqualValues(t, 42, store.GetChannelCheckpoint("ch-1").GetTimestamp())
}

func TestRecoveryRead_CancelWhileWaitingForReads(t *testing.T) {
	started := make(chan struct{})
	catalog := mocks.NewGenericCatalog(t)
	catalog.EXPECT().List(mock.Anything, metastore.ChannelCheckpointType, mock.Anything, mock.Anything).
		Return(mocks.ChannelCheckpointsResult(nil), nil).Once()
	expectListSegmentsCtx(catalog, int64(1), func(ctx context.Context, _ int64) ([]*datapb.SegmentInfo, error) {
		close(started)
		<-ctx.Done()
		return nil, ctx.Err()
	}).Once()

	readCtx, cancelRead := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancelRead()
	store := NewMetaStore(catalog)
	read := store.StartRecoveryRead(readCtx, []int64{1})
	defer read.Wait()
	loadCtx, cancelLoad := context.WithCancel(context.Background())
	defer cancelLoad()
	load := conc.Go(func() (struct{}, error) {
		return struct{}{}, store.LoadFromRecovery(loadCtx, nil, read)
	})
	select {
	case <-started:
	case <-readCtx.Done():
		t.Fatal("segment read did not start")
	}
	cancelLoad()
	require.ErrorIs(t, load.Err(), context.Canceled)
	require.ErrorIs(t, read.done.Err(), context.Canceled)
	require.NoError(t, readCtx.Err())
	require.Empty(t, store.GetAllSegments())
}

func TestRecoveryRead_CheckpointErrorSkipsNormalization(t *testing.T) {
	catalog := mocks.NewGenericCatalog(t)
	checkpointErr := errors.New("checkpoint read failed")
	catalog.EXPECT().List(mock.Anything, metastore.ChannelCheckpointType, mock.Anything, mock.Anything).
		Return(metastore.ListResult{}, checkpointErr).Once()
	mocks.ExpectListSegments(catalog, int64(1), []*datapb.SegmentInfo{{ID: 10, CollectionID: 1}}, nil).Maybe()
	store := NewMetaStore(catalog)
	err := store.LoadFromCatalog(t.Context(), []int64{1}, func(seg *datapb.SegmentInfo) (*datapb.SegmentInfo, error) {
		t.Error("unexpected normalization after failed checkpoint read")
		return seg, nil
	})
	require.ErrorIs(t, err, checkpointErr)
	require.Empty(t, store.GetAllSegments())
	require.Empty(t, store.GetChannelCheckpoints())
}

func TestRecoveryRead_CancelDuringNormalization(t *testing.T) {
	catalog := mocks.NewGenericCatalog(t)
	mocks.ExpectListSegments(catalog, int64(1), []*datapb.SegmentInfo{{ID: 10, CollectionID: 1}}, nil).Once()
	catalog.EXPECT().List(mock.Anything, metastore.ChannelCheckpointType, mock.Anything, mock.Anything).
		Return(mocks.ChannelCheckpointsResult(map[string]*msgpb.MsgPosition{"ch-1": {Timestamp: 42}}), nil).Once()
	store := NewMetaStore(catalog)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	err := store.LoadFromCatalog(ctx, []int64{1}, func(seg *datapb.SegmentInfo) (*datapb.SegmentInfo, error) {
		cancel()
		return seg, nil
	})
	require.ErrorIs(t, err, context.Canceled)
	require.Empty(t, store.GetAllSegments())
	require.Empty(t, store.GetChannelCheckpoints())
}

func TestRecoveryRead_CatalogErrorPropagates(t *testing.T) {
	withReadConcurrency(t, "2")

	catalogErr := errors.New("etcd unavailable")
	catalog := mocks.NewGenericCatalog(t)
	catalog.EXPECT().List(mock.Anything, metastore.ChannelCheckpointType, mock.Anything, mock.Anything).RunAndReturn(
		func(ctx context.Context, _ *metastore.ModelType, _ []string, _ metastore.ListOptions) (metastore.ListResult, error) {
			<-ctx.Done()
			return metastore.ListResult{}, ctx.Err()
		},
	).Once()
	mocks.ExpectListSegments(catalog, int64(1),
		[]*datapb.SegmentInfo{{ID: 10, CollectionID: 1, State: commonpb.SegmentState_Flushed}}, nil,
	).Maybe()
	mocks.ExpectListSegments(catalog, int64(2), nil, catalogErr).Once()
	expectListSegmentsCtx(catalog, mock.Anything, func(ctx context.Context, _ int64) ([]*datapb.SegmentInfo, error) {
		return nil, ctx.Err()
	}).Maybe()

	read := StartRecoveryRead(context.Background(), catalog, "", []int64{1, 2, 3, 4})
	defer read.Wait()

	store := NewMetaStore(catalog)
	err := store.LoadFromRecovery(context.Background(), nil, read)
	require.ErrorIs(t, err, catalogErr)
	assert.Empty(t, store.GetAllSegments())
}

func TestRecoveryRead_PreservesChunkManagerRootPath(t *testing.T) {
	withReadConcurrency(t, "2")

	catalog := mocks.NewGenericCatalog(t)
	mocks.ExpectListSegments(catalog, int64(1), []*datapb.SegmentInfo{{
		ID:           10,
		CollectionID: 1,
		PartitionID:  100,
		State:        commonpb.SegmentState_Flushed,
		TextStatsLogs: map[int64]*datapb.TextIndexStats{
			101: {FieldID: 101, BuildID: 7, Version: 1, Files: []string{"file1"}},
		},
	}}, nil).Once()
	catalog.EXPECT().List(mock.Anything, metastore.ChannelCheckpointType, mock.Anything, mock.Anything).Return(
		mocks.ChannelCheckpointsResult(map[string]*msgpb.MsgPosition{}), nil,
	).Once()

	store := NewMetaStore(catalog, WithChunkManagerRootPath("test-root"))
	read := store.StartRecoveryRead(context.Background(), []int64{1})
	defer read.Wait()

	require.NoError(t, store.LoadFromRecovery(context.Background(), nil, read))
	seg, ok := store.GetSegment(10)
	require.True(t, ok)
	files := seg.GetTextStatsLogs()[101].GetFiles()
	require.Len(t, files, 1)
	assert.True(t, strings.HasPrefix(files[0], "test-root/"), "expected text log path under test-root, got %q", files[0])
}

func TestRecoveryRead_PrefetchesAllRangesBeforeNormalization(t *testing.T) {
	withReadConcurrency(t, "32")
	ranges := &paramtable.Get().MetaStoreCfg.ParallelScanRanges
	defer ranges.SwapTempValue(ranges.SwapTempValue("8"))

	client := tikv.SetupLocalTxn()
	defer client.Close()
	defer tikvkv.BeginRecovery(client)()
	const root = "test/meta/prefetch"
	catalog := dccatalog.NewCatalog(tikvkv.NewTiKV(client, root), root)
	store := NewMetaStore(catalog)
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	ids := make([]int64, 65)
	for i := range ids {
		id := int64(len(ids) - i)
		ids[i] = id
		if id == 32 {
			continue // An empty collection keeps its slot.
		}
		for _, segID := range []int64{id*10 + 2, id*10 + 1} {
			seg := &datapb.SegmentInfo{CollectionID: id, ID: segID, ManifestPath: "manifest"}
			require.NoError(t, catalog.Update(ctx, metastore.AddSegment(seg)...))
		}
	}

	read := store.StartRecoveryRead(ctx, ids)
	defer read.Wait()
	require.NoError(t, read.await(ctx))
	for slot, id := range ids {
		if id == 32 {
			require.Empty(t, read.segments[slot])
			continue
		}
		require.Len(t, read.segments[slot], 2)
		require.Equal(t, id*10+1, read.segments[slot][0].GetID())
		require.Equal(t, id*10+2, read.segments[slot][1].GetID())
	}
	require.Empty(t, store.GetAllSegments())

	rejected := errors.New("invalid segment")
	err := store.LoadFromRecovery(ctx, func(*datapb.SegmentInfo) (*datapb.SegmentInfo, error) {
		return nil, rejected
	}, read)
	require.ErrorIs(t, err, rejected)
	require.Empty(t, store.GetAllSegments())

	require.NoError(t, store.LoadFromCatalog(ctx, ids, nil))
	require.Len(t, store.GetAllSegments(), 2*(len(ids)-1))
}

func TestRecoveryRead_TakeSegmentsMatchesInstalledVersions(t *testing.T) {
	client := tikv.SetupLocalTxn()
	defer client.Close()
	const root = "test/meta/recovered-versions"
	catalog := dccatalog.NewCatalog(tikvkv.NewTiKV(client, root), root)
	store := NewMetaStore(catalog)
	ctx := t.Context()
	// The catalog key includes the partition, while the installed table is
	// keyed by segment ID alone. Only its surviving version may be counted.
	for _, part := range []int64{10, 20} {
		seg := &datapb.SegmentInfo{CollectionID: 1, PartitionID: part, ID: 42, ManifestPath: "manifest"}
		require.NoError(t, catalog.Update(ctx, metastore.AddSegment(seg)...))
	}
	read := store.StartRecoveryRead(ctx, []int64{1})
	defer read.Wait()
	require.NoError(t, store.LoadFromRecovery(ctx, func(seg *datapb.SegmentInfo) (*datapb.SegmentInfo, error) {
		return &datapb.SegmentInfo{CollectionID: seg.CollectionID, ID: seg.ID, PartitionID: seg.PartitionID, NumOfRows: 99}, nil
	}, read))
	installed, ok := store.GetSegment(42)
	require.True(t, ok)
	require.EqualValues(t, 99, installed.GetNumOfRows())

	segments := read.TakeSegments()
	require.Nil(t, read.segments)
	for range 2 {
		count := 0
		for seg := range segments {
			require.Same(t, installed, seg)
			count++
		}
		require.Equal(t, 1, count)
	}
}
