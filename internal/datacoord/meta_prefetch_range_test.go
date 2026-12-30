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

package datacoord

import (
	"context"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus/internal/datacoord/index"
	"github.com/milvus-io/milvus/internal/datacoord/meta"
	tikvkv "github.com/milvus-io/milvus/internal/kv/tikv"
	"github.com/milvus-io/milvus/internal/metacache"
	"github.com/milvus-io/milvus/internal/metastore"
	dccatalog "github.com/milvus-io/milvus/internal/metastore/kv/datacoord"
	"github.com/milvus-io/milvus/internal/metastore/model"
	"github.com/milvus-io/milvus/pkg/v3/kv"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
	"github.com/milvus-io/milvus/pkg/v3/util/tikv"
)

type prefetchWalkCounter struct {
	kv.MetaKv
	mu    sync.Mutex
	walks map[string][]int
}

func (c *prefetchWalkCounter) WalkWithPrefixInRanges(ctx context.Context, prefix string, bounds []string, size int, fn func(int, []byte, []byte) error) error {
	c.mu.Lock()
	c.walks[prefix] = append(c.walks[prefix], len(bounds)+1)
	c.mu.Unlock()
	return c.MetaKv.(kv.RangeWalker).WalkWithPrefixInRanges(ctx, prefix, bounds, size, fn)
}

func TestMetaPrefetchRangeScans(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	cfg := &Params.MetaStoreCfg
	defer cfg.ParallelScanRanges.SwapTempValue(cfg.ParallelScanRanges.SwapTempValue("8"))
	// Normalize concurrency must not limit the number of scan ranges.
	defer cfg.ReadConcurrency.SwapTempValue(cfg.ReadConcurrency.SwapTempValue("2"))
	defer cfg.PaginationSize.SwapTempValue(cfg.PaginationSize.SwapTempValue("4"))
	client := tikv.SetupLocalTxn()
	defer client.Close()
	defer tikvkv.BeginRecovery(client)()
	const root = "test/meta/dc"
	kv := &prefetchWalkCounter{MetaKv: tikvkv.NewTiKV(client, root), walks: make(map[string][]int)}
	catalog := dccatalog.NewCatalog(kv, root)
	store := metacache.NewMetaStore(catalog, metacache.WithChunkManagerRootPath("files"))
	ids := []int64{20, 1, 2, 11, 3, 100, 8, 9, 6, 5, 4, 7}
	for _, id := range ids {
		for n := int64(1); n <= 5; n++ {
			seg := &datapb.SegmentInfo{
				ID: id*10 + n, CollectionID: id, PartitionID: 1, State: commonpb.SegmentState_Flushed,
				ManifestPath: "manifest", TextStatsLogs: map[int64]*datapb.TextIndexStats{101: {FieldID: 101, BuildID: 7, Version: 1, Files: []string{"file1"}}},
			}
			require.NoError(t, catalog.Update(ctx, metastore.AddSegment(seg)...))
		}
		idx := &model.SegmentIndex{CollectionID: id, PartitionID: 1, SegmentID: id*10 + 1, IndexID: 1, BuildID: 10000 + id, IndexSerializedSize: 100}
		require.NoError(t, catalog.Update(ctx, metastore.SaveSegmentIndex(idx)))
		for indexID := int64(1); indexID <= 3; indexID++ {
			require.NoError(t, catalog.Update(ctx, metastore.SaveIndex(&model.Index{
				CollectionID: id, IndexID: indexID, FieldID: 100 + indexID,
			})))
		}
	}

	// Field indexes are listed globally. GC still needs the tombstone for
	// collection 10 even though RootCoord no longer lists it.
	require.NoError(t, catalog.Update(ctx, metastore.SaveIndex(&model.Index{
		CollectionID: 10, IndexID: 9, IsDeleted: true,
	})))

	// Missing collection 10 sorts between the requested IDs. Its stale
	// records and non-canonical spellings of 1 must not even be decoded.
	prefixes := []string{"datacoord-meta/s/", "datacoord-meta/binlog/", "datacoord-meta/deltalog/", "datacoord-meta/statslog/", "datacoord-meta/bm25log/", "segment-index/"}
	for _, prefix := range prefixes {
		for _, id := range []string{"10", "01", "+1"} {
			require.NoError(t, kv.Save(ctx, prefix+id+"/1/1", "\xff"))
		}
	}
	p := startMetaPrefetch(ctx, catalog, store, append(ids, 1))
	defer p.close()
	require.NoError(t, store.LoadFromRecovery(ctx, nil, p.segments))
	indexMeta, err := p.index.Await()
	require.NoError(t, err)
	require.Equal(t, []int{8}, kv.walks["field-index/"])
	require.Len(t, indexMeta.Indexes, len(ids)+1)
	deleted := indexMeta.GetDeletedIndexes()
	require.Len(t, deleted, 1)
	require.EqualValues(t, 10, deleted[0].CollectionID)
	require.EqualValues(t, 9, deleted[0].IndexID)
	require.Len(t, store.GetAllSegments(), len(ids)*5)
	for _, id := range ids {
		require.Len(t, indexMeta.Indexes[id], 3)
		for indexID := int64(1); indexID <= 3; indexID++ {
			require.Equal(t, 100+indexID, indexMeta.Indexes[id][indexID].FieldID)
		}
		require.Len(t, store.GetSegments(id), 5)
		seg, ok := store.GetSegment(id*10 + 1)
		require.True(t, ok)
		require.Contains(t, seg.GetTextStatsLogs()[101].GetFiles()[0], "files/")
		idx, ok := indexMeta.GetIndexJob(10000 + id)
		require.True(t, ok)
		require.Equal(t, id, idx.CollectionID)
		require.False(t, idx.ManifestPublished)
		require.Equal(t, 100*Params.DataCoordCfg.IndexMemSizeEstimateMultiplier.GetAsUint64(), idx.IndexMemSize)
	}
	for _, prefix := range prefixes {
		require.Equal(t, []int{8}, kv.walks[prefix], prefix)
	}
}

func TestMetaPrefetchRangeErrorsAndRetry(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	kv := meta.NewMetaMemoryKV()
	catalog := dccatalog.NewCatalog(kv, "")
	store := metacache.NewMetaStore(catalog)
	ids := []int64{2, 1}
	require.NoError(t, catalog.Update(ctx, metastore.AddSegment(&datapb.SegmentInfo{ID: 10, CollectionID: 1, PartitionID: 1})...))
	for _, key := range []string{"datacoord-meta/s/2/1/2", "datacoord-meta/statslog/2/1/2/101"} {
		require.NoError(t, kv.Save(ctx, key, "\xff"))
		require.ErrorContains(t, store.LoadFromCatalog(ctx, ids, nil), key)
		require.Empty(t, store.GetAllSegments())
		require.NoError(t, kv.Remove(ctx, key))
	}
	require.NoError(t, store.LoadFromCatalog(ctx, ids, nil))
	require.Len(t, store.GetAllSegments(), 1)
	for _, key := range []string{"segment-index/2/1/2/3", "field-index/3/1"} {
		require.NoError(t, kv.Save(ctx, key, "\xff"))
		m, err := index.NewIndexMeta(ctx, catalog, ids)
		require.ErrorContains(t, err, key)
		require.Nil(t, m)
		require.NoError(t, kv.Remove(ctx, key))
	}
}

type compactedIndexKV struct {
	kv.MetaKv
	stale []byte
}

func (c *compactedIndexKV) WalkWithPrefixInRanges(_ context.Context, prefix string, _ []string, _ int, visit func(int, []byte, []byte) error) error {
	if err := visit(0, []byte(prefix+"1/10"), c.stale); err != nil {
		return err
	}
	c.stale = nil
	return kv.ErrCompacted
}

func TestFieldIndexRecoveryDiscardsCompactedRanges(t *testing.T) {
	cfg := &Params.MetaStoreCfg
	defer cfg.ParallelScanRanges.SwapTempValue(cfg.ParallelScanRanges.SwapTempValue("2"))
	stale, err := metastore.IndexType.Marshal(&model.Index{CollectionID: 1, IndexID: 10})
	require.NoError(t, err)
	store := &compactedIndexKV{MetaKv: meta.NewMetaMemoryKV(), stale: stale}
	catalog := dccatalog.NewCatalog(store, "")
	current := &model.Index{CollectionID: 2, IndexID: 20}
	require.NoError(t, catalog.Update(t.Context(), metastore.SaveIndex(current)))
	batches, err := metastore.ListIndexesForRecovery(t.Context(), catalog, []int64{1, 2})
	require.NoError(t, err)
	require.Nil(t, store.stale, "the range scan must have returned the stale record before compaction")
	require.Equal(t, [][]*model.Index{{current}}, batches)
}

func TestMetaPrefetchMixedSegmentLogs(t *testing.T) {
	ctx := context.Background()
	kv := meta.NewMetaMemoryKV()
	catalog := dccatalog.NewCatalog(kv, "")
	logs := func(id int64) []*datapb.FieldBinlog {
		return []*datapb.FieldBinlog{{FieldID: 101, Binlogs: []*datapb.Binlog{{LogID: id, LogSize: 123, EntriesNum: 1}}}}
	}
	legacy := &datapb.SegmentInfo{ID: 1, CollectionID: 1, PartitionID: 1, Binlogs: logs(1), Deltalogs: logs(2), Statslogs: logs(3), Bm25Statslogs: logs(4)}
	manifest := &datapb.SegmentInfo{ID: 2, CollectionID: 2, PartitionID: 1, ManifestPath: "manifest", NumOfRows: 10}
	for _, seg := range []*datapb.SegmentInfo{legacy, manifest} {
		require.NoError(t, catalog.Update(ctx, metastore.AddSegment(seg)...))
	}
	store := metacache.NewMetaStore(catalog)
	require.NoError(t, store.LoadFromCatalog(ctx, []int64{1, 2}, nil))
	for _, id := range []int64{1, 2} {
		want, err := metastore.ListSegments(ctx, catalog, id, "")
		require.NoError(t, err)
		require.Len(t, want, 1)
		got, ok := store.GetSegment(id)
		require.True(t, ok)
		require.Truef(t, proto.Equal(want[0], got), "collection %d: want %v, got %v", id, want[0], got)
	}
}
