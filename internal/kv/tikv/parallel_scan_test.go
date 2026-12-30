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

package tikv

import (
	"context"
	"fmt"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/bytedance/mockey"
	"github.com/pingcap/kvproto/pkg/kvrpcpb"
	"github.com/stretchr/testify/require"
	"github.com/tikv/client-go/v2/testutils"
	"github.com/tikv/client-go/v2/tikv"
	"github.com/tikv/client-go/v2/tikvrpc"
	"github.com/tikv/client-go/v2/txnkv"

	"github.com/milvus-io/milvus/pkg/v3/kv"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

type scanTestClient struct {
	tikv.Client
	hook func(*kvrpcpb.ScanRequest) *tikvrpc.Response
}

func (c *scanTestClient) SendRequest(ctx context.Context, addr string, req *tikvrpc.Request, timeout time.Duration) (*tikvrpc.Response, error) {
	if req.Type == tikvrpc.CmdScan && c.hook != nil {
		if resp := c.hook(req.Scan()); resp != nil {
			return resp, nil
		}
	}
	return c.Client.SendRequest(ctx, addr, req, timeout)
}

func newScanStore(t *testing.T, hook func(*kvrpcpb.ScanRequest) *tikvrpc.Response) *txnTiKV {
	t.Helper()
	var splits [][]byte
	for i := 1; i < 10; i++ {
		splits = append(splits, []byte(fmt.Sprintf("root/p/%d", i)))
	}
	return newScanStoreWithSplits(t, splits, hook)
}

func newScanStoreWithSplits(t *testing.T, splits [][]byte, hook func(*kvrpcpb.ScanRequest) *tikvrpc.Response) *txnTiKV {
	t.Helper()
	client, cluster, pd, err := testutils.NewMockTiKV("", nil)
	require.NoError(t, err)
	testutils.BootstrapWithMultiRegions(cluster, splits...)
	store, err := tikv.NewTestTiKVStore(client, pd, func(c tikv.Client) tikv.Client {
		return &scanTestClient{Client: c, hook: hook}
	}, nil, 0)
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, store.Close()) })
	return NewTiKV(&txnkv.Client{KVStore: store}, "root")
}

func newRecoveryScanStore(t *testing.T, hook func(*kvrpcpb.ScanRequest) *tikvrpc.Response) *txnTiKV {
	t.Helper()
	s := newScanStore(t, hook)
	t.Cleanup(BeginRecovery(s.txn))
	return s
}

// Seed one key per transaction. Multi-Region writes may leave asynchronous
// lock resolution racing with teardown of the mock store.
func seedScanStore(t *testing.T, s *txnTiKV, data map[string]string) {
	t.Helper()
	for key, value := range data {
		require.NoError(t, s.Save(t.Context(), key, value))
	}
}

func TestParallelScanRecoveryScope(t *testing.T) {
	ctx := t.Context()
	var version atomic.Uint64
	record := func(req *kvrpcpb.ScanRequest) *tikvrpc.Response {
		version.Store(req.Version)
		return nil
	}
	coord := newScanStore(t, record)
	other := newScanStore(t, record)
	scan := func(s *txnTiKV) uint64 {
		version.Store(0)
		_, _, err := s.LoadWithPrefix(ctx, "p/")
		require.NoError(t, err)
		require.NotZero(t, version.Load())
		return version.Load()
	}

	require.Equal(t, MaxSnapshotTS, scan(coord))
	func() {
		finish := BeginRecovery(coord.txn)
		defer finish()
		require.NotEqual(t, MaxSnapshotTS, scan(coord))
		require.NotEqual(t, MaxSnapshotTS, scan(NewTiKV(coord.txn, "root")))
		require.Equal(t, MaxSnapshotTS, scan(other))
	}()
	require.Equal(t, MaxSnapshotTS, scan(coord))
}

func TestParallelScanRecoveryDrainsBeforeGC(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	started := make(chan struct{})
	release := make(chan struct{})
	var serial atomic.Bool
	s := newScanStore(t, func(req *kvrpcpb.ScanRequest) *tikvrpc.Response {
		if req.Version == MaxSnapshotTS {
			serial.Store(true)
		} else if string(req.StartKey) == "root/p/" {
			close(started)
			select {
			case <-release:
			case <-ctx.Done():
			}
		}
		return nil
	})
	finish := BeginRecovery(s.txn)
	scanDone := make(chan error, 1)
	go func() {
		_, _, err := s.LoadWithPrefix(ctx, "p/")
		scanDone <- err
	}()
	select {
	case <-started:
	case <-ctx.Done():
		t.Fatal("snapshot scan did not start")
	}

	drained := make(chan struct{})
	go func() {
		finish()
		close(drained)
	}()
	unblock := sync.OnceFunc(func() { close(release) })
	defer unblock()
	require.Eventually(t, func() bool { return !recoveringClients.Contain(s.txn) }, time.Second, time.Millisecond)
	// New reads are serial even while a previous snapshot is still in flight.
	require.NoError(t, s.WalkWithPrefix(ctx, "p/", 2, func(_, _ []byte) error { return nil }))
	require.True(t, serial.Load())
	select {
	case <-drained:
		t.Fatal("recovery finished before the snapshot read returned")
	default:
	}
	unblock()
	require.NoError(t, <-scanDone)
	select {
	case <-drained:
	case <-ctx.Done():
		t.Fatal("recovery did not finish after the scan returned")
	}
}

func TestParallelScanSharedSnapshotAndOrder(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	updated := make(chan struct{})
	var mu sync.Mutex
	var versions []uint64
	s := newRecoveryScanStore(t, func(r *kvrpcpb.ScanRequest) *tikvrpc.Response {
		// Hold the last range until the first callback updates its key.
		if string(r.StartKey) == "root/p/9" {
			select {
			case <-updated:
			case <-ctx.Done():
			}
		}
		mu.Lock()
		defer mu.Unlock()
		versions = append(versions, r.Version)
		return nil
	})
	seedScanStore(t, s, map[string]string{
		"p": "outside", "p/0": "a", "p/1": "", "p/1a": "c", "p/1b": "d", "p/1c": "e", "p/7": "f", "p/9": "g", "p0": "outside",
	})
	var keys, values []string
	wrapped := kv.NewReliableWriteMetaKv(s)
	err := wrapped.WalkWithPrefix(ctx, "p/", 2, func(k, v []byte) error {
		keys = append(keys, string(k))
		values = append(values, string(v))
		if len(keys) == 1 {
			defer close(updated)
			return s.Save(ctx, "p/9", "changed")
		}
		return nil
	})
	require.NoError(t, err)
	require.Equal(t, []string{"root/p/0", "root/p/1", "root/p/1a", "root/p/1b", "root/p/1c", "root/p/7", "root/p/9"}, keys)
	// The last Region was read after the write, but belongs to the same
	// snapshot as the first Region and the multiple pages under p/1.
	require.Equal(t, []string{"a", "", "c", "d", "e", "f", "g"}, values)
	require.Greater(t, len(versions), 10)
	firstTS := versions[0]
	require.NotZero(t, firstTS)
	require.NotEqual(t, MaxSnapshotTS, firstTS)
	for _, ts := range versions {
		require.Equal(t, firstTS, ts)
	}

	versions = nil
	gotKeys, gotValues, err := wrapped.LoadWithPrefix(ctx, "p/")
	require.NoError(t, err)
	require.Equal(t, keys, gotKeys)
	require.Equal(t, []string{"a", "", "c", "d", "e", "f", "changed"}, gotValues)
	require.NotEmpty(t, versions)
	require.Greater(t, versions[0], firstTS)
	require.NotEqual(t, MaxSnapshotTS, versions[0])
	for _, ts := range versions {
		require.Equal(t, versions[0], ts)
	}
	keys, values, err = s.LoadWithPrefix(ctx, "missing/")
	require.NoError(t, err)
	require.Empty(t, keys)
	require.Empty(t, values)
}

func TestParallelScanTimestampFailure(t *testing.T) {
	var scans atomic.Int32
	s := newRecoveryScanStore(t, func(*kvrpcpb.ScanRequest) *tikvrpc.Response {
		scans.Add(1)
		return nil
	})
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	tso := mockey.Mock((*txnkv.Client).GetTimestamp).To(func(*txnkv.Client, context.Context) (uint64, error) {
		cancel()
		return 0, merr.ErrServiceUnavailable
	}).Build()
	defer tso.UnPatch()

	_, _, err := s.LoadWithPrefix(ctx, "p/")
	require.ErrorIs(t, err, context.Canceled)
	_, _, err = s.LoadWithPrefix(context.Background(), "p/")
	require.ErrorIs(t, err, merr.ErrIoFailed)
	require.Equal(t, 2, tso.Times())
	require.Zero(t, scans.Load())
}

func TestParallelScanPrefetchesOnePage(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	firstPage := make(chan struct{})
	secondPage := make(chan struct{})
	s := newRecoveryScanStore(t, func(req *kvrpcpb.ScanRequest) *tikvrpc.Response {
		k := string(req.StartKey)
		switch {
		case k == "root/p/1":
			close(firstPage)
		case k > "root/p/1" && k < "root/p/2":
			close(secondPage)
		}
		return nil
	})
	s.parallelScanConcurrency = 2
	seedScanStore(t, s, map[string]string{
		"p/0": "a", "p/1": "b", "p/1a": "c", "p/1b": "d",
	})
	var got []string
	err := s.WalkWithPrefix(ctx, "p/", 2, func(_, value []byte) error {
		got = append(got, string(value))
		switch string(value) {
		case "a":
			// Region 1 may fetch [b,c] but cannot hand it off yet.
			select {
			case <-firstPage:
			case <-ctx.Done():
				return ctx.Err()
			}
			select {
			case <-secondPage:
				t.Error("fetched a second page before the first was accepted")
			case <-time.After(50 * time.Millisecond):
			}
		case "b":
			// Once [b,c] has been accepted, fetching [d] may overlap decoding.
			select {
			case <-secondPage:
			case <-ctx.Done():
				return ctx.Err()
			}
		}
		return nil
	})
	require.NoError(t, err)
	require.Equal(t, []string{"a", "b", "c", "d"}, got)
}

func TestParallelScanIndependentConcurrency(t *testing.T) {
	const limit = 4
	// Hold each RPC open. Even on the same client and prefix, each scan
	// should reach its own limit. Its snapshot TS identifies the scan.
	arrived := make(chan uint64)
	release := make(chan struct{})
	s := newRecoveryScanStore(t, func(req *kvrpcpb.ScanRequest) *tikvrpc.Response {
		select {
		case arrived <- req.Version:
			<-release
		case <-release:
		}
		return nil
	})
	s.parallelScanConcurrency = limit

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	done := make(chan error, 2)
	var wg sync.WaitGroup
	defer wg.Wait()
	unblock := sync.OnceFunc(func() { close(release) })
	defer unblock()
	wg.Go(func() {
		_, _, err := s.LoadWithPrefix(ctx, "p/")
		done <- err
	})
	wg.Go(func() {
		done <- s.WalkWithPrefix(ctx, "p/", 2, func(_, _ []byte) error { return nil })
	})

	counts := make(map[uint64]int)
	for range 2 * limit {
		select {
		case ts := <-arrived:
			counts[ts]++
		case <-ctx.Done():
			t.Fatalf("timed out waiting for concurrent Region reads, counts by snapshot: %v", counts)
		}
	}
	require.Len(t, counts, 2)
	for _, n := range counts {
		require.Equal(t, limit, n)
	}
	select {
	case <-arrived:
		t.Fatal("a scan exceeded its own concurrency limit")
	case <-time.After(50 * time.Millisecond):
	}
	unblock()
	for range 2 {
		require.NoError(t, <-done)
	}
}

func TestParallelScanSingleWorker(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	s := newRecoveryScanStore(t, nil)
	s.parallelScanConcurrency = 1

	seedScanStore(t, s, map[string]string{
		"p/0": "a", "p/1": "b", "p/1a": "c", "p/1b": "d", "p/9": "e",
	})

	// Stop in the second Region, then run a full scan on the same client.
	var visited []string
	err := s.WalkWithPrefix(ctx, "p/", 2, func(k, _ []byte) error {
		visited = append(visited, string(k))
		if len(visited) == 2 {
			return merr.ErrServiceNotReady
		}
		return nil
	})
	require.ErrorIs(t, err, merr.ErrServiceNotReady)
	require.Equal(t, []string{"root/p/0", "root/p/1"}, visited)

	keys, values, err := s.LoadWithPrefix(ctx, "p/")
	require.NoError(t, err)
	require.Equal(t, []string{"root/p/0", "root/p/1", "root/p/1a", "root/p/1b", "root/p/9"}, keys)
	require.Equal(t, []string{"a", "b", "c", "d", "e"}, values)
}

func TestParallelScanStops(t *testing.T) {
	ctx := context.Background()
	s := newRecoveryScanStore(t, nil)
	data := map[string]string{}
	for i := range 10 {
		data[fmt.Sprintf("p/%d", i)] = "v"
	}
	seedScanStore(t, s, data)
	canceled, cancel := context.WithCancel(ctx)
	cancel()
	_, _, err := s.LoadWithPrefix(canceled, "p/")
	require.ErrorIs(t, err, context.Canceled)
	calls := 0
	err = s.WalkWithPrefix(ctx, "p/", 2, func(k, v []byte) error {
		calls++
		return merr.ErrServiceNotReady
	})
	require.ErrorIs(t, err, merr.ErrServiceNotReady)
	require.Equal(t, 1, calls)
	scanCtx, stop := context.WithCancel(ctx)
	defer stop()
	err = s.WalkWithPrefix(scanCtx, "p/", 2, func(k, v []byte) error {
		stop()
		return nil
	})
	require.ErrorIs(t, err, context.Canceled)
}

func TestParallelScanRegionFailure(t *testing.T) {
	s := newRecoveryScanStore(t, func(req *kvrpcpb.ScanRequest) *tikvrpc.Response {
		if string(req.StartKey) == "root/p/2" {
			return &tikvrpc.Response{Resp: &kvrpcpb.ScanResponse{Error: &kvrpcpb.KeyError{Abort: "scan failure"}}}
		}
		return nil
	})
	ctx := context.Background()
	require.NoError(t, s.Save(ctx, "p/0", "value"))
	keys, values, err := s.LoadWithPrefix(ctx, "p/")
	require.ErrorIs(t, err, merr.ErrIoFailed)
	require.ErrorContains(t, err, "scan failure")
	require.Nil(t, keys)
	require.Nil(t, values)
}

// Simulate a Region split and merge between PD planning and the first scan.
// The cached cuts cross live Regions and one cut is inside a live Region.
func TestParallelScanStaleRegionBounds(t *testing.T) {
	ctx := context.Background()
	s := newRecoveryScanStore(t, nil)
	seedScanStore(t, s, map[string]string{
		"p/0": "a", "p/1": "b", "p/4": "c", "p/4a": "d", "p/4b": "e", "p/9": "f", "p0": "outside",
	})
	var keys []string
	ts, err := s.scanTimestamp(ctx)
	require.NoError(t, err)
	err = s.walkRegions(ctx, [][]byte{[]byte("root/p/"), []byte("root/p/4a"), []byte("root/p0")}, ts, 2, func(k, v []byte) error {
		keys = append(keys, string(k))
		return nil
	})
	require.NoError(t, err)
	require.Equal(t, []string{"root/p/0", "root/p/1", "root/p/4", "root/p/4a", "root/p/4b", "root/p/9"}, keys)
}

// The end of "p/0" is exactly the start of the next Region. Both this
// prefix and one in the last Region should use MaxSnapshotTS.
func TestParallelScanSingleRegionUsesMaxSnapshotTS(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	s := newRecoveryScanStore(t, func(r *kvrpcpb.ScanRequest) *tikvrpc.Response {
		require.Equal(t, MaxSnapshotTS, r.Version)
		return nil
	})
	seedScanStore(t, s, map[string]string{"p/0": "a", "p/1": "b", "z": "last"})
	tso := mockey.Mock((*txnkv.Client).GetTimestamp).Return(uint64(0), merr.ErrServiceUnavailable).Build()
	defer tso.UnPatch()

	keys, values, err := s.LoadWithPrefix(ctx, "p/0")
	require.NoError(t, err)
	require.Equal(t, []string{"root/p/0"}, keys)
	require.Equal(t, []string{"a"}, values)
	var got []string
	for _, prefix := range []string{"p/1", "z"} {
		require.NoError(t, s.WalkWithPrefix(ctx, prefix, 2, func(_, v []byte) error {
			got = append(got, string(v))
			return nil
		}))
	}
	require.Equal(t, []string{"b", "last"}, got)
	require.Zero(t, tso.Times())
}

func TestParallelScanEarlyStopBeforePrefetchError(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	failed := make(chan struct{})
	var once sync.Once
	s := newRecoveryScanStore(t, func(req *kvrpcpb.ScanRequest) *tikvrpc.Response {
		if string(req.StartKey) == "root/p/2" {
			once.Do(func() { close(failed) })
			return &tikvrpc.Response{Resp: &kvrpcpb.ScanResponse{Error: &kvrpcpb.KeyError{Abort: "later failure"}}}
		}
		return nil
	})
	s.parallelScanConcurrency = 4

	seedScanStore(t, s, map[string]string{"p/0": "a", "p/1": "b"})
	var got []string
	err := s.WalkWithPrefix(ctx, "p/", 2, func(k, _ []byte) error {
		got = append(got, string(k))
		select {
		case <-failed:
			return merr.ErrServiceNotReady
		case <-ctx.Done():
			return ctx.Err()
		}
	})
	require.ErrorIs(t, err, merr.ErrServiceNotReady)
	require.Equal(t, []string{"root/p/0"}, got)
}

func TestParallelScanUnboundedPrefix(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	s := newRecoveryScanStore(t, nil)
	seedScanStore(t, s, map[string]string{"p/0": "a", "p/1": "b", "z": "last"})
	keys, _, err := NewTiKV(s.txn, "").LoadWithPrefix(ctx, "")
	require.NoError(t, err)
	require.Equal(t, []string{"root/p/0", "root/p/1", "root/z"}, keys)
}

func TestParallelScanFirstRegionLookupFailure(t *testing.T) {
	s := newRecoveryScanStore(t, nil)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	// PD lookup can lose the cancellation cause when reporting an error.
	lookup := mockey.Mock((*tikv.RegionCache).LocateKey).To(func(*tikv.RegionCache, *tikv.Backoffer, []byte) (*tikv.KeyLocation, error) {
		cancel()
		return nil, merr.ErrServiceUnavailable
	}).Build()
	defer lookup.UnPatch()

	_, _, err := s.LoadWithPrefix(ctx, "p/")
	require.ErrorIs(t, err, context.Canceled)
	require.NotErrorIs(t, err, merr.ErrIoFailed)

	_, _, err = s.LoadWithPrefix(context.Background(), "p/")
	require.ErrorIs(t, err, merr.ErrIoFailed)
}

func TestParallelScanRangeLookupFailure(t *testing.T) {
	ctx := context.Background()
	s := newRecoveryScanStore(t, nil)
	seedScanStore(t, s, map[string]string{"p/0": "a", "p/1": "b", "p/9": "c"})
	// Only the optional batch lookup fails. The SDK can still locate
	// individual Regions as the iterator reaches them.
	lookup := mockey.Mock((*tikv.RegionCache).LocateKeyRange).Return(nil, merr.ErrServiceUnavailable).Build()
	defer lookup.UnPatch()

	var got []string
	err := s.WalkWithPrefix(ctx, "p/", 2, func(k, _ []byte) error {
		got = append(got, string(k))
		return merr.ErrServiceNotReady
	})
	require.ErrorIs(t, err, merr.ErrServiceNotReady)
	require.Equal(t, []string{"root/p/0"}, got)

	keys, values, err := s.LoadWithPrefix(ctx, "p/")
	require.NoError(t, err)
	require.Equal(t, []string{"root/p/0", "root/p/1", "root/p/9"}, keys)
	require.Equal(t, []string{"a", "b", "c"}, values)
	require.Equal(t, 2, lookup.Times())
}

func TestParallelScanOutsideRecoveryStopsWithoutPrefetch(t *testing.T) {
	ctx := context.Background()
	var scans atomic.Int32
	s := newScanStore(t, func(req *kvrpcpb.ScanRequest) *tikvrpc.Response {
		scans.Add(1)
		return nil
	})
	seedScanStore(t, s, map[string]string{"p/0": "a", "p/1": "b"})
	lookup := mockey.Mock((*tikv.RegionCache).LocateKeyRange).Return(nil, merr.ErrServiceUnavailable).Build()
	defer lookup.UnPatch()
	var got []string
	err := kv.NewReliableWriteMetaKv(s).WalkWithPrefix(ctx, "p/", 2, func(k, _ []byte) error {
		got = append(got, string(k))
		return merr.ErrServiceNotReady
	})
	require.ErrorIs(t, err, merr.ErrServiceNotReady)
	require.Equal(t, []string{"root/p/0"}, got)
	require.Zero(t, lookup.Times())
	require.EqualValues(t, 1, scans.Load())
}

func TestRangeWalkSharedSnapshotAndOrder(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	updated := make(chan struct{})
	var mu sync.Mutex
	var versions []uint64
	s := newRecoveryScanStore(t, func(req *kvrpcpb.ScanRequest) *tikvrpc.Response {
		// Delay the last logical range until the first callback has written
		// a new version. Its Region readers must still use the original TS.
		if string(req.StartKey) == "root/p/8" {
			select {
			case <-updated:
			case <-ctx.Done():
			}
		}
		mu.Lock()
		defer mu.Unlock()
		versions = append(versions, req.Version)
		return nil
	})
	s.parallelScanConcurrency = 2
	seedScanStore(t, s, map[string]string{
		"p": "outside", "p/1": "a", "p/1a": "", "p/1b": "b", "p/1c": "c",
		"p/3": "d", "p/8": "old", "p0": "outside",
	})
	// One cut inside a Region, one empty range, and a range spanning Regions.
	bounds := []string{"p/1a", "p/4", "p/8"}
	got := make([][]string, len(bounds)+1)
	err := kv.WalkWithPrefixInRanges(ctx, s, "p/", bounds, 2, func(i int, key, value []byte) error {
		got[i] = append(got[i], string(key)+"="+string(value))
		if i == 0 {
			defer close(updated)
			return s.Save(ctx, "p/8", "new")
		}
		return nil
	})
	require.NoError(t, err)
	require.Equal(t, [][]string{
		{"root/p/1=a"}, {"root/p/1a=", "root/p/1b=b", "root/p/1c=c", "root/p/3=d"}, nil, {"root/p/8=old"},
	}, got)
	require.NotEmpty(t, versions)
	require.NotEqual(t, MaxSnapshotTS, versions[0])
	for _, version := range versions {
		require.Equal(t, versions[0], version)
	}
}

func TestRangeWalkRegionConcurrency(t *testing.T) {
	// Five Regions per range: four must be able to read at once, and the
	// fifth must wait for a reader in its own range to become free.
	const ranges, readers, regions = 8, 4, 5
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	defer cancel()
	var splits [][]byte
	var bounds, firstWave []string
	data := make(map[string]string)
	want := make([][]string, ranges)
	for i := range ranges * regions {
		key := fmt.Sprintf("p/%02d", i)
		data[key] = key
		want[i/regions] = append(want[i/regions], key)
		if i > 0 {
			splits = append(splits, []byte("root/"+key))
			if i%regions == 0 {
				bounds = append(bounds, key)
			}
		}
		if i%regions < readers {
			firstWave = append(firstWave, "root/"+key)
		}
	}
	firstWave[0] = "root/p/"

	entered := make(chan string, ranges*regions)
	release := make(chan struct{})
	var mu sync.Mutex
	versions := make(map[uint64]int)
	s := newScanStoreWithSplits(t, splits, func(req *kvrpcpb.ScanRequest) *tikvrpc.Response {
		mu.Lock()
		versions[req.Version]++
		mu.Unlock()
		entered <- string(req.StartKey)
		select {
		case <-release:
		case <-ctx.Done():
		}
		return nil
	})
	s.parallelScanConcurrency = readers
	t.Cleanup(BeginRecovery(s.txn))
	seedScanStore(t, s, data)
	got := make([][]string, ranges)
	done := make(chan error, 1)
	var wg sync.WaitGroup
	defer wg.Wait()
	unblock := sync.OnceFunc(func() { close(release) })
	defer unblock()
	wg.Go(func() {
		done <- s.WalkWithPrefixInRanges(ctx, "p/", bounds, 100000, func(i int, _, value []byte) error {
			got[i] = append(got[i], string(value))
			return nil
		})
	})
	var starts []string
	for range ranges * readers {
		select {
		case key := <-entered:
			starts = append(starts, key)
		case err := <-done:
			t.Fatalf("scan finished before all readers started: %v", err)
		case <-ctx.Done():
			t.Fatalf("only %d Region reads started", len(starts))
		}
	}
	require.ElementsMatch(t, firstWave, starts)
	select {
	case key := <-entered:
		t.Fatalf("unexpected extra Region reader at %s", key)
	case <-time.After(50 * time.Millisecond):
	}
	unblock()
	require.NoError(t, <-done)
	require.Equal(t, want, got)
	require.Len(t, versions, 1)
	require.NotContains(t, versions, MaxSnapshotTS)
}

func TestRangeWalkConcurrencyAndDrain(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	s := newScanStore(t, nil)
	s.parallelScanConcurrency = 2
	seedScanStore(t, s, map[string]string{"p/0": "a", "p/2": "b", "p/4": "c", "p/7": "d"})
	finish := BeginRecovery(s.txn)
	started := make(chan int, 4)
	release := make(chan struct{})
	done := make(chan error, 1)
	go func() {
		done <- s.WalkWithPrefixInRanges(ctx, "p/", []string{"p/2", "p/4", "p/7"}, 8, func(i int, _, _ []byte) error {
			started <- i
			select {
			case <-release:
				return nil
			case <-ctx.Done():
				return ctx.Err()
			}
		})
	}()
	// The Region read limit does not serialize the four range callbacks.
	var got []int
	for range 4 {
		select {
		case i := <-started:
			got = append(got, i)
		case <-ctx.Done():
			t.Fatal("range callback did not start")
		}
	}
	require.ElementsMatch(t, []int{0, 1, 2, 3}, got)
	drained := make(chan struct{})
	go func() { finish(); close(drained) }()
	require.Eventually(t, func() bool { return !recoveringClients.Contain(s.txn) }, time.Second, time.Millisecond)
	select {
	case <-drained:
		t.Fatal("recovery did not wait for all range callbacks")
	default:
	}
	close(release)
	require.NoError(t, <-done)
	<-drained
}

func TestRangeWalkErrorOrder(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	s := newRecoveryScanStore(t, nil)
	s.parallelScanConcurrency = 2
	seedScanStore(t, s, map[string]string{"p/0": "a", "p/2": "b"})
	later := make(chan struct{})
	err := s.WalkWithPrefixInRanges(ctx, "p/", []string{"p/2"}, 2, func(i int, _, _ []byte) error {
		if i == 0 {
			select {
			case <-later:
				return merr.ErrServiceNotReady
			case <-ctx.Done():
				return ctx.Err()
			}
		}
		close(later)
		return merr.ErrServiceUnavailable
	})
	require.ErrorIs(t, err, merr.ErrServiceNotReady)
}

func TestRangeWalkBoundsAndCancellation(t *testing.T) {
	var version atomic.Uint64
	var scans atomic.Int32
	s := newScanStore(t, func(req *kvrpcpb.ScanRequest) *tikvrpc.Response {
		scans.Add(1)
		version.Store(req.Version)
		return nil
	})
	seedScanStore(t, s, map[string]string{"p/0": "a", "p/1": "b"})
	visit := func(int, []byte, []byte) error { return nil }
	for _, bounds := range [][]string{{"p/"}, {"q/"}, {"p/1", "p/1"}, {"p/2", "p/1"}} {
		require.ErrorIs(t, s.WalkWithPrefixInRanges(t.Context(), "p/", bounds, 0, visit), merr.ErrServiceInternal)
	}
	require.Zero(t, version.Load())
	// Without cuts, nil means ordinary Walk and a non-nil empty slice
	// explicitly requests a single pinned revision.
	require.NoError(t, kv.WalkWithPrefixInRanges(t.Context(), s, "p/", nil, 2, visit))
	require.Equal(t, MaxSnapshotTS, version.Load())
	require.NoError(t, kv.WalkWithPrefixInRanges(t.Context(), s, "p/", []string{}, 2, visit))
	require.NotEqual(t, MaxSnapshotTS, version.Load())

	// Outside recovery, even explicit ranges are read sequentially.
	scans.Store(0)
	stop := func(int, []byte, []byte) error { return merr.ErrServiceNotReady }
	err := s.WalkWithPrefixInRanges(t.Context(), "p/", []string{"p/1"}, 2, stop)
	require.ErrorIs(t, err, merr.ErrServiceNotReady)
	require.EqualValues(t, 1, scans.Load())

	// With one range and no prefetch, cancellation must stop the iterator
	// before Next issues a second RPC.
	scans.Store(0)
	t.Cleanup(BeginRecovery(s.txn))
	s.parallelScanConcurrency = 1
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	err = s.WalkWithPrefixInRanges(ctx, "p/", []string{}, 0, func(int, []byte, []byte) error {
		cancel()
		return nil
	})
	require.ErrorIs(t, err, context.Canceled)
	require.EqualValues(t, 1, scans.Load())

	// Cancel with Region prefetchers active in both ranges.
	s.parallelScanConcurrency = 2
	ctx, cancelScan := context.WithCancel(t.Context())
	defer cancelScan()
	err = s.WalkWithPrefixInRanges(ctx, "p/", []string{"p/5"}, 2, func(int, []byte, []byte) error {
		cancelScan()
		return nil
	})
	require.ErrorIs(t, err, context.Canceled)
}
