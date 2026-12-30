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
	"bytes"
	"context"
	"sync"
	"sync/atomic"
	"time"

	tikvkv "github.com/tikv/client-go/v2/kv"
	"github.com/tikv/client-go/v2/tikv"
	"github.com/tikv/client-go/v2/txnkv"

	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

// MixCoord's catalogs share a client, including those built before activation.
// Other components in the same process have their own clients.
var recoveringClients = typeutil.NewConcurrentMap[*txnkv.Client, *typeutil.Lifetime]()

// BeginRecovery enables parallel prefix scans during MixCoord initialization.
// Fixed snapshots are not pinned against GC. Stop admitting new scans and
// drain existing ones before the active coordinator starts its GC worker.
func BeginRecovery(client *txnkv.Client) (finish func()) {
	scans := typeutil.NewLifetime()
	recoveringClients.Insert(client, scans)
	return func() {
		scans.SetState(typeutil.LifetimeStateStopped)
		recoveringClients.Remove(client)
		scans.Wait()
	}
}

// regionBounds returns nil for a single Region or if a split cannot be planned.
// The iterator reuses the Region cache populated by LocateKey. An empty
// end key is the unbounded end of the key space.
func (s *txnTiKV) regionBounds(ctx context.Context, start, end []byte) ([][]byte, error) {
	cache := s.txn.GetRegionCache()
	bo := tikv.NewBackoffer(ctx, int(s.requestTimeout/time.Millisecond))
	first, err := cache.LocateKey(bo, start)
	if err != nil {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return nil, ctxErr
		}
		return nil, merr.WrapErrIoFailedErr(err, "locate TiKV region for %q", start)
	}
	if len(first.EndKey) == 0 || (len(end) > 0 && bytes.Compare(end, first.EndKey) <= 0) {
		return nil, nil
	}

	// Use cached locations where possible. Cuts are only scheduling hints:
	// every iterator routes by key even if a Region has since split or merged.
	rest, err := cache.LocateKeyRange(bo, first.EndKey, end)
	if err != nil {
		// Planning is optional. Let the serial iterator locate later Regions
		// only if the caller actually reaches them. Honor cancellation here.
		return nil, ctx.Err()
	}
	bounds := make([][]byte, 0, len(rest)+2)
	bounds = append(bounds, start, first.EndKey)
	for _, loc := range rest {
		k := loc.StartKey
		if bytes.Compare(k, bounds[len(bounds)-1]) > 0 && (len(end) == 0 || bytes.Compare(k, end) < 0) {
			bounds = append(bounds, k)
		}
	}
	return append(bounds, end), nil
}

// Each Region reader can prefetch one page ahead of the ordered consumer.
const maxScanPageSize = 4096

type scanPair struct {
	key, value []byte
}

// All iterators of a scan must see the same committed data, even when a
// worker starts a later range after an earlier callback has returned.
func (s *txnTiKV) scanTimestamp(ctx context.Context) (uint64, error) {
	ts, err := s.txn.GetTimestamp(ctx)
	if err != nil {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return 0, ctxErr
		}
		return 0, merr.WrapErrIoFailedErr(err, "get TiKV snapshot timestamp for parallel scan")
	}
	return ts, nil
}

// WalkWithPrefixInRanges gives each logical range one ordered callback during
// recovery. Region readers can prefetch within a range, but never invoke the
// callback themselves. All ranges and Region readers share one timestamp.
func (s *txnTiKV) WalkWithPrefixInRanges(ctx context.Context, prefix string, bounds []string, pageSize int, fn func(int, []byte, []byte) error) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	start := []byte(s.GetPath(prefix))
	points := make([][]byte, 1, len(bounds)+2)
	points[0] = start
	for _, bound := range bounds {
		key := []byte(s.GetPath(bound))
		if !bytes.HasPrefix(key, start) || bytes.Compare(key, points[len(points)-1]) <= 0 {
			return merr.WrapErrServiceInternalMsg("invalid range bound %q for prefix %q", bound, prefix)
		}
		points = append(points, key)
	}
	points = append(points, tikvkv.PrefixNextKey(start))

	count := len(points) - 1
	scans, ok := recoveringClients.Get(s.txn)
	recovering := ok && scans.Add(typeutil.LifetimeStateWorking)
	if recovering {
		defer scans.Done()
	}
	ts, err := s.scanTimestamp(ctx)
	if err != nil {
		return err
	}
	if pageSize <= 0 {
		pageSize = s.snapshotScanSize
	}
	if recovering {
		pageSize = 1 + (pageSize-1)/count
	}
	pageSize = min(maxScanPageSize, max(2, pageSize))

	walk := func(ctx context.Context, i int) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		visit := func(k, v []byte) error { return fn(i, k, v) }
		if recovering && s.parallelScanConcurrency > 1 {
			regions, err := s.regionBounds(ctx, points[i], points[i+1])
			if err != nil {
				return err
			}
			if len(regions) > 0 {
				return s.walkRegions(ctx, regions, ts, pageSize, visit)
			}
		}
		snap := s.txn.GetSnapshot(ts)
		snap.SetScanBatchSize(pageSize)
		return walkSnapshot(ctx, snap, points[i], points[i+1], visit)
	}
	// Explicit range walks still require a pinned revision outside recovery.
	if !recovering {
		for i := range count {
			if err := walk(ctx, i); err != nil {
				return err
			}
		}
		return ctx.Err()
	}

	// Cancel only later ranges: a slower earlier range may still return
	// the first error in key order.
	contexts := make([]context.Context, count)
	cancels := make([]context.CancelFunc, count)
	for i := range contexts {
		rangeCtx, cancel := context.WithCancel(ctx)
		defer cancel()
		contexts[i], cancels[i] = rangeCtx, cancel
	}
	errs := make([]error, count)
	var wg sync.WaitGroup
	for i, rangeCtx := range contexts {
		wg.Go(func() {
			errs[i] = walk(rangeCtx, i)
			if errs[i] != nil {
				for _, cancel := range cancels[i+1:] {
					cancel()
				}
			}
		})
	}
	wg.Wait()
	for _, err := range errs {
		if err != nil {
			return err
		}
	}
	return ctx.Err()
}

func (s *txnTiKV) walkRegions(ctx context.Context, bounds [][]byte, ts uint64, pageSize int, fn func([]byte, []byte) error) error {
	if pageSize <= 1 {
		pageSize = max(2, s.snapshotScanSize)
	}
	type stream struct {
		batches chan []scanPair
		err     error // read only after batches closes
	}
	streams := make([]stream, len(bounds)-1)
	for i := range streams {
		streams[i].batches = make(chan []scanPair)
	}

	ctx, cancel := context.WithCancel(ctx)
	var wg sync.WaitGroup
	defer func() {
		cancel()
		wg.Wait()
	}()
	var next atomic.Int64
	for range min(s.parallelScanConcurrency, len(streams)) {
		wg.Go(func() {
			for {
				i := int(next.Add(1) - 1)
				if i >= len(streams) {
					return
				}
				stream := &streams[i]
				stream.err = s.scanRegion(ctx, bounds[i], bounds[i+1], ts, pageSize, stream.batches)
				close(stream.batches)
				if stream.err != nil {
					return
				}
			}
		})
	}

	// Consume on the caller's goroutine. A later range's speculative error
	// must not mask an earlier callback's stop (e.g. a full catalog page).
	for i := range streams {
		stream := &streams[i]
		for batch := range stream.batches {
			for _, pair := range batch {
				if err := ctx.Err(); err != nil {
					return err
				}
				if err := fn(pair.key, decodeValue(pair.value)); err != nil {
					return err
				}
			}
		}
		if stream.err != nil {
			return stream.err
		}
	}
	return ctx.Err()
}

func (s *txnTiKV) scanRegion(ctx context.Context, start, end []byte, ts uint64, pageSize int, out chan<- []scanPair) error {
	pageSize = min(pageSize, maxScanPageSize)
	snap := s.txn.GetSnapshot(ts)
	snap.SetScanBatchSize(pageSize)
	var it tikv.Iterator
	defer func() {
		if it != nil {
			it.Close()
		}
	}()
	for {
		var page []scanPair
		var err error
		for range pageSize {
			if ctx.Err() != nil {
				break
			}
			if it == nil {
				it, err = snap.Iter(start, end)
			} else {
				err = it.Next()
			}
			if err != nil || !it.Valid() {
				break
			}
			page = append(page, scanPair{it.Key(), it.Value()})
		}
		if ctx.Err() != nil {
			return ctx.Err()
		}
		// Hand off this page before Next can fetch another. Deliver any
		// valid keys in a partial page before reporting the iterator error.
		if len(page) > 0 {
			select {
			case <-ctx.Done():
				return ctx.Err()
			case out <- page:
			}
		}
		if err != nil {
			return merr.WrapErrIoFailedErr(err, "scan TiKV region starting at %q", start)
		}
		if !it.Valid() {
			return nil
		}
	}
}
