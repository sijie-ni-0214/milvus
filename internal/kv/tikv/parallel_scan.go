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

// Later ranges can keep reading while the caller consumes an earlier one.
// Bound both the payload and slice overhead per worker, including tiny keys.
const (
	// Recovery callers can request very large pages. Keep the iterator's
	// own page small enough to limit read-ahead.
	maxScanPageSize      = 4096
	maxScanPrefetchBytes = 16 << 20
	maxScanPrefetchPairs = 64 << 10
)

type scanPair struct {
	key, value []byte
}

func (s *txnTiKV) walkRegions(ctx context.Context, bounds [][]byte, pageSize int, fn func([]byte, []byte) error) error {
	// Regions may be read in a different order than their keys. Pin one
	// snapshot so a concurrent commit cannot be partially visible.
	ts, err := s.txn.GetTimestamp(ctx)
	if err != nil {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return ctxErr
		}
		return merr.WrapErrIoFailedErr(err, "get TiKV snapshot timestamp for parallel scan")
	}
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
	var batch []scanPair
	buffered := 0
	for {
		var err error
		full := false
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
			batch = append(batch, scanPair{it.Key(), it.Value()})
			buffered += len(it.Key()) + len(it.Value())
			full = buffered >= maxScanPrefetchBytes || len(batch) >= maxScanPrefetchPairs
			if full {
				break
			}
		}
		if ctx.Err() != nil {
			return ctx.Err()
		}
		// Offer every page immediately. Later ranges can read ahead until
		// the batch fills. Deliver buffered keys before a later page error.
		if len(batch) > 0 {
			if err == nil && it.Valid() && !full {
				select {
				case out <- batch:
				default:
					continue
				}
			} else {
				select {
				case <-ctx.Done():
					return ctx.Err()
				case out <- batch:
				}
			}
		}
		if err != nil {
			return merr.WrapErrIoFailedErr(err, "scan TiKV region starting at %q", start)
		}
		if !it.Valid() {
			return nil
		}
		batch = nil
		buffered = 0
	}
}
