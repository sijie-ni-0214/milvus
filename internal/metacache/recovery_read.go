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
	"iter"
	"slices"
	"sync/atomic"
	"time"

	"golang.org/x/sync/errgroup"

	"github.com/milvus-io/milvus-proto/go-api/v3/msgpb"
	"github.com/milvus-io/milvus/internal/metastore"
	"github.com/milvus-io/milvus/pkg/v3/mlog"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
	"github.com/milvus-io/milvus/pkg/v3/util/conc"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
)

// RecoveryRead holds one startup attempt. Each collection owns the same slot
// during the catalog read, normalization and installation.
type RecoveryRead struct {
	ctx    context.Context
	cancel context.CancelFunc
	done   *conc.Future[struct{}]

	collectionIDs []int64
	segments      [][]*datapb.SegmentInfo
	checkpoints   map[string]*msgpb.MsgPosition
}

// StartRecoveryRead reads all segments and channel checkpoints concurrently
// while RootCoord loads the collection schemas.
func StartRecoveryRead(ctx context.Context, catalog metastore.GenericCatalog, chunkManagerRootPath string, collectionIDs []int64) *RecoveryRead {
	readCtx, cancel := context.WithCancel(ctx)
	r := &RecoveryRead{
		ctx:           readCtx,
		cancel:        cancel,
		collectionIDs: slices.Clone(collectionIDs),
		segments:      make([][]*datapb.SegmentInfo, len(collectionIDs)),
	}
	g, gctx := errgroup.WithContext(readCtx)
	g.Go(func() error {
		started := time.Now()
		if err := r.readSegments(gctx, catalog, chunkManagerRootPath); err != nil {
			return err
		}
		mlog.Info(gctx, "segment recovery read done", mlog.Int("numCollections", len(r.collectionIDs)), mlog.Duration("duration", time.Since(started)))
		return nil
	})
	g.Go(func() (err error) {
		started := time.Now()
		r.checkpoints, err = metastore.ListChannelCheckpoints(gctx, catalog)
		if err == nil {
			mlog.Info(gctx, "channel checkpoint recovery read done", mlog.Int("numCheckpoints", len(r.checkpoints)), mlog.Duration("duration", time.Since(started)))
		}
		return err
	})
	r.done = conc.Go(func() (struct{}, error) {
		return struct{}{}, g.Wait()
	})
	return r
}

func (r *RecoveryRead) readSegments(ctx context.Context, catalog metastore.GenericCatalog, rootPath string) error {
	if len(r.collectionIDs) == 0 || ctx.Err() != nil {
		return ctx.Err()
	}
	if scanner, ok := catalog.(metastore.CollectionScanner); ok {
		scan := metastore.NewCollectionScan(r.collectionIDs)
		scanned, err := metastore.ScanSegmentsForRecovery(ctx, scanner, scan, rootPath, r.segments)
		if err != nil || scanned {
			return err
		}
	}

	// Separately stored binlogs must be joined with their segments.
	return r.forEachCollection(ctx, func(ctx context.Context, slot int, id int64) (err error) {
		r.segments[slot], err = metastore.ListSegments(ctx, catalog, id, rootPath)
		return err
	})
}

// Use a fixed number of workers even when there are millions of collections.
func (r *RecoveryRead) forEachCollection(ctx context.Context, fn func(context.Context, int, int64) error) error {
	workers := min(max(1, paramtable.Get().MetaStoreCfg.ReadConcurrency.GetAsInt()), len(r.collectionIDs))
	g, gctx := errgroup.WithContext(ctx)
	var next atomic.Int64
	for range workers {
		g.Go(func() error {
			for gctx.Err() == nil {
				slot := int(next.Add(1) - 1)
				if slot >= len(r.collectionIDs) {
					return nil
				}
				if err := fn(gctx, slot, r.collectionIDs[slot]); err != nil {
					return err
				}
			}
			return gctx.Err()
		})
	}
	return g.Wait()
}

func (r *RecoveryRead) await(ctx context.Context) error {
	select {
	case <-r.done.Inner():
		if err := r.done.Err(); err != nil {
			return err
		}
		return r.ctx.Err()
	case <-ctx.Done():
		return ctx.Err()
	}
}

// TakeSegments transfers the normalized groups to the startup rebuild after
// LoadFromRecovery succeeds. Each traversal has its own cursor. Both readers
// share the installed segment protos and must treat them as immutable.
func (r *RecoveryRead) TakeSegments() iter.Seq[*datapb.SegmentInfo] {
	groups := r.segments
	r.segments = nil
	return func(yield func(*datapb.SegmentInfo) bool) {
		for _, group := range groups {
			for _, segment := range group {
				if !yield(segment) {
					return
				}
			}
		}
	}
}

// Wait joins both reads. Their owner can cancel the context before waiting.
func (r *RecoveryRead) Wait() {
	if r != nil {
		_ = r.done.Err()
		r.cancel()
	}
}
