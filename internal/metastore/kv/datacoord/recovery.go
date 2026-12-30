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
	"time"

	"github.com/milvus-io/milvus/internal/metastore"
	"github.com/milvus-io/milvus/pkg/v3/kv"
	"github.com/milvus-io/milvus/pkg/v3/mlog"
)

var _ metastore.CollectionScanner = (*Catalog)(nil)

// WalkCollections splits only at collection boundaries, so each slot has
// one writer even when multiple ranges are read concurrently.
func (kc *Catalog) WalkCollections(ctx context.Context, t *metastore.ModelType, scan *metastore.CollectionScan, beforeDecode func() error, visit func(int, any) error) error {
	if scan.Slots != nil && len(scan.Slots) == 0 {
		return ctx.Err()
	}
	prefix := t.Root + "/"
	root := rootPrefix(kc.metaRootpath)
	fullPrefix := []byte(root + prefix)
	var bounds []string
	if scan.Cuts != nil {
		bounds = make([]string, len(scan.Cuts))
		for i, cut := range scan.Cuts {
			bounds[i] = prefix + cut
		}
	}
	started := time.Now()
	err := kv.WalkWithPrefixInRanges(ctx, kc.MetaKv, prefix, bounds, kc.paginationSize, func(slot int, k, v []byte) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		if scan.Slots != nil {
			// A targeted scan must skip stale rows before decoding.
			id, ok := kv.ParseRecoveryKeyID(fullPrefix, k)
			if !ok {
				return nil
			}
			slot, ok = scan.Slots[id]
			if !ok {
				return nil
			}
		}
		if beforeDecode != nil {
			if err := beforeDecode(); err != nil {
				return err
			}
		}
		value, err := decodeRecord(kc.metaRootpath, t, string(k[len(root):]), v)
		if err != nil {
			return err
		}
		return visit(slot, value)
	})
	mlog.Info(ctx, "datacoord recovery prefix scan ended", mlog.String("prefix", prefix),
		mlog.Int("plannedRanges", len(bounds)+1), mlog.Bool("probe", beforeDecode != nil),
		mlog.Bool("completed", err == nil), mlog.Duration("duration", time.Since(started)))
	return err
}
