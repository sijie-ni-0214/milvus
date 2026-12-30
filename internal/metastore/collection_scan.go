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

package metastore

import (
	"context"

	"github.com/milvus-io/milvus/pkg/v3/kv"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
)

// CollectionScanner visits matching records in key order within each
// collection. Different slots may be visited concurrently. A key-only probe
// can stop the walk in beforeDecode without unmarshalling the value.
type CollectionScanner interface {
	WalkCollections(ctx context.Context, t *ModelType, scan *CollectionScan, beforeDecode func() error, visit func(slot int, record any) error) error
}

// CollectionScan splits a prefix at collection boundaries. With Slots set,
// only listed collections are visited, in their caller-assigned slots.
// With nil Slots, every record is visited and its slot is the range number.
type CollectionScan struct {
	Slots map[int64]int
	Cuts  []string
}

func collectionCuts(ids []int64) []string {
	ranges := paramtable.Get().MetaStoreCfg.ParallelScanRanges.GetAsInt()
	return kv.RangeBounds("", ids, ranges)
}

func NewCollectionScan(ids []int64) *CollectionScan {
	scan := &CollectionScan{Slots: make(map[int64]int, len(ids)), Cuts: collectionCuts(ids)}
	for i, id := range ids {
		scan.Slots[id] = i
	}
	return scan
}
