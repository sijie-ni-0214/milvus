package balancer

import (
	"context"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus/internal/views/coord/coordview"
	"github.com/milvus-io/milvus/internal/views/qviews"
	"github.com/milvus-io/milvus/pkg/v3/proto/segcorepb"
	"github.com/milvus-io/milvus/pkg/v3/proto/viewpb"
)

func TestMigrationSnapshotBatchesBySourceAndSkipsTimeout(t *testing.T) {
	registry := emptyRegistry(t)
	cache := newTestCache(cfgFor(1, 10, []int64{1}, nil))
	balancer := NewDefaultBalancer(cache, registry, nil, nil)
	balancer.running.Store(true)
	first := cacheShard(1, 10)
	second := cacheShard(2, 20)
	cache.PublishLoadConfig(2, cfgFor(2, 20, []int64{1}, nil), 1)
	version := qviews.DataVersion{StreamingVersion: 1}
	cache.PublishShard(first, upStats(version, placement(1001, 1, 1, coordview.SegmentStateUp), placement(1002, 1, 2, coordview.SegmentStateUp)))
	cache.PublishShard(second, upStats(version, placement(2001, 1, 1, coordview.SegmentStateUp)))
	firstBuilder := qviews.NewQueryViewAtCoordBuilderFromMetadata(first, qviews.QueryViewBuilderMetadata{CollectionID: 1, DataVersion: version}).
		SetAssignments(map[int64]map[int64][]int64{3: {1: {1001, 1002}}})
	secondBuilder := qviews.NewQueryViewAtCoordBuilderFromMetadata(second, qviews.QueryViewBuilderMetadata{CollectionID: 2, DataVersion: version}).
		SetAssignments(map[int64]map[int64][]int64{4: {1: {2001}}})
	reader := newPlanningContext(cache)
	plan := &BalancePlan{
		Prepares:   map[qviews.ShardID]*qviews.QueryViewAtCoordBuilder{first: firstBuilder, second: secondBuilder},
		Migrations: map[qviews.ShardID]qviews.QueryViewVersion{first: *reader.GetShardStats(first).UpVersion, second: *reader.GetShardStats(second).UpVersion},
	}
	type call struct {
		node    int64
		request *viewpb.GetSegmentCacheStatesRequest
	}
	calls := make(chan call, 4)
	balancer.SetMigrationCacheReader(func(ctx context.Context, node int64, req *viewpb.GetSegmentCacheStatesRequest) (*viewpb.GetSegmentCacheStatesResponse, error) {
		calls <- call{node, req}
		if node == 2 {
			<-ctx.Done()
			return nil, ctx.Err()
		}
		response := &viewpb.GetSegmentCacheStatesResponse{}
		for _, view := range req.GetViews() {
			response.Views = append(response.Views, &viewpb.GetSegmentCacheStatesResponse_View{
				ShardId: view.GetShardId(), Segments: []*segcorepb.SegmentCacheState{
					{SegmentId: view.GetSegmentIds()[0], ManifestPath: "manifest", InitializedColumnFields: []int64{100}},
					{SegmentId: 1002, ManifestPath: "unrequested"},
				},
			})
		}
		return response, nil
	})
	balancer.reconcileMu.Lock()
	balancer.deferMigrations(t.Context(), reader, plan, []qviews.ShardID{first, second})
	balancer.reconcileMu.Unlock()
	require.Empty(t, plan.Prepares)
	balancer.migrationWG.Wait()
	require.Len(t, calls, 2)
	close(calls)
	byNode := make(map[int64]*viewpb.GetSegmentCacheStatesRequest)
	for c := range calls {
		byNode[c.node] = c.request
	}
	require.Len(t, byNode[1].GetViews(), 2)
	require.Len(t, byNode[2].GetViews(), 1)
	require.Equal(t, []int64{1001}, byNode[1].GetViews()[0].GetSegmentIds())
	require.Equal(t, []int64{1002}, byNode[2].GetViews()[0].GetSegmentIds())
	firstHints := firstBuilder.Build().GetQueryNode()[0].GetPrewarmSegments()
	secondHints := secondBuilder.Build().GetQueryNode()[0].GetPrewarmSegments()
	require.Len(t, firstHints, 1)
	require.EqualValues(t, 1001, firstHints[0].GetSegmentId())
	require.Len(t, secondHints, 1)
	require.EqualValues(t, 2001, secondHints[0].GetSegmentId())
}
