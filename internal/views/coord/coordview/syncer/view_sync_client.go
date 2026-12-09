package syncer

import (
	"context"

	qnmanager "github.com/milvus-io/milvus/internal/querynodev2/client/manager"
	snhandler "github.com/milvus-io/milvus/internal/streamingnode/client/handler"
	"github.com/milvus-io/milvus/internal/views/qviews"
	"github.com/milvus-io/milvus/pkg/v3/proto/viewpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

var _ ViewSyncClient = (*DefaultViewSyncClient)(nil)

type queryNodeLiveness interface {
	IsQueryNodeAlive(id int64) bool
	RegisterNodeChangedNotifier(notifier func())
}

// DefaultViewSyncClient uses QueryCoord node state for liveness and opens
// streams through the QueryNode and StreamingNode RPC clients.
type DefaultViewSyncClient struct {
	queryNodes     qnmanager.ManagerClient
	streamingNodes snhandler.QueryViewSyncClient
	nodeLiveness   queryNodeLiveness
}

func NewDefaultViewSyncClient(
	queryNodes qnmanager.ManagerClient,
	streamingNodes snhandler.QueryViewSyncClient,
	nodeLiveness queryNodeLiveness,
) *DefaultViewSyncClient {
	return &DefaultViewSyncClient{
		queryNodes:     queryNodes,
		streamingNodes: streamingNodes,
		nodeLiveness:   nodeLiveness,
	}
}

func (c *DefaultViewSyncClient) RegisterNodeChangedNotifier(notifier func()) {
	c.nodeLiveness.RegisterNodeChangedNotifier(notifier)
}

func (c *DefaultViewSyncClient) IsNodeAlive(_ context.Context, node qviews.WorkNode) bool {
	switch n := node.(type) {
	case qviews.QueryNode:
		return c.nodeLiveness.IsQueryNodeAlive(n.ID)
	case qviews.StreamingNode:
		return true
	default:
		return false
	}
}

func (c *DefaultViewSyncClient) OpenSyncStream(ctx context.Context, node qviews.WorkNode) (viewpb.ViewSyncService_SyncQueryViewClient, error) {
	switch n := node.(type) {
	case qviews.QueryNode:
		if c.queryNodes == nil {
			return nil, merr.WrapErrServiceInternalMsg("querynode manager client is nil")
		}
		client, err := c.queryNodes.CreateViewSyncClient(ctx, n.ID)
		if err != nil {
			return nil, err
		}
		return client.SyncQueryView(ctx)
	case qviews.StreamingNode:
		if c.streamingNodes == nil {
			return nil, merr.WrapErrServiceInternalMsg("streamingnode query view sync client is nil")
		}
		return c.streamingNodes.SyncQueryView(ctx, n.PChannel)
	default:
		return nil, merr.WrapErrServiceInternalMsg("unknown work node type %T", node)
	}
}

func (c *DefaultViewSyncClient) Close() {}
