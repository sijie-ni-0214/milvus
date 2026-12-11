package syncer

import (
	"context"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"

	qnmanager "github.com/milvus-io/milvus/internal/querynodev2/client/manager"
	"github.com/milvus-io/milvus/internal/util/streamingutil/service/balancer/picker"
	"github.com/milvus-io/milvus/internal/util/streamingutil/service/contextutil"
	"github.com/milvus-io/milvus/internal/views/qviews"
	"github.com/milvus-io/milvus/pkg/v3/proto/viewpb"
)

func TestDefaultViewSyncClientRoutesQueryNodeAndStreamingNode(t *testing.T) {
	queryViewRPC := &capturingViewSyncServiceClient{}
	queryClient := &fakeQueryNodeViewSyncClient{
		viewClient: queryViewRPC,
	}
	streamingClient := &fakeStreamingNodeViewSyncClient{
		viewClient: &capturingViewSyncServiceClient{},
	}

	liveness := fakeQueryNodeLiveness{newMockViewSyncClient()}
	liveness.addNode(qviews.NewQueryNode(1))
	client := NewDefaultViewSyncClient(queryClient, streamingClient, liveness)
	defer client.Close()

	assert.True(t, client.IsNodeAlive(context.Background(), qviews.StreamingNode{PChannel: "p0"}))
	assert.True(t, client.IsNodeAlive(context.Background(), qviews.StreamingNode{PChannel: "missing"}))
	assert.True(t, client.IsNodeAlive(context.Background(), qviews.NewQueryNode(1)))

	_, err := client.OpenSyncStream(context.Background(), qviews.NewQueryNode(1))
	require.NoError(t, err)
	queryNodeID, ok := contextutil.GetPickServerID(queryViewRPC.queryCtx)
	require.True(t, ok)
	assert.Equal(t, int64(1), queryNodeID)

	_, err = client.OpenSyncStream(context.Background(), qviews.StreamingNode{PChannel: "p0"})
	require.NoError(t, err)
	assert.Equal(t, "p0", streamingClient.pchannel)
}

func TestDefaultViewSyncClientForwardsNodeChangedNotifier(t *testing.T) {
	queryClient := &fakeQueryNodeViewSyncClient{}
	liveness := fakeQueryNodeLiveness{newMockViewSyncClient()}
	client := NewDefaultViewSyncClient(queryClient, nil, liveness)
	defer client.Close()

	var called atomic.Bool
	client.RegisterNodeChangedNotifier(func() {
		called.Store(true)
	})

	queryClient.notifyNodeChanged()
	assert.False(t, called.Load())
	liveness.notifyNodeChanged()
	assert.True(t, called.Load())
}

func TestDefaultViewSyncClientCloseDoesNotCloseManagerClients(t *testing.T) {
	queryClient := &fakeQueryNodeViewSyncClient{}
	client := NewDefaultViewSyncClient(queryClient, nil, fakeQueryNodeLiveness{newMockViewSyncClient()})

	client.Close()

	assert.False(t, queryClient.closed)
}

func TestReliableSyncerRetriesWhileQueryNodeAddressIsMissing(t *testing.T) {
	node := qviews.NewQueryNode(1)
	liveness := fakeQueryNodeLiveness{newMockViewSyncClient()}
	missingAddress := make(chan struct{}, 1)
	streamOpened := make(chan *mockStream, 1)
	var addressReady atomic.Bool
	queryClient := &fakeQueryNodeViewSyncClient{viewClient: testStreamOpener(func(ctx context.Context) (viewpb.ViewSyncService_SyncQueryViewClient, error) {
		if !addressReady.Load() {
			select {
			case missingAddress <- struct{}{}:
			default:
			}
			return nil, picker.ErrSubConnNotExist
		}
		stream := newMockStream(ctx)
		streamOpened <- stream
		return stream, nil
	})}
	client := NewDefaultViewSyncClient(queryClient, nil, liveness)
	reliable := NewReliableSyncer(client, nil, nil)
	t.Cleanup(func() { require.NoError(t, reliable.Close()) })

	liveness.addNode(node)
	liveness.notifyNodeChanged()
	lost := make(chan qviews.QueryNode, 1)
	ready := make(chan qviews.QueryViewState, 1)
	view := newTestSyncView(1, 1, func(response qviews.QueryViewAtWorkNode) bool {
		ready <- response.State()
		return false
	}, func(node qviews.QueryNode) { lost <- node })
	require.NoError(t, reliable.SyncViews(t.Context(), newTestSyncGroup(view)))
	select {
	case <-missingAddress:
	case <-lost:
		t.Fatal("new QueryNode was declared lost before its RPC address was available")
	case <-time.After(2 * time.Second):
		t.Fatal("no RPC attempt was made")
	}

	addressReady.Store(true)
	var stream *mockStream
	select {
	case stream = <-streamOpened:
	case <-time.After(2 * time.Second):
		t.Fatal("the syncer did not retry after the address became available")
	}
	request, ok := stream.waitSend(time.Second)
	require.True(t, ok)
	sentViews := request.GetViews().GetQueryViews()
	require.Len(t, sentViews, 1)
	require.Equal(t, view.View.QueryViewKey(), qviews.NewQueryViewAtWorkNodeFromProto(sentViews[0]).QueryViewKey())
	response := view.View.IntoProto()
	response.Meta.State = viewpb.QueryViewState_QueryViewStateReady
	stream.injectResponse(response)
	select {
	case state := <-ready:
		require.Equal(t, qviews.QueryViewStateReady, state)
	case <-time.After(time.Second):
		t.Fatal("the retried view did not receive its response")
	}
	require.Empty(t, lost)

	liveness.removeNode(node)
	liveness.notifyNodeChanged()
	select {
	case removed := <-lost:
		require.Equal(t, node, removed)
	case <-time.After(time.Second):
		t.Fatal("the QueryNode removal did not drain the pending view")
	}
}

type fakeQueryNodeLiveness struct{ *mockViewSyncClient }

func (s fakeQueryNodeLiveness) IsQueryNodeAlive(id int64) bool {
	return s.IsNodeAlive(context.Background(), qviews.NewQueryNode(id))
}

type fakeQueryNodeViewSyncClient struct {
	nodes      map[int64]*qnmanager.NodeInfo
	notifiers  []func()
	viewClient viewpb.ViewSyncServiceClient
	closed     bool
}

func (c *fakeQueryNodeViewSyncClient) RegisterNodeChangedNotifier(notifier func()) {
	c.notifiers = append(c.notifiers, notifier)
}

func (c *fakeQueryNodeViewSyncClient) GetAllQueryNodes(ctx context.Context) (map[int64]*qnmanager.NodeInfo, error) {
	return c.nodes, nil
}

func (c *fakeQueryNodeViewSyncClient) CreateViewSyncClient(ctx context.Context, queryNodeID int64) (viewpb.ViewSyncServiceClient, error) {
	return &routedTestViewSyncServiceClient{serverID: queryNodeID, client: c.viewClient}, nil
}

func (c *fakeQueryNodeViewSyncClient) Close() {
	c.closed = true
}

func (c *fakeQueryNodeViewSyncClient) notifyNodeChanged() {
	for _, notifier := range c.notifiers {
		notifier()
	}
}

type fakeStreamingNodeViewSyncClient struct {
	viewClient *capturingViewSyncServiceClient
	pchannel   string
}

func (c *fakeStreamingNodeViewSyncClient) SyncQueryView(ctx context.Context, pchannel string) (viewpb.ViewSyncService_SyncQueryViewClient, error) {
	c.pchannel = pchannel
	return c.viewClient.SyncQueryView(ctx)
}

type routedTestViewSyncServiceClient struct {
	serverID int64
	client   viewpb.ViewSyncServiceClient
}

func (c *routedTestViewSyncServiceClient) SyncQueryView(ctx context.Context, opts ...grpc.CallOption) (viewpb.ViewSyncService_SyncQueryViewClient, error) {
	return c.client.SyncQueryView(contextutil.WithPickServerID(ctx, c.serverID), opts...)
}

func (c *routedTestViewSyncServiceClient) GetSegmentCacheStates(ctx context.Context, req *viewpb.GetSegmentCacheStatesRequest, opts ...grpc.CallOption) (*viewpb.GetSegmentCacheStatesResponse, error) {
	return c.client.GetSegmentCacheStates(contextutil.WithPickServerID(ctx, c.serverID), req, opts...)
}

type testStreamOpener func(context.Context) (viewpb.ViewSyncService_SyncQueryViewClient, error)

func (open testStreamOpener) SyncQueryView(ctx context.Context, _ ...grpc.CallOption) (viewpb.ViewSyncService_SyncQueryViewClient, error) {
	return open(ctx)
}

func (testStreamOpener) GetSegmentCacheStates(context.Context, *viewpb.GetSegmentCacheStatesRequest, ...grpc.CallOption) (*viewpb.GetSegmentCacheStatesResponse, error) {
	panic("unexpected cache-state request from view syncer")
}

type capturingViewSyncServiceClient struct {
	viewpb.ViewSyncServiceClient
	queryCtx context.Context
	dataCtx  context.Context
}

func (c *capturingViewSyncServiceClient) SyncQueryView(ctx context.Context, opts ...grpc.CallOption) (viewpb.ViewSyncService_SyncQueryViewClient, error) {
	c.queryCtx = ctx
	return nil, nil
}

func (c *fakeQueryNodeViewSyncClient) RegisterQueryNodeListener(_ context.Context, listener func(int64, *qnmanager.NodeInfo)) (func(), error) {
	for id, node := range c.nodes {
		listener(id, node)
	}
	return func() {}, nil
}
