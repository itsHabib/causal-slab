package cluster

import (
	"context"
	"errors"
	"net/http"

	"github.com/itsHabib/causal-slab/sdk/go/internal/wire"
)

// Client sends JSON-RPC requests to a slabd endpoint.
type Client = wire.Client

// NewClient accepts an HTTP(S) root and an optional custom transport.
func NewClient(root string, transport http.RoundTripper) (*Client, error) {
	return wire.NewClient(root, transport)
}

// Sync exchanges cumulative snapshots with peer in both directions. A failed
// round trip fences the worker. Use a caller-supplied deadline per peer. No
// node lock is held while waiting for the remote reply.
func (n *Node) Sync(ctx context.Context, id string, peer *Client) error {
	if !peer.Initialized() {
		return errors.New("cluster: missing peer client")
	}
	probe, err := n.pool.beginProbe(id)
	if err != nil {
		return err
	}
	local, err := n.Snapshot(nil)
	if err != nil {
		return err
	}
	var remote Envelope
	err = peer.Call(ctx, "gossip", local, &remote)
	if err == nil {
		switch {
		case remote.Node != id || remote.Boot == "":
			err = errors.New("cluster: unexpected peer identity")
		case !remote.State.Clock.Covers(local.Clock):
			err = ErrBehind
		default:
			_, err = n.Merge(remote.State)
		}
	}
	if err != nil {
		if !errors.Is(ctx.Err(), context.Canceled) {
			_ = n.pool.report(id, false, nil, probe, "")
		}
		return err
	}
	return n.pool.report(id, remote.Ready, remote.State.Clock, probe, remote.Boot)
}
