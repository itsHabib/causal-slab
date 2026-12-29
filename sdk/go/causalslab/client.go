// Package causalslab publishes results only if the inputs observed by a
// worker still match the authority in slabd. A Client is safe for concurrent
// use. All nodes in a decision must belong to the same history.
package causalslab

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/itsHabib/causal-slab/sdk/go/internal/wire"
)

type Observation = wire.Observation
type Receipt = wire.Receipt
type Info = wire.EpochInfo

var (
	// ErrStale means no mutation occurred. Discard the result and recompute.
	ErrStale = errors.New("causalslab: stale observation")
	// ErrUnknownOutcome means a write may already be durable. Inspect the
	// target before deciding what to do. Never replay an ambiguous mutation.
	ErrUnknownOutcome = errors.New("causalslab: write outcome unknown")
)

type Client struct {
	rpc       *wire.Client
	replicas  *replicaSet
	reconnect bool
	close     func() error
	once      sync.Once
	closeErr  error
}

// NewClient connects to an HTTP(S) root, using a private connection pool.
// Pass nil to use the standard transport or supply a custom RoundTripper.
func NewClient(root string, transport http.RoundTripper) (*Client, error) {
	rpc, err := wire.NewClient(root, transport)
	if err != nil {
		return nil, err
	}
	return &Client{rpc: rpc, reconnect: true}, nil
}

// Close releases idle HTTP connections or waits for a child started by Start.
// It is safe to close a client more than once.
func (c *Client) Close() error {
	c.once.Do(func() {
		if c.replicas != nil {
			for _, peer := range c.replicas.peers {
				peer.rpc.CloseIdleConnections()
			}
		} else {
			c.rpc.CloseIdleConnections()
		}
		if c.close != nil {
			c.closeErr = c.close()
		}
	})
	return c.closeErr
}

func (c *Client) exchange(ctx context.Context, method string, params, out any, read bool) error {
	for attempt := 0; ; attempt++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		err := c.rpc.Call(ctx, method, params, out)
		if err == nil {
			return nil
		}
		// Only a decoded refusal can establish that the write never ran.
		// A transport error may wrap a similar-looking application error.
		if fault, ok := err.(*wire.RPCError); ok {
			if fault.Code == wire.NotPrimaryCode {
				if fault.Message == "" {
					// A malformed error must not authorize replay.
					if !read {
						return ErrUnknownOutcome
					}
					return errors.New("causalslab: malformed NOT_PRIMARY reply")
				}
				return &NotPrimaryError{LeaderHint: fault.LeaderHint}
			}
			if fault.Code == wire.StaleCode {
				return ErrStale
			}
			if fault.Code != wire.StorageCode {
				return err
			}
		}
		if err == wire.ErrRequestTooLarge {
			return err
		}
		if !read {
			return fmt.Errorf("%w: %w", ErrUnknownOutcome, err)
		}
		var urlErr *url.Error
		var netErr net.Error
		retryable := !errors.Is(err, context.Canceled) && !errors.Is(err, context.DeadlineExceeded) &&
			(errors.As(err, &urlErr) || errors.As(err, &netErr) || errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF))
		if !c.reconnect || attempt == 4 || !retryable {
			return err
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(10 * time.Millisecond << attempt):
		}
	}
}

// Check the whole reply before advancing a session watermark. In particular
// one batch must describe a single boot and a single replicated cut.
func (c *Client) request(ctx context.Context, method string, params, out any, read bool) (position, error) {
	if err := c.exchange(ctx, method, params, out, read); err != nil {
		return position{}, err
	}
	var p position
	switch r := out.(type) {
	case *Info:
		p = position{r.HistoryID, r.LeaderTerm, r.AppliedLSN, r.Role}
		empty := read && r.Role == "standby" && r.HistoryID != "" && r.LeaderTerm == 0 &&
			r.AppliedLSN == 0 && r.ServerInstanceEpoch == 0 && r.Nodes == 0
		if r.InstanceID == "" || r.BootGen == 0 && !empty || r.Nodes < 0 || r.RecoveryNS < 0 || r.TruncatedBytes < 0 {
			if !read {
				return position{}, ErrUnknownOutcome
			}
			return position{}, errors.New("causalslab: invalid epoch info")
		}
	case *Receipt:
		if r.ServerInstanceEpoch == 0 || r.CausalEpoch == 0 {
			return position{}, ErrUnknownOutcome
		}
		p = position{r.HistoryID, r.LeaderTerm, r.AppliedLSN, r.Role}
	case *[]Observation:
		ids := params.(batchRequest).IDs
		if len(*r) != len(ids) {
			return position{}, errors.New("causalslab: incomplete observation batch")
		}
		first := (*r)[0]
		p = position{first.HistoryID, first.LeaderTerm, first.AppliedLSN, first.Role}
		for i, o := range *r {
			if o.ID != ids[i] || o.InstanceID == "" || o.BootGen == 0 || o.CausalEpoch == 0 || o.Inputs == nil ||
				o.InstanceID != first.InstanceID || o.BootGen != first.BootGen ||
				p != (position{o.HistoryID, o.LeaderTerm, o.AppliedLSN, o.Role}) {
				return position{}, errors.New("causalslab: invalid observation batch")
			}
		}
	}
	return p, nil
}

func (c *Client) call(ctx context.Context, method string, params, out any) error {
	read := method == "epoch_observe" || method == "epoch_info"
	if c.replicas != nil {
		return c.replicas.call(ctx, method, params, out, read)
	}
	_, err := c.request(ctx, method, params, out, read)
	return err
}

func (c *Client) write(ctx context.Context, method string, params any) (Receipt, error) {
	var r Receipt
	if err := c.call(ctx, method, params, &r); err != nil {
		return Receipt{}, err
	}
	return r, nil
}

// Register installs a node after its parents. Repeating the same definition
// is a no-op. Use Link to add a dependency to an existing node.
func (c *Client) Register(ctx context.Context, id string, parents ...string) (Receipt, error) {
	return c.write(ctx, "epoch_register", map[string]any{"id": id, "parents": parents})
}

// Link adds parent as an input to id. A new edge invalidates id and its consumers.
func (c *Client) Link(ctx context.Context, id, parent string) (Receipt, error) {
	return c.write(ctx, "epoch_link", map[string]any{"id": id, "parent": parent})
}

type batchRequest struct {
	IDs []string `json:"ids"`
}

// BatchObserve reads a consistent cut in caller order, including duplicates.
// Inputs is a detached map of direct parent epochs. Fresh says whether Value
// is the most recent successful result and still applies.
func (c *Client) BatchObserve(ctx context.Context, ids ...string) ([]Observation, error) {
	if len(ids) == 0 {
		return nil, errors.New("causalslab: expected at least one ID")
	}
	var result []Observation
	if err := c.call(ctx, "epoch_observe", batchRequest{ids}, &result); err != nil {
		return nil, err
	}
	return result, nil
}

// Observe pins the target and its inputs to this boot. Observe before reading
// any external inputs and carry this observation unchanged through computation.
func (c *Client) Observe(ctx context.Context, id string) (Observation, error) {
	result, err := c.BatchObserve(ctx, id)
	if err != nil {
		return Observation{}, err
	}
	return result[0], nil
}

// CommitIfFresh atomically publishes value and advances the target and its
// descendants, consuming the observation. It never refreshes an old pin.
func (c *Client) CommitIfFresh(ctx context.Context, o Observation, value string) (Receipt, error) {
	if !utf8.ValidString(value) {
		return Receipt{}, errors.New("causalslab: expected UTF-8")
	}
	return c.write(ctx, "epoch_commit", map[string]any{"observation": o, "value": value})
}

// Invalidate advances id and its descendants, clearing their old results.
// A concurrent edit can return ErrStale between the read and the bump.
func (c *Client) Invalidate(ctx context.Context, id string) (Receipt, error) {
	o, err := c.Observe(ctx, id)
	if err != nil {
		return Receipt{}, err
	}
	return c.InvalidateIfFresh(ctx, o)
}

func (c *Client) InvalidateIfFresh(ctx context.Context, o Observation) (Receipt, error) {
	return c.write(ctx, "epoch_invalidate", map[string]Observation{"observation": o})
}

// Info returns the boot fence, graph frontier and measured recovery duration.
func (c *Client) Info(ctx context.Context) (Info, error) {
	var info Info
	if err := c.call(ctx, "epoch_info", nil, &info); err != nil {
		return Info{}, err
	}
	return info, nil
}

// Compact publishes a checkpoint and rotates the WAL on a configured daemon.
func (c *Client) Compact(ctx context.Context) (Info, error) {
	var info Info
	if err := c.call(ctx, "epoch_compact", nil, &info); err != nil {
		return Info{}, err
	}
	return info, nil
}
