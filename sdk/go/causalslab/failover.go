package causalslab

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"

	"github.com/itsHabib/causal-slab/sdk/go/internal/wire"
)

var (
	// ErrNotPrimary indicates a definitive refusal. The mutation did not run.
	ErrNotPrimary = errors.New("causalslab: NOT_PRIMARY")
	// ErrBehind means a replica cannot prove it covers this session's history.
	ErrBehind = errors.New("causalslab: incompatible history or replica behind session watermark")
)

// NotPrimaryError carries a diagnostic hint. Clients only contact explicitly
// configured endpoints, never a URL learned from a response.
type NotPrimaryError struct{ LeaderHint string }

func (e *NotPrimaryError) Error() string { return ErrNotPrimary.Error() }
func (e *NotPrimaryError) Unwrap() error { return ErrNotPrimary }

type position struct {
	history   string
	term, lsn uint64
	role      string
}

type replicaSet struct {
	turn   chan struct{}
	peers  []*Client
	active int
	floor  position
}

// NewMultiClient connects to the primary of a replicated group. A single
// Client serializes calls across endpoints to keep a monotone session.
// Use NewClient for a direct read from a particular standby.
func NewMultiClient(roots []string, transport http.RoundTripper) (*Client, error) {
	if len(roots) == 0 {
		return nil, errors.New("causalslab: expected at least one endpoint")
	}
	s := &replicaSet{turn: make(chan struct{}, 1)}
	for _, root := range roots {
		peer, err := NewClient(root, transport)
		if err != nil {
			return nil, err
		}
		peer.reconnect = false // try the next configured peer first
		s.peers = append(s.peers, peer)
	}
	return &Client{replicas: s}, nil
}

// Streams is one caller-owned newline-delimited request/reply channel.
type Streams struct {
	Reader io.Reader
	Writer io.Writer
}

// NewMultiStream provides the same failover policy over independent streams.
// A stream with a lost reply is never reused.
func NewMultiStream(streams ...Streams) (*Client, error) {
	if len(streams) == 0 {
		return nil, errors.New("causalslab: expected at least one stream")
	}
	s := &replicaSet{turn: make(chan struct{}, 1)}
	for _, pair := range streams {
		if pair.Reader == nil || pair.Writer == nil {
			return nil, errors.New("causalslab: expected a reader and writer")
		}
		s.peers = append(s.peers, NewStream(pair.Reader, pair.Writer))
	}
	return &Client{replicas: s}, nil
}

func (s *replicaSet) advance(p position, hint string) error {
	// A newer term alone says nothing about the length of the recovered log.
	if p.history == "" || p.term == 0 || p.lsn == 0 ||
		s.floor.history != "" && p.history != s.floor.history ||
		p.term < s.floor.term || p.lsn < s.floor.lsn {
		return ErrBehind
	}
	if p.role != "primary" {
		return &NotPrimaryError{LeaderHint: hint}
	}
	s.floor = p
	return nil
}

func (s *replicaSet) call(ctx context.Context, method string, params, out any, read bool) error {
	// Keep the probe, call and watermark update in one session order.
	// A caller waiting behind a slow peer can still cancel its own request.
	select {
	case s.turn <- struct{}{}:
		defer func() { <-s.turn }()
	case <-ctx.Done():
		return ctx.Err()
	}
	var failure error
	start := s.active
	for offset := range s.peers {
		i := (start + offset) % len(s.peers)
		peer := s.peers[i]
		// Probe before sending anything that could change state. This also
		// avoids interpreting an unknown ID on a lagging standby as authoritative.
		var info Info
		p, err := peer.request(ctx, "epoch_info", nil, &info, true)
		if err == nil {
			err = s.advance(p, info.LeaderHint)
		}
		if err != nil {
			failure = err
			continue
		}
		s.active = i
		if method == "epoch_info" {
			*out.(*Info) = info
		} else {
			switch method {
			case "epoch_register", "epoch_link":
				params.(map[string]any)["expected_history"] = p.history
			case "epoch_compact":
				params = map[string]any{"expected_history": p.history}
			}
			p, err = peer.request(ctx, method, params, out, read)
			if err != nil {
				if !retryOnAnotherPeer(err, read) {
					return err
				}
				failure = err
				continue
			}
			if err = s.advance(p, ""); err != nil {
				if !read {
					return fmt.Errorf("%w: inconsistent replica acknowledgement", ErrUnknownOutcome)
				}
				failure = err
				continue
			}
		}
		return nil
	}
	return failure
}

func retryOnAnotherPeer(err error, read bool) bool {
	if _, refused := err.(*NotPrimaryError); refused {
		return true
	}
	if !read || errors.Is(err, wire.ErrRequestTooLarge) {
		return false
	}
	var rpc *wire.RPCError
	return !errors.As(err, &rpc) || rpc.Code == wire.StorageCode
}

// Promote explicitly elects this standby at the specified next term. Use a
// direct endpoint. A promotion is never redirected or replayed.
func (c *Client) Promote(ctx context.Context, minTerm uint64) (Info, error) {
	if c.replicas != nil || minTerm == 0 {
		return Info{}, errors.New("causalslab: promote a direct endpoint at a positive next term")
	}
	var info Info
	if err := c.call(ctx, "epoch_promote", map[string]uint64{"min_term": minTerm}, &info); err != nil {
		return Info{}, err
	}
	if info.Role != "primary" || info.LeaderTerm != minTerm {
		return Info{}, ErrUnknownOutcome
	}
	return info, nil
}

// SyncReplicas waits for all configured replicas of this particular primary.
func (c *Client) SyncReplicas(ctx context.Context) (Info, error) {
	if c.replicas != nil {
		return Info{}, errors.New("causalslab: sync a direct primary endpoint")
	}
	var info Info
	if err := c.call(ctx, "epoch_sync", nil, &info); err != nil {
		return Info{}, err
	}
	return info, nil
}
