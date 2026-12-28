package cluster

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"reflect"
	"time"
)

// Client sends JSON-RPC requests to a slabd endpoint through the supplied
// transport. A transport can dispatch directly to ServeHTTP in memory.
type Client struct {
	endpoint string
	http     *http.Client
}

// NewClient accepts an HTTP(S) root, without credentials, query or fragment.
// Redirects are disabled so a peer cannot forward state to another endpoint.
func NewClient(root string, transport http.RoundTripper) (*Client, error) {
	u, err := url.Parse(root)
	if err != nil || u.Scheme != "http" && u.Scheme != "https" || u.Hostname() == "" ||
		u.User != nil || u.RawQuery != "" || u.ForceQuery || u.Fragment != "" ||
		u.Path != "" && u.Path != "/" && u.Path != "/rpc" {
		return nil, errors.New("cluster: expected an HTTP(S) service root")
	}
	u.Path, u.RawPath = "/rpc", ""
	if transport == nil {
		transport = &http.Transport{IdleConnTimeout: 30 * time.Second}
	}
	return &Client{endpoint: u.String(), http: &http.Client{
		Transport:     transport,
		CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
	}}, nil
}

// Call replaces the pointed-to result only after decoding a complete reply.
// In particular, a reused destination must not retain an earlier replica's
// map entries or join two unrelated causal clocks.
func (c *Client) Call(ctx context.Context, method string, params, out any) error {
	dst := reflect.ValueOf(out)
	if out != nil && (dst.Kind() != reflect.Pointer || dst.IsNil()) {
		return errors.New("cluster: expected a non-nil result pointer")
	}
	if _, ok := ctx.Deadline(); !ok {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, 10*time.Second)
		defer cancel()
	}
	var p json.RawMessage
	var err error
	if params != nil {
		p, err = json.Marshal(params)
		if err != nil {
			return err
		}
	}
	body, err := json.Marshal(request{JSONRPC: "2.0", ID: json.RawMessage("1"), Method: method, Params: p})
	if err != nil {
		return err
	}
	if len(body) > maxRPCBytes {
		return errors.New("cluster: request too large")
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.endpoint, bytes.NewReader(body))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	r, err := c.http.Do(req)
	if err != nil {
		return err
	}
	defer r.Body.Close()
	if r.StatusCode != http.StatusOK {
		return fmt.Errorf("cluster: peer returned HTTP %d", r.StatusCode)
	}
	raw, err := io.ReadAll(io.LimitReader(r.Body, maxRPCBytes+1))
	if err != nil {
		return err
	}
	var reply response
	if len(raw) > maxRPCBytes || decodeJSON(raw, &reply) != nil || reply.JSONRPC != "2.0" ||
		string(reply.ID) != "1" || (len(reply.Result) == 0) == (reply.Error == nil) {
		return errors.New("cluster: invalid JSON-RPC reply")
	}
	if reply.Error != nil {
		return reply.Error
	}
	if out != nil {
		fresh := reflect.New(dst.Elem().Type())
		if err := decodeJSON(reply.Result, fresh.Interface()); err != nil {
			return err
		}
		dst.Elem().Set(fresh.Elem())
	}
	return nil
}

// Sync exchanges cumulative snapshots with peer in both directions. A failed
// round trip fences the worker. Use a caller-supplied deadline per peer. No
// node lock is held while waiting for the remote reply.
func (n *Node) Sync(ctx context.Context, id string, peer *Client) error {
	if peer == nil || peer.endpoint == "" {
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
