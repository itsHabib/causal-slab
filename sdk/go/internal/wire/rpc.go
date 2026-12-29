// Package wire shares the JSON-RPC client and message shapes between
// the SDK and the daemon without importing the daemon's journal backends.
package wire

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
	"unicode/utf8"
)

const MaxBytes = 8 << 20

var ErrRequestTooLarge = errors.New("cluster: request too large")

// RPCError carries a JSON-RPC 2.0 error. Application errors use -320xx.
type RPCError struct {
	Code       int    `json:"code"`
	Message    string `json:"message"`
	LeaderHint string `json:"leader_hint,omitempty"`
}

func (e *RPCError) Error() string { return e.Message }

type Request struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id,omitempty"`
	Method  string          `json:"method"`
	Params  json.RawMessage `json:"params,omitempty"`
}

type Response struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id"`
	Result  json.RawMessage `json:"result,omitempty"`
	Error   *RPCError       `json:"error,omitempty"`
}

func Decode(raw []byte, v any) error {
	if !utf8.Valid(raw) || !json.Valid(raw) {
		return errors.New("cluster: malformed JSON")
	}
	d := json.NewDecoder(bytes.NewReader(raw))
	d.DisallowUnknownFields()
	return d.Decode(v)
}

// Epoch observations are local to one authority. Gossip can invalidate a
// registered input, but cannot publish a verdict on another node's behalf.
type Observation struct {
	ID          string            `json:"id"`
	InstanceID  string            `json:"instance_id"`
	BootGen     uint64            `json:"boot_gen"`
	CausalEpoch uint64            `json:"causal_epoch"`
	Inputs      map[string]uint64 `json:"inputs"`
	Commits     uint64            `json:"commits"`
	Fresh       bool              `json:"fresh"`
	Value       string            `json:"value"`
	LeaderTerm  uint64            `json:"leader_term,omitempty"`
	AppliedLSN  uint64            `json:"applied_lsn,omitempty"`
	HistoryID   string            `json:"history_id,omitempty"`
	Role        string            `json:"role,omitempty"`
}

// Receipt identifies one serialized change. A repeated registration or link
// returns the current frontier without advancing it.
type Receipt struct {
	ServerInstanceEpoch uint64 `json:"server_instance_epoch"`
	CausalEpoch         uint64 `json:"causal_epoch"`
	LeaderTerm          uint64 `json:"leader_term,omitempty"`
	AppliedLSN          uint64 `json:"applied_lsn,omitempty"`
	HistoryID           string `json:"history_id,omitempty"`
	Role                string `json:"role,omitempty"`
}

type EpochInfo struct {
	InstanceID          string `json:"instance_id"`
	BootGen             uint64 `json:"boot_gen"`
	ServerInstanceEpoch uint64 `json:"server_instance_epoch"`
	Nodes               int    `json:"nodes"`
	RecoveryNS          int64  `json:"recovery_ns"`
	TruncatedBytes      int64  `json:"truncated_bytes"`
	LeaderTerm          uint64 `json:"leader_term,omitempty"`
	AppliedLSN          uint64 `json:"applied_lsn,omitempty"`
	HistoryID           string `json:"history_id,omitempty"`
	Role                string `json:"role,omitempty"`
	LeaderHint          string `json:"leader_hint,omitempty"`
}

// Standalone replies retain the original shape. Even an empty standby
// advertises a concrete applied position before its first transfer.
func (info EpochInfo) MarshalJSON() ([]byte, error) {
	type plain EpochInfo
	if info.Role != "" {
		return json.Marshal(struct {
			plain
			LeaderTerm uint64 `json:"leader_term"`
			AppliedLSN uint64 `json:"applied_lsn"`
		}{plain(info), info.LeaderTerm, info.AppliedLSN})
	}
	return json.Marshal(plain(info))
}

const (
	StaleCode      = -32004
	StorageCode    = -32005
	NotPrimaryCode = -32006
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

// Initialized reports whether the client has a configured endpoint.
func (c *Client) Initialized() bool { return c != nil && c.endpoint != "" }

// CloseIdleConnections releases the HTTP connection pool.
func (c *Client) CloseIdleConnections() { c.http.CloseIdleConnections() }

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
	body, err := json.Marshal(Request{JSONRPC: "2.0", ID: json.RawMessage("1"), Method: method, Params: p})
	if err != nil {
		return err
	}
	if len(body) > MaxBytes {
		return ErrRequestTooLarge
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.endpoint, bytes.NewReader(body))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	switch method {
	case "epoch_info", "epoch_observe", "clock", "state":
		// Pure read RPCs use POST for JSON-RPC framing; allow net/http to
		// redial once if an already-pooled keep-alive socket closed idle.
		req.Header.Set("Idempotency-Key", method)
	}
	r, err := c.http.Do(req)
	if err != nil {
		return err
	}
	defer r.Body.Close()
	if r.StatusCode != http.StatusOK {
		return fmt.Errorf("cluster: peer returned HTTP %d", r.StatusCode)
	}
	raw, err := io.ReadAll(io.LimitReader(r.Body, MaxBytes+1))
	if err != nil {
		return fmt.Errorf("cluster: reading RPC reply: %w", err)
	}
	var reply Response
	if len(raw) > MaxBytes || Decode(raw, &reply) != nil || reply.JSONRPC != "2.0" ||
		string(reply.ID) != "1" || (len(reply.Result) == 0) == (reply.Error == nil) {
		return errors.New("cluster: invalid JSON-RPC reply")
	}
	if reply.Error != nil {
		return reply.Error
	}
	if out != nil {
		fresh := reflect.New(dst.Elem().Type())
		if err := Decode(reply.Result, fresh.Interface()); err != nil {
			return err
		}
		dst.Elem().Set(fresh.Elem())
	}
	return nil
}
