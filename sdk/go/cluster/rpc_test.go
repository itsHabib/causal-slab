package cluster_test

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/itsHabib/causal-slab/sdk/go/cluster"
)

type capture struct {
	header http.Header
	status int
	bytes.Buffer
}

func (w *capture) Header() http.Header  { return w.header }
func (w *capture) WriteHeader(code int) { w.status = code }

type link struct {
	to      http.Handler
	blocked atomic.Bool
}

func (l *link) RoundTrip(req *http.Request) (*http.Response, error) {
	defer req.Body.Close()
	if l.blocked.Load() {
		return nil, errors.New("partitioned link")
	}
	w := &capture{header: make(http.Header), status: http.StatusOK}
	l.to.ServeHTTP(w, req)
	return &http.Response{
		Header: w.header, StatusCode: w.status, Request: req,
		Body: io.NopCloser(&w.Buffer),
	}, nil
}

func client(t *testing.T, to http.Handler) (*cluster.Client, *link) {
	t.Helper()
	wire := &link{to: to}
	c, err := cluster.NewClient("http://peer.invalid", wire)
	check(t, err)
	return c, wire
}

func TestPartitionHealWithConcurrentRetirement(t *testing.T) {
	ctx := context.Background()
	a := newNode(t, cluster.Config{ID: "a", Peers: []string{"b", "c"}})
	b := newNode(t, cluster.Config{ID: "b", Peers: []string{"a", "c"}})
	c := newNode(t, cluster.Config{ID: "c", Peers: []string{"a", "b"}})
	ca, _ := client(t, a)
	cb, ab := client(t, b)
	cc, _ := client(t, c)
	var written struct {
		Clock cluster.Vector `json:"clock"`
	}
	check(t, ca.Call(ctx, "observe", map[string]string{"id": "fix", "content": "try"}, &written))
	if !reflect.DeepEqual(written.Clock, cluster.Vector{"a": 1}) {
		t.Fatal("missing clock in write receipt")
	}
	var read cluster.Envelope
	err := cb.Call(ctx, "state", map[string]any{"min_clock": written.Clock}, &read)
	var rpc *cluster.RPCError
	if !errors.As(err, &rpc) || rpc.Code != -32001 {
		t.Fatalf("read before delivery was not fenced: %v", err)
	}
	check(t, a.Sync(ctx, "b", cb))
	check(t, b.Sync(ctx, "c", cc))
	before := snapshot(t, c)
	ab.blocked.Store(true)
	check(t, ca.Call(ctx, "rule_out", map[string]string{
		"id": "fix", "description": "accept a partial response", "falsifying_trace": "short write",
	}, &written))
	if err := a.Sync(ctx, "b", cb); err == nil {
		t.Fatal("partition did not interrupt gossip")
	}
	observe(t, b, "other", "preserve")
	observe(t, b, "fix", "concurrent higher tick")
	observe(t, c, "result", "unrelated")
	if snapshot(t, b).Records["fix"].RuledOut() {
		t.Fatal("isolated peer learned about a disconnected writer")
	}
	ab.blocked.Store(false)
	check(t, a.Sync(ctx, "b", cb))
	check(t, b.Sync(ctx, "c", cc))
	check(t, c.Sync(ctx, "a", ca))
	for _, n := range []*cluster.Node{a, b, c} {
		got := merge(t, n, before) // delayed, stale packet
		if !reflect.DeepEqual(got, snapshot(t, a)) || !reflect.DeepEqual(got.Clock, cluster.Vector{"a": 2, "b": 2, "c": 1}) {
			t.Fatalf("partition did not converge: %+v", got)
		}
		if got.Records["fix"].FalsifyingTrace != "short write" || got.Records["result"].Content != "unrelated" ||
			got.Records["other"].Content != "preserve" {
			t.Fatalf("lost tombstone or independent fact: %+v", got)
		}
	}
	check(t, cb.Call(ctx, "state", map[string]any{"min_clock": written.Clock}, &read))
	if read.Node != "b" || !read.State.Records["fix"].RuledOut() {
		t.Fatalf("bad fenced read: %+v", read)
	}
	if err := cc.Call(ctx, "observe", map[string]string{"id": "fix", "content": "retry"}, nil); !errors.As(err, &rpc) || rpc.Code != -32002 {
		t.Fatalf("late write escaped tombstone: %v", err)
	}
}

func TestJSONRPCStreamAndNotification(t *testing.T) {
	n := newNode(t, cluster.Config{ID: "local"})
	left, right := net.Pipe()
	defer left.Close()
	check(t, left.SetDeadline(time.Now().Add(5*time.Second)))
	done := make(chan error, 1)
	go func() {
		defer right.Close()
		done <- n.ServeJSON(right)
	}()
	input := bufio.NewReader(left)
	for _, tc := range []struct {
		raw  string
		code int
	}{
		{`{`, -32700},
		{`{"id":1,"method":"state"}`, -32600},
		{`{"jsonrpc":"2.0","id":false,"method":"state"}`, -32600},
		{`{"jsonrpc":"2.0","id":1,"method":"nope"}`, -32601},
		{`{"jsonrpc":"2.0","id":1,"method":"observe","params":{"content":"x"}}`, -32602},
		{`{"jsonrpc":"2.0","id":1,"method":"rule_out","params":{"id":"x"}}`, -32602},
		{`{"jsonrpc":"2.0","id":1,"method":"route","params":{"prefix_hashes":null}}`, -32602},
		{`{"jsonrpc":"2.0","id":1,"method":"complete","params":{"ticket":"a"}}`, -32602},
		{`{"jsonrpc":"2.0","id":1,"method":"state","params":{"typo":1}}`, -32602},
	} {
		_, err := fmt.Fprintln(left, tc.raw)
		check(t, err)
		line, err := input.ReadBytes('\n')
		check(t, err)
		var reply struct{ Error *cluster.RPCError }
		check(t, json.Unmarshal(line, &reply))
		if reply.Error == nil || reply.Error.Code != tc.code {
			t.Fatalf("request %s returned %s", tc.raw, line)
		}
	}
	_, err := fmt.Fprintln(left, `{"jsonrpc":"2.0","method":"observe","params":{"id":"f","content":"observed"}}`)
	check(t, err)
	_, err = fmt.Fprintln(left, `{"jsonrpc":"2.0","id":"read","method":"state"}`)
	check(t, err)
	line, err := input.ReadBytes('\n')
	check(t, err)
	var reply struct {
		ID     string
		Result cluster.Envelope
	}
	check(t, json.Unmarshal(line, &reply))
	if reply.ID != "read" || reply.Result.State.Records["f"].Content != "observed" {
		t.Fatalf("notification reordering or unexpected reply: %s", line)
	}
	check(t, left.Close())
	check(t, <-done)
}

func TestHTTPBoundary(t *testing.T) {
	n := newNode(t, cluster.Config{ID: "local"})
	for _, tc := range []struct {
		method, path, typ, origin string
		code                      int
	}{
		{"GET", "/rpc", "", "", 405},
		{"POST", "/", "application/json", "", 404},
		{"POST", "/rpc", "text/plain", "", 415},
		{"POST", "/rpc", "application/json", "https://page.invalid", 403},
		{"POST", "/rpc", "application/json; charset=utf-8", "", 204},
	} {
		req, err := http.NewRequest(tc.method, tc.path, strings.NewReader(`{"jsonrpc":"2.0","method":"state"}`))
		check(t, err)
		req.Header.Set("Content-Type", tc.typ)
		req.Header.Set("Origin", tc.origin)
		w := &capture{header: make(http.Header)}
		n.ServeHTTP(w, req)
		if w.status != tc.code || w.header.Get("Cache-Control") != "no-store" {
			t.Fatalf("%+v returned %d", tc, w.status)
		}
	}
	for _, url := range []string{"ftp://server", "http://host/path", "https://host/?a", "/rpc"} {
		if _, err := cluster.NewClient(url, nil); err == nil {
			t.Fatalf("accepted invalid peer URL %q", url)
		}
	}
	for _, raw := range []string{
		`{"jsonrpc":"2.0","id":2,"result":{}}`,
		`{"jsonrpc":"2.0","id":1,"result":{},"error":{"code":-1,"message":"bad"}}`,
		`{"jsonrpc":"2.0","id":1}`,
		`{}{}`,
	} {
		c, _ := client(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			fmt.Fprint(w, raw)
		}))
		if err := c.Call(context.Background(), "state", nil, nil); err == nil {
			t.Fatalf("accepted invalid reply %q", raw)
		}
	}
}

func TestDelayedHeartbeatCannotUndoNewerHealthReport(t *testing.T) {
	n := newNode(t, cluster.Config{ID: "a", Peers: []string{"b"}, SlotsPerWorker: 1})
	peer := newNode(t, cluster.Config{ID: "b"})
	arrived, resume := make(chan struct{}), make(chan struct{})
	c, _ := client(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		peer.ServeHTTP(w, r)
		close(arrived)
		<-resume
	}))
	done := make(chan error, 1)
	go func() { done <- n.Sync(context.Background(), "b", c) }()
	select {
	case <-arrived:
	case err := <-done:
		t.Fatalf("probe returned before entering the handler: %v", err)
	case <-time.After(5 * time.Second):
		close(resume)
		t.Fatal("probe never reached the handler")
	}
	check(t, n.MarkDown("b"))
	close(resume)
	check(t, <-done)
	r, err := n.Route(nil, nil)
	check(t, err)
	if _, err := n.Route(nil, nil); !errors.Is(err, cluster.ErrNoWorker) {
		t.Fatalf("late heartbeat revived failed worker: %v", err)
	}
	check(t, n.Complete(r.Ticket, false))
}

func TestCallReplacesPreviouslyReadState(t *testing.T) {
	a := newNode(t, cluster.Config{ID: "a"})
	b := newNode(t, cluster.Config{ID: "b"})
	c := newNode(t, cluster.Config{ID: "c"})
	left, _ := client(t, a)
	right, _ := client(t, b)
	floor, err := a.RuleOut("fix", "short write", "missing bytes")
	check(t, err)
	observe(t, a, "private-to-a", "not replicated yet")
	observe(t, b, "fix", "retry")
	ctx := context.Background()
	var v cluster.Envelope
	check(t, left.Call(ctx, "state", nil, &v))
	if !v.Ready {
		t.Fatal("expected the initial worker to be ready")
	}
	check(t, b.MarkDown("b"))
	check(t, right.Call(ctx, "state", nil, &v))
	if v.Ready || !reflect.DeepEqual(v.State, snapshot(t, b)) {
		t.Fatalf("reused storage fabricated a fence: %+v", v)
	}
	merge(t, c, v.State)
	if _, err := c.Snapshot(floor); !errors.Is(err, cluster.ErrBehind) {
		t.Fatalf("promised a tombstone that has not arrived: %v", err)
	}
	merge(t, c, snapshot(t, a))
	if !snapshot(t, c).Records["fix"].RuledOut() {
		t.Fatal("missing tombstone after heal")
	}
	invalid, _ := client(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprint(w, `{"jsonrpc":"2.0","id":1,"result":{"node":"mutated","ready":"bad"}}`)
	}))
	if err := invalid.Call(ctx, "state", nil, &v); err == nil || v.Node != "b" || !reflect.DeepEqual(v.State, snapshot(t, b)) {
		t.Fatal("invalid result partially changed caller state")
	}
}

func TestWorkerResetBetweenTwoSuccessfulPolls(t *testing.T) {
	n := newNode(t, cluster.Config{ID: "a", Peers: []string{"b"}})
	check(t, n.MarkDown("a"))
	peer := newNode(t, cluster.Config{ID: "b"})
	c, _ := client(t, peer)
	ctx := context.Background()
	check(t, n.Sync(ctx, "b", c))
	prefix := []string{fmt.Sprintf("%064x", 1)}
	first, err := n.Route(prefix, nil)
	check(t, err)
	check(t, n.Complete(first.Ticket, true))
	pending, err := n.Route(prefix, nil)
	check(t, err)
	if pending.Reused != 1 {
		t.Fatal("worker never warmed up")
	}
	for _, method := range []string{"worker_down", "worker_up"} {
		check(t, c.Call(ctx, method, map[string]string{"worker": "b"}, nil))
	}
	check(t, n.Sync(ctx, "b", c))
	if n.Complete(pending.Ticket, true) == nil {
		t.Fatal("retained a ticket from before the outage")
	}
	next, err := n.Route(prefix, nil)
	check(t, err)
	if next.Reused != 0 || next.Worker != "b" {
		t.Fatalf("expected a cold worker after reset: %+v", next)
	}
}

func TestClockRPCFencing(t *testing.T) {
	a := newNode(t, cluster.Config{ID: "a"})
	c, _ := client(t, a)
	ctx := context.Background()
	floor := observe(t, a, "probe:0", "ok")
	var got struct {
		Node  string         `json:"node"`
		Clock cluster.Vector `json:"clock"`
	}
	check(t, c.Call(ctx, "clock", map[string]any{"min_clock": floor}, &got))
	if got.Node != "a" || !got.Clock.Covers(floor) {
		t.Fatalf("unexpected clock reply: %+v", got)
	}
	ahead := cluster.Vector{"a": floor["a"] + 1}
	var rpcErr *cluster.RPCError
	if err := c.Call(ctx, "clock", map[string]any{"min_clock": ahead}, &got); !errors.As(err, &rpcErr) || rpcErr.Code != -32001 {
		t.Fatalf("expected -32001 behind fence, got %v", err)
	}
}
