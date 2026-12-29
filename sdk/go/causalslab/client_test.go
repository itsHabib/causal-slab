package causalslab_test

import (
	"bytes"
	"context"
	"errors"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync"
	"syscall"
	"testing"

	slab "github.com/itsHabib/causal-slab/sdk/go/causalslab"
	"github.com/itsHabib/causal-slab/sdk/go/cluster"
)

type errReadCloser struct{ err error }

func (e errReadCloser) Read([]byte) (int, error) { return 0, e.err }
func (e errReadCloser) Close() error             { return nil }

type wire struct {
	node                            *cluster.Node
	dropBefore, dropAfter, rstAfter bool
	calls                           int
	mu                              sync.Mutex
}

// Exercise the real HTTP handler without opening a listening socket.
func (w *wire) RoundTrip(req *http.Request) (*http.Response, error) {
	defer req.Body.Close()
	w.mu.Lock()
	w.calls++
	before, after, rst := w.dropBefore, w.dropAfter, w.rstAfter
	w.dropBefore, w.dropAfter, w.rstAfter = false, false, false
	w.mu.Unlock()
	if before {
		return nil, io.EOF
	}
	result := httptest.NewRecorder()
	w.node.ServeHTTP(result, req)
	if after {
		return nil, io.ErrUnexpectedEOF
	}
	resp := result.Result()
	if rst {
		resp.Body = errReadCloser{err: &net.OpError{Op: "read", Net: "tcp", Err: syscall.ECONNRESET}}
	}
	return resp, nil
}

func must(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

func connect(t *testing.T, cfg cluster.Config) (*slab.Client, *wire) {
	t.Helper()
	node, err := cluster.NewNode(cfg)
	must(t, err)
	w := &wire{node: node}
	client, err := slab.NewClient("http://node.invalid", w)
	must(t, err)
	t.Cleanup(func() { must(t, client.Close()); must(t, w.node.Close()) })
	return client, w
}

func TestClientReconnectNeverRebases(t *testing.T) {
	ctx := context.Background()
	cfg := cluster.Config{ID: "sdk", WAL: filepath.Join(t.TempDir(), "graph.wal"), Sync: "batch"}
	cfg.Snapshot = cfg.WAL + ".snap"
	c, w := connect(t, cfg)
	for _, id := range []string{"input", "test", "other"} {
		_, err := c.Register(ctx, id)
		must(t, err)
	}
	old, err := c.Observe(ctx, "test")
	must(t, err)
	_, err = c.Link(ctx, "test", "input")
	must(t, err)
	if _, err = c.CommitIfFresh(ctx, old, "old"); !errors.Is(err, slab.ErrStale) {
		t.Fatal(err)
	}
	pins, err := c.BatchObserve(ctx, "other", "test", "other")
	must(t, err)
	if len(pins) != 3 || pins[1].Inputs["input"] != 1 {
		t.Fatal(pins)
	}
	_, err = c.Invalidate(ctx, "input")
	must(t, err)
	if _, err = c.CommitIfFresh(ctx, pins[1], "late"); !errors.Is(err, slab.ErrStale) {
		t.Fatal(err)
	}
	_, err = c.CommitIfFresh(ctx, pins[2], "survives")
	must(t, err)
	old, err = c.Observe(ctx, "other")
	must(t, err)
	info, err := c.Compact(ctx)
	must(t, err)
	must(t, w.node.Close())
	w.node, err = cluster.NewNode(cfg)
	must(t, err)
	w.dropBefore = true
	calls := w.calls
	now, err := c.Observe(ctx, "other")
	must(t, err)
	if w.calls != calls+2 || now.BootGen != info.BootGen+1 || now.InstanceID == old.InstanceID ||
		now.Value != "survives" || !now.Fresh || now.CausalEpoch != old.CausalEpoch {
		t.Fatal(now)
	}
	if _, err = c.CommitIfFresh(ctx, old, "replayed"); !errors.Is(err, slab.ErrStale) {
		t.Fatal(err)
	}
	if _, err = c.InvalidateIfFresh(ctx, old); !errors.Is(err, slab.ErrStale) {
		t.Fatal(err)
	}
	w.dropAfter = true
	calls = w.calls
	if _, err = c.CommitIfFresh(ctx, now, "durable"); !errors.Is(err, slab.ErrUnknownOutcome) || w.calls != calls+1 {
		t.Fatal(w.calls, err)
	}
	got, err := c.Observe(ctx, "other")
	must(t, err)
	if got.Commits != 2 || got.Value != "durable" {
		t.Fatal(got)
	}
	if _, err = c.CommitIfFresh(ctx, now, "retry"); !errors.Is(err, slab.ErrStale) {
		t.Fatal(err)
	}
}

func TestConcurrentGuardAndFailedRead(t *testing.T) {
	c, _ := connect(t, cluster.Config{ID: "shared"})
	ctx := context.Background()
	_, err := c.Register(ctx, "source")
	must(t, err)
	_, err = c.Register(ctx, "test", "source")
	must(t, err)
	pin, err := c.Observe(ctx, "test")
	must(t, err)
	results := make(chan error, 32)
	for range cap(results) {
		go func() {
			_, err := c.CommitIfFresh(ctx, pin, "passed")
			results <- err
		}()
	}
	wins := 0
	for range cap(results) {
		if err := <-results; err == nil {
			wins++
		} else if !errors.Is(err, slab.ErrStale) {
			t.Fatal(err)
		}
	}
	if wins != 1 {
		t.Fatal(wins)
	}
	if _, err := c.BatchObserve(ctx, "source", "missing"); err == nil {
		t.Fatal("read partial batch")
	}
	if _, err := c.BatchObserve(ctx); err == nil {
		t.Fatal("read empty batch")
	}
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := c.Info(cancelled); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	if _, err := slab.NewClient("file:///tmp", nil); err == nil {
		t.Fatal("invalid URL")
	}
}

func TestStreamRejectsIncompleteReplies(t *testing.T) {
	for _, reply := range []string{"", `{"jsonrpc":"2.0","id":1,"result":[] }`,
		`{"jsonrpc":"2.0","id":1,"result":[{"id":"wrong"}]}`} {
		var wire bytes.Buffer
		c := slab.NewStream(strings.NewReader(reply+"\n"), &wire)
		if _, err := c.Observe(context.Background(), "target"); err == nil {
			t.Fatal(reply)
		}
		if strings.Count(wire.String(), "\n") != 1 {
			t.Fatal(wire.String())
		}
		must(t, c.Close())
	}
}

func TestStreamRejectsUnterminatedAckAndStopsWriting(t *testing.T) {
	var requests bytes.Buffer
	reply := `{"jsonrpc":"2.0","id":1,"result":{"server_instance_epoch":1,"causal_epoch":1}}`
	c := slab.NewStream(strings.NewReader(reply), &requests)
	defer c.Close()
	for _, id := range []string{"first", "second"} {
		if _, err := c.Register(context.Background(), id); !errors.Is(err, slab.ErrUnknownOutcome) {
			t.Fatalf("%s: %v", id, err)
		}
	}
	if strings.Count(requests.String(), "\n") != 1 {
		t.Fatal(requests.String())
	}
}

func TestMidBodyResetReconnectCompactValidationAndOversizedPreWire(t *testing.T) {
	ctx := context.Background()
	c, w := connect(t, cluster.Config{ID: "rst"})
	_, err := c.Register(ctx, "node")
	must(t, err)

	// 1. Mid-body TCP ECONNRESET after HTTP 200 headers must reconnect on read.
	w.rstAfter = true
	calls := w.calls
	obs, err := c.Observe(ctx, "node")
	must(t, err)
	if w.calls != calls+2 || obs.ID != "node" {
		t.Fatalf("expected reconnect after mid-body RST, calls=%d obs=%+v", w.calls-calls, obs)
	}

	// 2. Empty/malformed Compact reply must fail closed with ErrUnknownOutcome.
	var compactWire bytes.Buffer
	sc := slab.NewStream(strings.NewReader(`{"jsonrpc":"2.0","id":1,"result":{}}`+"\n"), &compactWire)
	defer sc.Close()
	if _, err := sc.Compact(ctx); !errors.Is(err, slab.ErrUnknownOutcome) {
		t.Fatalf("expected ErrUnknownOutcome on empty Compact result, got %v", err)
	}

	// 3. Pre-wire >8 MiB local rejection must not report ErrUnknownOutcome.
	calls = w.calls
	huge := strings.Repeat("a", (8<<20)+64)
	if _, err := c.CommitIfFresh(ctx, obs, huge); err == nil || errors.Is(err, slab.ErrUnknownOutcome) || w.calls != calls {
		t.Fatalf("expected local size error without wire call or ErrUnknownOutcome, got err=%v calls=%d", err, w.calls-calls)
	}

	// 4. Start must not overwrite spare capacity in caller's args slice.
	full := make([]string, 2, 3)
	full[0] = "--invalid-flag"
	full[1] = "KEEP"
	_, _ = slab.Start(ctx, "/nonexistent/slabd", full[:1]...)
	if full[1] != "KEEP" {
		t.Fatalf("Start mutated caller backing array: %q", full[1])
	}
}
