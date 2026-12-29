package causalslab_test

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
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	slab "github.com/itsHabib/causal-slab/sdk/go/causalslab"
	"github.com/itsHabib/causal-slab/sdk/go/cluster"
	protocol "github.com/itsHabib/causal-slab/sdk/go/internal/wire"
)

func head(term, lsn uint64) slab.Info {
	return slab.Info{InstanceID: "boot", BootGen: term, LeaderTerm: term, AppliedLSN: lsn,
		HistoryID: "group", Role: "primary", Nodes: 1, ServerInstanceEpoch: 1}
}

func pinAt(h slab.Info) slab.Observation {
	return slab.Observation{ID: "node", InstanceID: h.InstanceID, BootGen: h.BootGen,
		Inputs: map[string]uint64{}, CausalEpoch: 1, HistoryID: h.HistoryID,
		LeaderTerm: h.LeaderTerm, AppliedLSN: h.AppliedLSN, Role: h.Role}
}

func ackAt(h slab.Info) slab.Receipt {
	return slab.Receipt{ServerInstanceEpoch: 2, CausalEpoch: 2, HistoryID: h.HistoryID,
		LeaderTerm: h.LeaderTerm, AppliedLSN: h.AppliedLSN, Role: h.Role}
}

type refusal struct {
	Code       int    `json:"code"`
	Message    string `json:"message"`
	LeaderHint string `json:"leader_hint,omitempty"`
}

func frame(result any) string {
	response := map[string]any{"jsonrpc": "2.0", "id": 1}
	if _, ok := result.(refusal); ok {
		response["error"] = result
	} else {
		response["result"] = result
	}
	data, err := json.Marshal(response)
	if err != nil {
		panic(err)
	}
	return string(data) + "\n"
}

func scripted(out *bytes.Buffer, results ...any) slab.Streams {
	var input strings.Builder
	for _, result := range results {
		input.WriteString(frame(result))
	}
	return slab.Streams{Reader: strings.NewReader(input.String()), Writer: out}
}

type rpcStep struct {
	host, method string
	reply        any // nil loses this reply
}

type scenario struct {
	t     *testing.T
	steps []rpcStep
}

func (s *scenario) RoundTrip(req *http.Request) (*http.Response, error) {
	defer req.Body.Close()
	var request struct{ Method string }
	must(s.t, json.NewDecoder(req.Body).Decode(&request))
	if len(s.steps) == 0 || req.URL.Host != s.steps[0].host || request.Method != s.steps[0].method {
		s.t.Fatalf("unexpected request %s %s, remaining %v", req.URL.Host, request.Method, s.steps)
	}
	r := s.steps[0].reply
	s.steps = s.steps[1:]
	if r == nil {
		return nil, io.EOF
	}
	if fault, ok := r.(error); ok {
		return nil, fault
	}
	return &http.Response{StatusCode: 200, Body: io.NopCloser(strings.NewReader(frame(r))), Request: req}, nil
}

func TestMultiClientChecksBothCoordinatesAndHistory(t *testing.T) {
	ctx := context.Background()
	unrelated := head(3, 40)
	unrelated.HistoryID = "unrelated"
	other := head(3, 14)
	other.Role = "standby"
	s := &scenario{t, []rpcStep{
		{"a", "epoch_info", head(2, 12)}, {"a", "epoch_register", ackAt(head(2, 13))},
		{"a", "epoch_info", nil}, {"b", "epoch_info", head(3, 12)}, // newer term, shorter log
		{"a", "epoch_info", head(1, 22)}, {"b", "epoch_info", unrelated},
		{"a", "epoch_info", other}, {"b", "epoch_info", head(3, 14)},
		{"b", "epoch_observe", []slab.Observation{pinAt(head(3, 13))}}, // changed after probe
		{"b", "epoch_info", head(3, 15)},
		{"b", "epoch_observe", []slab.Observation{pinAt(head(3, 15))}},
		{"b", "epoch_info", head(3, 15)}, {"b", "epoch_compact", head(3, 15)},
	}}
	c, err := slab.NewMultiClient([]string{"http://a", "http://b"}, s)
	must(t, err)
	defer c.Close()
	r, err := c.Register(ctx, "node")
	must(t, err)
	if r.AppliedLSN != 13 {
		t.Fatal(r)
	}
	if o, err := c.Observe(ctx, "node"); !errors.Is(err, slab.ErrBehind) || o.ID != "" {
		t.Fatal(o, err)
	}
	if info, err := c.Info(ctx); !errors.Is(err, slab.ErrBehind) || info.InstanceID != "" {
		t.Fatal(info, err)
	}
	if _, err := c.Observe(ctx, "node"); !errors.Is(err, slab.ErrBehind) {
		t.Fatal(err)
	}
	o, err := c.Observe(ctx, "node")
	must(t, err)
	if o.LeaderTerm != 3 || o.AppliedLSN != 15 {
		t.Fatal(o)
	}
	_, err = c.Compact(ctx)
	must(t, err)
	if len(s.steps) != 0 {
		t.Fatal(s.steps)
	}
}

func TestMultiStreamNotPrimaryDoesNotRebaseGuard(t *testing.T) {
	ctx := context.Background()
	h := head(1, 8)
	next := head(2, 9)
	rejected := refusal{-32006, "NOT_PRIMARY", "http://unconfigured.invalid"}
	var a, b bytes.Buffer
	c, err := slab.NewMultiStream(
		scripted(&a, h, []slab.Observation{pinAt(h)}, h, rejected),
		scripted(&b, next, refusal{-32004, "stale observation", ""}, next))
	must(t, err)
	defer c.Close()
	pin, err := c.Observe(ctx, "node")
	must(t, err)
	if _, err := c.CommitIfFresh(ctx, pin, "old"); !errors.Is(err, slab.ErrStale) {
		t.Fatal(err)
	}
	first := bytes.Split(bytes.TrimSpace(a.Bytes()), []byte("\n"))
	second := bytes.Split(bytes.TrimSpace(b.Bytes()), []byte("\n"))
	if len(first) != 4 || len(second) != 2 || !bytes.Equal(first[3], second[1]) {
		t.Fatal(a.String(), b.String())
	}
	var sent struct {
		Params struct{ Observation slab.Observation }
	}
	must(t, json.Unmarshal(second[1], &sent))
	if !reflect.DeepEqual(sent.Params.Observation, pin) {
		t.Fatal(sent)
	}
	// Even a stale-guard rejection tells us which endpoint to prefer.
	previous := a.Len()
	info, err := c.Info(ctx)
	must(t, err)
	if a.Len() != previous || info.LeaderTerm != next.LeaderTerm {
		t.Fatal(info, a.String())
	}
}

func TestMultiStreamNeverReplaysAmbiguousMutation(t *testing.T) {
	h := head(2, 5)
	for _, reply := range []any{nil, refusal{-32005, "storage", ""}, refusal{-32006, "", ""}, ackAt(head(3, 4)), slab.Receipt{}} {
		var a, b bytes.Buffer
		first := scripted(&a, h)
		if reply != nil {
			first = scripted(&a, h, reply)
		}
		c, err := slab.NewMultiStream(first, scripted(&b, head(3, 8)))
		must(t, err)
		_, err = c.Register(context.Background(), "node")
		if !errors.Is(err, slab.ErrUnknownOutcome) || b.Len() != 0 || strings.Count(a.String(), "epoch_register") != 1 {
			t.Fatal(reply, err, a.String(), b.String())
		}
		must(t, c.Close())
	}
}

func TestDirectStreamStandbyAndIncoherentBatch(t *testing.T) {
	ctx := context.Background()
	h := head(0, 0)
	h.Role, h.Nodes, h.ServerInstanceEpoch = "standby", 0, 0
	var out bytes.Buffer
	in := scripted(&out, h, refusal{-32006, "NOT_PRIMARY", "other"},
		[]slab.Observation{pinAt(head(1, 2)), pinAt(head(1, 3))})
	c := slab.NewStream(in.Reader, in.Writer)
	defer c.Close()
	info, err := c.Info(ctx)
	must(t, err)
	if info.Role != "standby" || info.AppliedLSN != 0 {
		t.Fatal(info)
	}
	_, err = c.Register(ctx, "node")
	var refused *slab.NotPrimaryError
	if !errors.Is(err, slab.ErrNotPrimary) || !errors.As(err, &refused) || refused.LeaderHint != "other" {
		t.Fatal(err)
	}
	if pins, err := c.BatchObserve(ctx, "node", "node"); err == nil || len(pins) != 0 {
		t.Fatalf("mixed cuts: %v, %v", pins, err)
	}
	if _, err := slab.NewMultiStream(); err == nil {
		t.Fatal("empty stream list")
	}
	if _, err := slab.NewMultiClient([]string{"http://a", "file:///invalid"}, nil); err == nil {
		t.Fatal("untrusted URI")
	}
}

// Block a real stream read. A second caller must be able to leave the
// session queue without consuming the first caller's response.
func TestMultiClientCancellationWhileWaiting(t *testing.T) {
	reader, writer := io.Pipe()
	defer reader.Close()
	defer writer.Close()
	request, output := io.Pipe()
	defer request.Close()
	defer output.Close()
	c, err := slab.NewMultiStream(slab.Streams{Reader: reader, Writer: output})
	must(t, err)
	defer c.Close()
	first := make(chan error, 1)
	go func() {
		_, err := c.Info(context.Background())
		first <- err
	}()
	must(t, json.NewDecoder(request).Decode(new(any)))
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	second := make(chan error, 1)
	go func() {
		_, err := c.Info(ctx)
		second <- err
	}()
	select {
	case err := <-second:
		if !errors.Is(err, context.Canceled) {
			t.Fatal(err)
		}
	case <-time.After(time.Second):
		t.Fatal("canceled request blocked on another caller")
	}
	_, err = io.WriteString(writer, frame(head(1, 2)))
	must(t, err)
	must(t, <-first)
}

func TestMultiClientTransportFailureCannotRedirectMutation(t *testing.T) {
	for _, lost := range []error{
		errors.Join(io.ErrUnexpectedEOF, slab.ErrNotPrimary),
		&protocol.RPCError{Code: protocol.NotPrimaryCode, Message: "NOT_PRIMARY"},
		errors.Join(io.ErrUnexpectedEOF, protocol.ErrRequestTooLarge),
	} {
		steps := &scenario{t, []rpcStep{
			{"a", "epoch_info", head(2, 10)},
			{"a", "epoch_register", lost},
		}}
		c, err := slab.NewMultiClient([]string{"http://a", "http://b"}, steps)
		must(t, err)
		_, err = c.Register(context.Background(), "node")
		if !errors.Is(err, slab.ErrUnknownOutcome) || len(steps.steps) != 0 {
			t.Fatal(err, steps.steps)
		}
		must(t, c.Close())
	}
}

type reboundRoot struct {
	calls int
	other *wire
}

func (r *reboundRoot) RoundTrip(req *http.Request) (*http.Response, error) {
	r.calls++
	if r.calls%2 != 0 {
		defer req.Body.Close()
		return &http.Response{StatusCode: 200, Body: io.NopCloser(strings.NewReader(frame(head(1, 1)))), Request: req}, nil
	}
	return r.other.RoundTrip(req)
}

func TestMultiClientDoesNotChangeReboundEndpoint(t *testing.T) {
	dir := t.TempDir()
	cfg := cluster.Config{ID: "other", Role: "primary", Replication: "async", WAL: filepath.Join(dir, "other.wal"),
		Snapshot: filepath.Join(dir, "other.snap"), Fence: filepath.Join(dir, "other.fence")}
	direct, second := connect(t, cfg)
	ctx := context.Background()
	for _, id := range []string{"a", "b"} {
		_, err := direct.Register(ctx, id)
		must(t, err)
	}
	before, err := direct.Info(ctx)
	must(t, err)
	client, err := slab.NewMultiClient([]string{"http://node.invalid"}, &reboundRoot{other: second})
	must(t, err)
	defer client.Close()
	_, reg := client.Register(ctx, "new")
	_, link := client.Link(ctx, "a", "b")
	_, compact := client.Compact(ctx)
	for _, refused := range []error{reg, link, compact} {
		var rpc *protocol.RPCError
		if !errors.As(refused, &rpc) || rpc.Code != -32001 {
			t.Fatal("expected history mismatch", refused)
		}
	}
	after, err := direct.Info(ctx)
	must(t, err)
	if before != after {
		t.Fatal(before, after)
	}
	if _, err := os.Stat(cfg.Snapshot); !errors.Is(err, os.ErrNotExist) {
		t.Fatal("compacted wrong history", err)
	}
}

func TestMultiClientSurvivesSimultaneousKeepAliveClose(t *testing.T) {
	// Use in-memory net.Pipe connections inside a real *http.Transport so
	// keep-alive pooling runs without binding a loopback port.
	var primaryDials, standbyDials atomic.Int32
	var dropWriteOnSecond atomic.Bool

	servePipe := func(c net.Conn, role string, connNum int32) {
		defer c.Close()
		r := bufio.NewReader(c)
		for reqNum := 0; ; reqNum++ {
			for {
				line, err := r.ReadString('\n')
				if err != nil {
					return
				}
				if strings.TrimSpace(line) == "" {
					break
				}
			}
			var req struct {
				Method string `json:"method"`
			}
			if err := json.NewDecoder(io.LimitReader(r, 512)).Decode(&req); err != nil {
				return
			}
			if role == "primary" && connNum == 1 && reqNum == 1 {
				// Simulate simultaneous server IdleTimeout close on reused keep-alive conn 1.
				return
			}
			if role == "primary" && dropWriteOnSecond.Load() && req.Method == "epoch_register" {
				// Dropping a mutation connection must NEVER replay!
				return
			}
			h := head(2, 10)
			h.Role = role
			if role == "standby" {
				h.LeaderHint = "p"
			}
			body := frame(h)
			_, _ = fmt.Fprintf(c, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n%s", len(body), body)
		}
	}

	tr := &http.Transport{
		IdleConnTimeout: 30 * time.Second,
		DialContext: func(_ context.Context, _, addr string) (net.Conn, error) {
			clientConn, serverConn := net.Pipe()
			if strings.HasPrefix(addr, "primary.invalid") {
				n := primaryDials.Add(1)
				go servePipe(serverConn, "primary", n)
			} else {
				n := standbyDials.Add(1)
				go servePipe(serverConn, "standby", n)
			}
			return clientConn, nil
		},
	}
	defer tr.CloseIdleConnections()

	c, err := slab.NewMultiClient([]string{"http://primary.invalid", "http://standby.invalid"}, tr)
	must(t, err)
	defer c.Close()

	ctx := context.Background()
	info1, err := c.Info(ctx)
	must(t, err)
	if info1.Role != "primary" {
		t.Fatal(info1)
	}
	// 2nd Info hits reused conn 1 simultaneous close -> net/http redials primary (conn 2) cleanly!
	info2, err := c.Info(ctx)
	must(t, err)
	if info2.Role != "primary" || standbyDials.Load() != 0 || primaryDials.Load() != 2 {
		t.Fatalf("expected clean primary redial without standby fallback: info=%+v primaryDials=%d standbyDials=%d",
			info2, primaryDials.Load(), standbyDials.Load())
	}
	// Mutations must remain non-replayable (ErrUnknownOutcome) if dropped mid-request.
	dropWriteOnSecond.Store(true)
	if _, err := c.Register(ctx, "never-replay"); !errors.Is(err, slab.ErrUnknownOutcome) || standbyDials.Load() != 0 {
		t.Fatalf("expected ErrUnknownOutcome without replay, got err=%v standbyDials=%d", err, standbyDials.Load())
	}
}
