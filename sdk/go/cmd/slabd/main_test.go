package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"io"
	"net"
	"net/http"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/itsHabib/causal-slab/sdk/go/cluster"
)

func TestDaemonFlags(t *testing.T) {
	var help bytes.Buffer
	if _, err := parseArgs([]string{"--help"}, &help, nil); !errors.Is(err, flag.ErrHelp) {
		t.Fatalf("help: %v", err)
	}
	for _, flag := range []string{"-listen", "-peers", "-journal", "-wal", "-snapshot", "-sync", "-stdio"} {
		if !strings.Contains(help.String(), flag) {
			t.Fatalf("missing flag %s", flag)
		}
	}
	c, err := parseArgs([]string{
		"--listen", "node:8001", "--peers", "worker:8002,other=https://other:8003", "--journal", "worker.db",
	}, io.Discard, nil)
	if err != nil || c.node.ID != "node:8001" || c.node.Journal != "worker.db" ||
		len(c.clients) != 2 || c.clients["worker:8002"] == nil || c.clients["other"] == nil {
		t.Fatalf("bad config: %+v %v", c, err)
	}
	for _, args := range [][]string{
		{"--wal", "a", "--journal", "b"}, {"--snapshot", "s"}, {"--sync", "later"}, {"--peers", "x:222", "--stdio"},
		{"--interval", "0"}, {"--timeout", "-2s"}, {"--listen", "host"},
		{"--peers", "a=http://one,a=http://two"}, {"--peers", "bad://host"},
		{"--id", "same", "--peers", "same=other:8002"}, {"extra"},
	} {
		if _, err := parseArgs(args, io.Discard, nil); err == nil {
			t.Fatalf("accepted bad flags %q", args)
		}
	}
}

// onePipe accepts exactly one in-memory connection. No test opens a port.
type onePipe struct {
	conn      net.Conn
	used      bool
	closeOnce sync.Once
	closed    chan struct{}
}

func (p *onePipe) Accept() (net.Conn, error) {
	if !p.used {
		p.used = true
		return p.conn, nil
	}
	<-p.closed
	return nil, net.ErrClosed
}

func (p *onePipe) Addr() net.Addr { return p.conn.LocalAddr() }
func (p *onePipe) Close() error {
	p.closeOnce.Do(func() { close(p.closed) })
	return nil
}

func TestDaemonOverPipe(t *testing.T) {
	path := filepath.Join(t.TempDir(), "daemon.db")
	c, err := parseArgs([]string{"--id", "left", "--journal", path}, io.Discard, nil)
	if err != nil {
		t.Fatal(err)
	}
	node, err := cluster.NewNode(c.node)
	if err != nil {
		t.Fatal(err)
	}
	defer node.Close()
	left, right := net.Pipe()
	defer left.Close()
	defer right.Close()
	if err := left.SetDeadline(time.Now().Add(5 * time.Second)); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done := make(chan error, 1)
	go func() { done <- serve(ctx, &onePipe{conn: right, closed: make(chan struct{})}, c, node) }()
	req, err := http.NewRequest("POST", "http://node.invalid/rpc", strings.NewReader(
		`{"jsonrpc":"2.0","method":"observe","id":1,"params":{"id":"state","content":"saved"}}`))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Content-Type", "application/json")
	req.Close = true
	if err := req.Write(left); err != nil {
		t.Fatal(err)
	}
	response, err := http.ReadResponse(bufio.NewReader(left), req)
	if err != nil {
		t.Fatal(err)
	}
	var reply struct {
		Result struct{ Clock cluster.Vector }
	}
	err = json.NewDecoder(response.Body).Decode(&reply)
	response.Body.Close()
	if err != nil || response.StatusCode != 200 || reply.Result.Clock["left"] != 1 {
		t.Fatalf("bad response: %d, %+v, %v", response.StatusCode, reply, err)
	}
	cancel()
	if err := <-done; err != nil {
		t.Fatal(err)
	}
	if err := node.Close(); err != nil {
		t.Fatal(err)
	}
	restart, err := cluster.NewNode(c.node)
	if err != nil {
		t.Fatal(err)
	}
	defer restart.Close()
	if s, err := restart.Snapshot(reply.Result.Clock); err != nil || s.Records["state"].Content != "saved" {
		t.Fatalf("restart lost state: %+v, %v", s, err)
	}
}

// A partitioned peer must not starve an independent peer's first or next poll.
type peerLinks struct {
	healthy *cluster.Node
	blocked chan struct{}
	seen    chan struct{}
	once    sync.Once
}

func (l *peerLinks) RoundTrip(req *http.Request) (*http.Response, error) {
	defer req.Body.Close()
	if req.URL.Host == "offline" {
		l.once.Do(func() { close(l.blocked) })
		<-req.Context().Done()
		return nil, req.Context().Err()
	}
	body, err := io.ReadAll(req.Body)
	if err != nil {
		return nil, err
	}
	raw := l.healthy.HandleRPC(body)
	select {
	case l.seen <- struct{}{}:
	default:
	}
	return &http.Response{
		StatusCode: http.StatusOK, Body: io.NopCloser(bytes.NewReader(raw)), Request: req,
	}, nil
}

func TestIndependentPeerPolling(t *testing.T) {
	peer, err := cluster.NewNode(cluster.Config{ID: "healthy"})
	if err != nil {
		t.Fatal(err)
	}
	defer peer.Close()
	links := &peerLinks{healthy: peer, blocked: make(chan struct{}), seen: make(chan struct{}, 1)}
	cfg, err := parseArgs([]string{
		"--id", "local", "--peers", "offline,healthy", "--interval", "5ms", "--timeout", "10s",
	}, io.Discard, links)
	if err != nil {
		t.Fatal(err)
	}
	node, err := cluster.NewNode(cfg.node)
	if err != nil {
		t.Fatal(err)
	}
	defer node.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	done := make(chan struct{})
	go func() { defer close(done); cfg.maintain(ctx, node) }()
	defer func() { cancel(); <-done }()
	for _, signal := range []chan struct{}{links.blocked, links.seen} {
		select {
		case <-ctx.Done():
			t.Fatal("one peer starved another")
		case <-signal:
		}
	}
	v, err := node.Observe("progress", "second round")
	if err != nil {
		t.Fatal(err)
	}
	for {
		select {
		case <-ctx.Done():
			t.Fatal("periodic gossip did not deliver the later write")
		case <-links.seen:
			if s, err := peer.Snapshot(v); err == nil && s.Records["progress"].Content == "second round" {
				return
			}
		}
	}
}
