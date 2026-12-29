//go:build darwin || linux || dragonfly || freebsd || netbsd || openbsd

package main

import (
	"context"
	"errors"
	"io"
	"net"
	"net/http"
	"path/filepath"
	"testing"
	"time"

	slab "github.com/itsHabib/causal-slab/sdk/go/causalslab"
	"github.com/itsHabib/causal-slab/sdk/go/cluster"
)

// Use real net/http parsing, streaming bodies, pooled connections and the
// daemon handlers. The only substitution is the socket dial and listener.
func TestReplicaHTTPFailover(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	dir := t.TempDir()
	dials := map[string]net.Conn{}
	transport := &http.Transport{MaxConnsPerHost: 1, DialContext: func(_ context.Context, _, dest string) (net.Conn, error) {
		if c := dials[dest]; c != nil {
			return c, nil
		}
		return nil, errors.New("unconfigured host")
	}}
	var servers []*http.Server
	var nodes []*cluster.Node
	done := make(chan error, 2)
	defer func() {
		transport.CloseIdleConnections()
		for _, s := range servers {
			if err := s.Close(); err != nil {
				t.Error(err)
			}
			if err := <-done; !errors.Is(err, http.ErrServerClosed) {
				t.Errorf("HTTP server: %v", err)
			}
		}
		for _, n := range nodes {
			if err := n.Close(); err != nil {
				t.Error(err)
			}
		}
	}()
	paths := []string{"http://a.invalid", "http://b.invalid"}
	for i, id := range []string{"a", "b"} {
		c, err := parseArgs([]string{"--id", id, "--role", []string{"primary", "standby"}[i],
			"--wal", filepath.Join(dir, id+".wal"), "--snapshot", filepath.Join(dir, id+".snap"),
			"--fence", filepath.Join(dir, "term"), "--replicas", paths[1-i],
			"--replication", "sync-standby"}, io.Discard, transport)
		if err != nil {
			t.Fatal(err)
		}
		if err = c.destinations(transport); err != nil {
			t.Fatal(err)
		}
		node, err := cluster.NewNode(c.node)
		if err != nil {
			t.Fatal(err)
		}
		nodes = append(nodes, node)
		server := &http.Server{Handler: node}
		servers = append(servers, server)
		clientEnd, serverEnd := net.Pipe()
		dials[id+".invalid:80"] = clientEnd
		go func() { done <- server.Serve(&onePipe{conn: serverEnd, closed: make(chan struct{})}) }()
	}
	c, err := slab.NewMultiClient(paths, transport)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	direct, err := slab.NewClient(paths[1], transport)
	if err != nil {
		t.Fatal(err)
	}
	defer direct.Close()
	if _, err = c.Register(ctx, "source"); err != nil {
		t.Fatal(err)
	}
	if _, err = c.Register(ctx, "build", "source"); err != nil {
		t.Fatal(err)
	}
	pin, err := c.Observe(ctx, "build")
	if err != nil {
		t.Fatal(err)
	}
	if _, err = c.CommitIfFresh(ctx, pin, "kept"); err != nil {
		t.Fatal(err)
	}
	pin, err = c.Observe(ctx, "build")
	if err != nil {
		t.Fatal(err)
	}
	mirror, err := direct.Observe(ctx, "build")
	if err != nil || mirror.Role != "standby" || mirror.Value != "kept" || mirror.AppliedLSN != pin.AppliedLSN {
		t.Fatal(mirror, err)
	}
	_, err = direct.CommitIfFresh(ctx, mirror, "bad")
	var refusal *slab.NotPrimaryError
	if !errors.As(err, &refusal) || refusal.LeaderHint != "a" {
		t.Fatal("missing redirect", err)
	}
	if _, err = c.Promote(ctx, 2); err == nil {
		t.Fatal("redirectable promotion")
	}
	promoted, err := direct.Promote(ctx, 2)
	if err != nil || promoted.LeaderTerm != 2 {
		t.Fatal(promoted, err)
	}
	if _, err = direct.SyncReplicas(ctx); err != nil {
		t.Fatal(err)
	}
	if _, err = c.CommitIfFresh(ctx, pin, "old"); !errors.Is(err, slab.ErrStale) {
		t.Fatal(err)
	}
	after, err := c.Observe(ctx, "build")
	if err != nil || after.Value != "kept" || after.LeaderTerm != 2 || after.AppliedLSN <= pin.AppliedLSN {
		t.Fatal(after, err)
	}
	if _, err = c.Invalidate(ctx, "source"); err != nil {
		t.Fatal(err)
	}
	after, err = c.Observe(ctx, "build")
	if err != nil || after.Fresh || after.Value != "" {
		t.Fatal(after, err)
	}
}

func TestReplicaFlags(t *testing.T) {
	for _, args := range [][]string{
		{"--role", "standby"}, {"--replica-in", "3:4"},
		{"--id", "n", "--role", "primary", "--peers", "other:8080"},
		{"--replica-timeout", "0s"},
	} {
		if _, err := parseArgs(args, io.Discard, nil); err == nil {
			t.Fatal(args)
		}
	}
	for _, bad := range []string{"pipe:1:2", "pipe:3:3", "pipe:x:y", "http://user@host", "http://host/rpc", "unix:relative", "file:///tmp"} {
		c := config{replicas: bad}
		if err := c.destinations(nil); err == nil {
			t.Fatal(bad)
		}
	}
	c, err := parseArgs([]string{"--listen", "unix:/slab.sock", "--id", "a", "--replicas", "unix:///peer.sock", "--role", "primary"}, io.Discard, nil)
	if err != nil || c.destinations(nil) != nil {
		t.Fatal(err)
	}
}
