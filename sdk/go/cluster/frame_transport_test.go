//go:build darwin || linux || dragonfly || freebsd || netbsd || openbsd

package cluster

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"
)

func TestReplicaPacketFraming(t *testing.T) {
	original := FrameBatch{Leader: "a", LeaderTerm: 7, After: 3, Through: 4, Snapshot: []byte("checkpoint"), Frames: []byte("wal")}
	reader, err := frameReader(original)
	if err != nil {
		t.Fatal(err)
	}
	raw, err := io.ReadAll(reader)
	if err != nil {
		t.Fatal(err)
	}
	for cut := 1; cut < len(raw); cut++ {
		if _, err = readBatch(bytes.NewReader(raw[:cut])); !errors.Is(err, io.ErrUnexpectedEOF) {
			t.Fatalf("cut %d: %v", cut, err)
		}
	}
	got, err := readBatch(bytes.NewReader(raw))
	if err != nil || got.Leader != original.Leader || got.LeaderTerm != 7 || !bytes.Equal(got.Snapshot, original.Snapshot) ||
		!bytes.Equal(got.Frames, original.Frames) {
		t.Fatal(got, err)
	}
	for _, invalid := range []frameHeader{{SnapshotBytes: maxSnapshot + frameSize + 1}, {WALBytes: maxRPCBytes + 1},
		{SnapshotBytes: -1}, {FrameBatch: FrameBatch{Probe: true}, WALBytes: 1}} {
		b, err := envelope(invalid)
		if err != nil {
			t.Fatal(err)
		}
		if _, err = readBatch(bytes.NewReader(b)); err == nil {
			t.Fatal(invalid)
		}
	}
}

func TestReplicaTransportCancellation(t *testing.T) {
	a, b := net.Pipe()
	defer a.Close()
	defer b.Close()
	transport := NewPipeTransport(a, a)
	ctx, cancel := context.WithTimeout(context.Background(), 25*time.Millisecond)
	defer cancel()
	if _, err := transport.Exchange(ctx, FrameBatch{Probe: true}); err == nil || ctx.Err() == nil {
		t.Fatal(err)
	}
	if _, err := transport.Exchange(context.Background(), FrameBatch{Probe: true}); err != io.ErrClosedPipe {
		t.Fatal("reused uncertain stream", err)
	}
}

func TestReplicaLegacyReadPositionsAndHTTPBounds(t *testing.T) {
	dir := t.TempDir()
	a := epochNode(t, replicaConfig(dir, "a", "primary"))
	b := epochNode(t, replicaConfig(dir, "b", "standby"))
	checkRead := func(method string, lsn uint64) {
		request := []byte(`{"id":1,"jsonrpc":"2.0","method":"` + method + `"}`)
		var response struct{ Result map[string]any }
		if err := json.Unmarshal(b.HandleRPC(request), &response); err != nil {
			t.Fatal(err)
		}
		got := response.Result
		if got["applied_lsn"] != float64(lsn) || got["role"] != "standby" || got["history_id"] != a.epochs.repl.history {
			t.Fatalf("%s: %+v", method, got)
		}
		if method == "state" && got["ready"] != false {
			t.Fatal("advertised standby as eligible")
		}
	}
	for _, method := range []string{"epoch_info", "clock", "state"} {
		checkRead(method, 0)
	}
	if _, err := a.Observe("input", "value"); err != nil {
		t.Fatal(err)
	}
	chunk, err := a.ReplicateFrom(0)
	if err != nil {
		t.Fatal(err)
	}
	reader, err := frameReader(chunk)
	if err != nil {
		t.Fatal(err)
	}
	body, err := io.ReadAll(reader)
	if err != nil {
		t.Fatal(err)
	}
	for _, bad := range []string{"extra", "short", "origin", "method", "content-type"} {
		raw := body
		if bad == "extra" {
			raw = append(bytes.Clone(body), 1)
		}
		if bad == "short" {
			raw = body[:len(body)-1]
		}
		req := httptest.NewRequest("POST", "http://b.invalid/replicate", bytes.NewReader(raw))
		req.Header.Set("Content-Type", "application/octet-stream")
		switch bad {
		case "origin":
			req.Header.Set("Origin", "https://unrelated.invalid")
		case "content-type":
			req.Header.Set("Content-Type", "application/json")
		case "method":
			req.Method = http.MethodGet
		}
		rec := httptest.NewRecorder()
		b.ServeHTTP(rec, req)
		if rec.Code < 400 || frontier(t, b).AppliedLSN != 0 {
			t.Fatal(bad, rec.Code)
		}
	}
	transfer(t, a, b)
	for _, method := range []string{"epoch_info", "clock", "state"} {
		checkRead(method, chunk.Through)
	}
}

type delayedReply struct {
	target  *Node
	durable chan struct{}
	release chan struct{}
}

func (l *delayedReply) Exchange(ctx context.Context, b FrameBatch) (ReplicaProgress, error) {
	ack, err := l.target.Exchange(ctx, b)
	if !b.Probe && err == nil {
		close(l.durable)
		select {
		case <-l.release:
		case <-ctx.Done():
			return ReplicaProgress{}, ctx.Err()
		}
	}
	return ack, err
}

func TestReplicaPromotionBetweenApplyAndAck(t *testing.T) {
	dir := t.TempDir()
	link := &delayedReply{durable: make(chan struct{}), release: make(chan struct{})}
	cfg := replicaConfig(dir, "a", "primary")
	cfg.Replication, cfg.Replicas = "sync-standby", []FrameTransport{link}
	a := epochNode(t, cfg)
	b := epochNode(t, replicaConfig(dir, "b", "standby"))
	link.target = b
	done := make(chan error, 1)
	go func() {
		_, err := a.epochs.write(change{kind: register, id: "inflight"}, nil, nil)
		done <- err
	}()
	select {
	case <-link.durable:
	case err := <-done:
		t.Fatal("did not wait for the receiver", err)
	case <-time.After(5 * time.Second):
		t.Fatal("missing replica response")
	}
	_, err := b.Promote(2)
	close(link.release)
	if err != nil {
		t.Fatal(err)
	}
	var rpc *RPCError
	if err = <-done; !errors.As(err, &rpc) || rpc.Code != StorageCode {
		t.Fatalf("late acknowledgement: %v", err)
	}
	if got := mustRead(t, b, "inflight"); got.CausalEpoch != 1 || got.LeaderTerm != 2 {
		t.Fatal(got)
	}
	_, err = a.epochs.write(change{kind: register, id: "next"}, nil, nil)
	expectRedirect(t, err, "b")
}

func TestReplicaRepliesBoundToIncarnation(t *testing.T) {
	var stream bytes.Buffer
	for _, reply := range []frameReply{
		{ForInstance: "dead", ReplicaProgress: ReplicaProgress{ID: "b", LeaderTerm: 1, AppliedLSN: 900}},
		{ForInstance: "dead", Error: &RPCError{Code: NotPrimaryCode, Message: "NOT_PRIMARY", LeaderHint: "b"}},
		{ForInstance: "live", ReplicaProgress: ReplicaProgress{ID: "b", LeaderTerm: 2, AppliedLSN: 7}},
	} {
		raw, err := envelope(reply)
		if err != nil {
			t.Fatal(err)
		}
		stream.Write(raw)
	}
	p, err := readReply(&stream, "live")
	if err != nil || p.AppliedLSN != 7 || p.LeaderTerm != 2 || stream.Len() != 0 {
		t.Fatal(p, err)
	}
}
