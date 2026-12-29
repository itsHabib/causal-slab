//go:build darwin || linux || dragonfly || freebsd || netbsd || openbsd

package cluster

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"testing"
)

func replicaConfig(dir, id, role string) Config {
	return Config{ID: id, Role: role, Replication: "async", Fence: filepath.Join(dir, "group.fence"),
		WAL: filepath.Join(dir, id+".wal"), Snapshot: filepath.Join(dir, id+".snap")}
}

func frontier(t *testing.T, n *Node) EpochInfo {
	t.Helper()
	got, err := n.dispatch("epoch_info", nil)
	if err != nil {
		t.Fatal(err)
	}
	return got.(EpochInfo)
}

func transfer(t *testing.T, from, to *Node) FrameBatch {
	t.Helper()
	b, err := from.ReplicateFrom(frontier(t, to).AppliedLSN)
	if err != nil {
		t.Fatal(err)
	}
	p, err := to.Exchange(context.Background(), b)
	if err != nil || p.AppliedLSN != b.Through || p.ID != to.id {
		t.Fatal(p, err)
	}
	return b
}

func assertMirror(t *testing.T, from, to *Node) {
	t.Helper()
	a, b := frontier(t, from), frontier(t, to)
	if a.Role != "primary" || b.Role != "standby" || a.InstanceID == b.InstanceID || a.HistoryID == "" ||
		a.HistoryID != b.HistoryID || a.LeaderTerm != b.LeaderTerm || a.AppliedLSN != b.AppliedLSN ||
		a.BootGen != b.BootGen || a.ServerInstanceEpoch != b.ServerInstanceEpoch || b.LeaderHint != from.id {
		t.Fatalf("different frontiers: %+v %+v", a, b)
	}
	x, _ := json.Marshal(&from.epochs.graph)
	y, _ := json.Marshal(&to.epochs.graph)
	if !bytes.Equal(x, y) || !bytes.Equal(from.stateJSON, to.stateJSON) || !reflect.DeepEqual(from.state, to.state) {
		t.Fatal("graph or fact bytes differ")
	}
}

func expectRedirect(t *testing.T, err error, leader string) {
	t.Helper()
	var rpc *RPCError
	if !errors.As(err, &rpc) || rpc.Code != NotPrimaryCode || rpc.Message != "NOT_PRIMARY" || rpc.LeaderHint != leader {
		t.Fatalf("wanted NOT_PRIMARY for %s, got %v", leader, err)
	}
}

func TestReplicaCheckpointPlusExactSuffix(t *testing.T) {
	dir := t.TempDir()
	a, b := replicaConfig(dir, "one", "primary"), replicaConfig(dir, "two", "standby")
	leader, follower := epochNode(t, a), epochNode(t, b)
	if f := frontier(t, follower); f.AppliedLSN != 0 || f.BootGen != 0 || f.LeaderTerm != 0 {
		t.Fatal(f)
	}
	diamond(t, leader)
	transfer(t, leader, follower)
	if _, err := leader.Observe("source", "version"); err != nil {
		t.Fatal(err)
	}
	if _, err := leader.RuleOut("fix", "bad", "counterexample"); err != nil {
		t.Fatal(err)
	}
	if _, err := leader.dispatch("epoch_compact", nil); err != nil {
		t.Fatal(err)
	}
	pin := mustRead(t, leader, "test")
	mustWrite(t, leader, change{kind: commit, id: "test", value: "ready ✓"}, &pin)
	mustWrite(t, leader, change{kind: register, id: "post", parents: []string{"test"}}, nil)
	if _, err := follower.Promote(2); !errors.Is(err, ErrBehind) {
		t.Fatalf("lagging promotion: %v", err)
	}
	batch, err := leader.ReplicateFrom(frontier(t, follower).AppliedLSN)
	if err != nil || len(batch.Frames) == 0 || !bytes.Equal(batch.Snapshot, readBytes(t, a.Snapshot)) {
		t.Fatal("missing snapshot or suffix", err)
	}
	for _, corrupt := range []func(*FrameBatch){
		func(b *FrameBatch) { b.Snapshot = bytes.Clone(b.Snapshot); b.Snapshot[len(b.Snapshot)-1] ^= 1 },
		func(b *FrameBatch) { b.Frames = b.Frames[:len(b.Frames)-1] },
		func(b *FrameBatch) { b.Frames = append(bytes.Clone(b.Frames), 1) },
		func(b *FrameBatch) { b.Frames = bytes.Clone(b.Frames); b.Frames[frameSize] ^= 1 },
		func(b *FrameBatch) { b.After++ }, func(b *FrameBatch) { b.Through++ },
		func(b *FrameBatch) { b.HistoryID = "other" }, func(b *FrameBatch) { b.InstanceID = "stale" },
	} {
		bad := batch
		corrupt(&bad)
		disk := readBytes(t, b.WAL)
		if _, err := follower.Exchange(context.Background(), bad); err == nil || !bytes.Equal(readBytes(t, b.WAL), disk) ||
			frontier(t, follower).AppliedLSN != batch.After {
			t.Fatal("published an invalid chunk", err)
		}
	}
	transfer(t, leader, follower)
	assertMirror(t, leader, follower)
	if !bytes.Equal(readBytes(t, a.Snapshot), readBytes(t, b.Snapshot)) || !bytes.HasSuffix(readBytes(t, b.WAL), batch.Frames) {
		t.Fatal("standby did not retain checkpoint and raw frames")
	}
	closeEpochNode(t, follower)
	follower = epochNode(t, b)
	assertMirror(t, leader, follower)
	if _, err := leader.Observe("source", "new input"); err != nil {
		t.Fatal(err)
	}
	transfer(t, leader, follower)
	assertMirror(t, leader, follower)
	if got := mustRead(t, follower, "test"); got.Fresh || got.Role != "standby" || got.AppliedLSN != frontier(t, leader).AppliedLSN {
		t.Fatal(got)
	}
}

func TestReplicaOnlyCompleteBarriers(t *testing.T) {
	dir := t.TempDir()
	a := epochNode(t, replicaConfig(dir, "a", "primary"))
	b := epochNode(t, replicaConfig(dir, "b", "standby"))
	transfer(t, a, b)
	start := frontier(t, b).AppliedLSN
	group := []*epochWrite{{op: change{kind: register, id: "x"}}, {op: change{kind: register, id: "y", parents: []string{"x"}}}}
	a.epochs.execute(group)
	if _, err := a.ReplicateFrom(start + 1); !errors.Is(err, errWAL) {
		t.Fatal("accepted intra-group cursor", err)
	}
	packet, err := a.ReplicateFrom(start)
	if err != nil {
		t.Fatal(err)
	}
	// The second operation is CRC-valid but invalid semantically.
	w := a.epochs.wal
	bad := w.frame(nil, start+1, register, group[0].op.encode())
	bad = w.frame(bad, start+2, link, change{id: "x", value: "missing"}.encode())
	bad = w.frame(bad, start+2, barrier, []byte{2})
	for _, data := range [][]byte{bad, packet.Frames[:len(packet.Frames)-frameSize-1], packet.Frames[:frameSize+1]} {
		chunk := packet
		chunk.Frames = data
		if _, err := b.Exchange(context.Background(), chunk); err == nil || frontier(t, b).Nodes != 0 {
			t.Fatal("partial batch survived")
		}
	}
	transfer(t, a, b)
	assertMirror(t, a, b)
	if _, err := b.Exchange(context.Background(), packet); err == nil {
		t.Fatal("duplicated packet accepted")
	}
}

func TestReplicaReadOnlyAndPromotion(t *testing.T) {
	dir := t.TempDir()
	ac, bc := replicaConfig(dir, "a", "primary"), replicaConfig(dir, "b", "standby")
	a, b := epochNode(t, ac), epochNode(t, bc)
	diamond(t, a)
	if _, err := a.Observe("source", "first"); err != nil {
		t.Fatal(err)
	}
	packet := transfer(t, a, b)
	before := frontier(t, b)
	old := mustRead(t, a, "test")
	for method, params := range map[string]string{
		"epoch_register": `{"id":"test"}`, "epoch_link": `{"id":"test","parent":"right"}`,
		"epoch_commit":     `{"observation":{"id":"test"},"value":"bad"}`,
		"epoch_invalidate": `{"observation":{"id":"test"}}`, "epoch_compact": "{}",
		"observe": `{"id":"source","content":"first"}`, "rule_out": "{}", "gossip": "{}",
		"route": "{}", "worker_down": "{}", "worker_up": "{}", "complete": "{}", "epoch_sync": "{}",
	} {
		_, err := b.dispatch(method, json.RawMessage(params))
		expectRedirect(t, err, "a")
	}
	if _, err := b.Promote(4); !errors.Is(err, ErrBehind) {
		t.Fatal(err)
	}
	info, err := b.Promote(2)
	if err != nil || info.LeaderTerm != 2 || info.AppliedLSN != before.AppliedLSN+1 ||
		info.BootGen != before.BootGen+1 || info.InstanceID == before.InstanceID || info.Role != "primary" {
		t.Fatal(info, err)
	}
	if _, err = b.Promote(2); !errors.Is(err, ErrBehind) {
		t.Fatal("duplicate promotion", err)
	}
	// The old leader is still alive. Even a *fresh* local observation and
	// no-op facts on that endpoint must fail before going to disk.
	beforeDisk := readBytes(t, ac.WAL)
	_, err = a.epochs.write(change{kind: commit, id: "test", value: "bad"}, &old, nil)
	expectRedirect(t, err, "b")
	_, err = a.Observe("source", "first")
	expectRedirect(t, err, "b")
	_, err = a.ReplicateFrom(0)
	expectRedirect(t, err, "b")
	_, err = b.Exchange(context.Background(), packet)
	expectRedirect(t, err, "b")
	if !bytes.Equal(beforeDisk, readBytes(t, ac.WAL)) {
		t.Fatal("zombie wrote bytes")
	}
	fresh := mustRead(t, b, "test")
	wrongTerm := fresh
	wrongTerm.LeaderTerm--
	for _, pin := range []Observation{old, wrongTerm} {
		if _, err = b.epochs.write(change{kind: commit, id: "test", value: "bad"}, &pin, nil); !errors.Is(err, errStale) {
			t.Fatal(err)
		}
	}
	r := mustWrite(t, b, change{kind: commit, id: "test", value: "good"}, &fresh)
	if r.LeaderTerm != 2 || r.AppliedLSN != info.AppliedLSN+1 || r.HistoryID != info.HistoryID {
		t.Fatal(r)
	}
	closeEpochNode(t, a)
	a = epochNode(t, ac)
	_, err = a.epochs.write(change{kind: register, id: "bad"}, nil, nil)
	expectRedirect(t, err, "b")
	transfer(t, b, a)
	assertMirror(t, b, a)
	closeEpochNode(t, b)
	bc.Role = "primary"
	b = epochNode(t, bc)
	after := frontier(t, b)
	if after.LeaderTerm != 2 || after.BootGen != info.BootGen+1 || mustRead(t, b, "test").Value != "good" {
		t.Fatal(after)
	}
}

// relay can interrupt a replica request before or after the durable apply.
type replicaRelay struct {
	target          *Node
	drop, loseReply bool
}

func (link *replicaRelay) Exchange(ctx context.Context, b FrameBatch) (ReplicaProgress, error) {
	if link.drop || link.target == nil {
		return ReplicaProgress{}, io.ErrClosedPipe
	}
	progress, err := link.target.Exchange(ctx, b)
	if link.loseReply && !b.Probe && err == nil {
		return ReplicaProgress{}, io.ErrUnexpectedEOF
	}
	return progress, err
}

func TestReplicaLostAckAndRestart(t *testing.T) {
	dir := t.TempDir()
	link := new(replicaRelay)
	cfg := replicaConfig(dir, "a", "primary")
	cfg.Replication, cfg.Replicas = "sync-standby", []FrameTransport{link}
	a := epochNode(t, cfg)
	b := epochNode(t, replicaConfig(dir, "b", "standby"))
	link.target = b
	mustWrite(t, a, change{kind: register, id: "first"}, nil)
	assertMirror(t, a, b)
	link.loseReply = true
	pin := mustRead(t, a, "first")
	_, err := a.epochs.write(change{kind: commit, id: "first", value: "uncertain"}, &pin, nil)
	var rpc *RPCError
	if !errors.As(err, &rpc) || rpc.Code != StorageCode {
		t.Fatalf("ambiguous outcome: %v", err)
	}
	if _, err = a.epochs.observe([]string{"first"}); err != errPending {
		t.Fatal("uncertain value published", err)
	}
	if got := mustRead(t, b, "first"); got.Value != "uncertain" || got.Commits != 1 {
		t.Fatal(got)
	}
	closeEpochNode(t, a)
	link.loseReply = false
	a = epochNode(t, cfg)
	if _, err = a.epochs.write(change{kind: register, id: "first"}, nil, nil); err != errPending {
		t.Fatal("acknowledged before recovery sync", err)
	}
	if _, err = a.SyncReplicas(); err != nil {
		t.Fatal(err)
	}
	assertMirror(t, a, b)
	if got := mustRead(t, a, "first"); got.Commits != 1 || got.Value != "uncertain" {
		t.Fatal(got)
	}
	link.drop = true
	if _, err = a.Observe("source", "new"); !errors.As(err, &rpc) || rpc.Code != StorageCode {
		t.Fatal(err)
	}
	if _, err = a.Snapshot(nil); err != errPending {
		t.Fatal("served an unconfirmed legacy state", err)
	}
	link.drop = false
	if _, err = a.SyncReplicas(); err != nil {
		t.Fatal(err)
	}
	assertMirror(t, a, b)
}

func TestReplicaRebaseDivergentTail(t *testing.T) {
	dir := t.TempDir()
	ab, ba := new(replicaRelay), new(replicaRelay)
	ac, bc := replicaConfig(dir, "a", "primary"), replicaConfig(dir, "b", "standby")
	ac.Replication, ac.Replicas = "sync-standby", []FrameTransport{ab}
	bc.Replication, bc.Replicas = "async", []FrameTransport{ba}
	a, b := epochNode(t, ac), epochNode(t, bc)
	ab.target, ba.target = b, a
	mustWrite(t, a, change{kind: register, id: "acknowledged"}, nil)
	ab.drop = true
	if _, err := a.epochs.write(change{kind: register, id: "uncertain"}, nil, nil); err == nil {
		t.Fatal("missing replica ack")
	}
	info, err := b.Promote(2)
	if err != nil || info.AppliedLSN != a.epochs.graph.sequence() {
		t.Fatal("wanted divergent logs at equal LSN", info, err)
	}
	// A caller using the public LSN-only cursor cannot prove a matching
	// history at this offset. No empty or incremental delta may succeed.
	empty, err := b.ReplicateFrom(info.AppliedLSN)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := a.Exchange(context.Background(), empty); !errors.Is(err, errWAL) {
		t.Fatal("accepted the old term as the new prefix", err)
	}
	mustWrite(t, b, change{kind: register, id: "new", parents: []string{"acknowledged"}}, nil)
	delta, err := b.ReplicateFrom(info.AppliedLSN)
	if err != nil || len(delta.Frames) == 0 {
		t.Fatal("missing suffix", err)
	}
	if _, err := a.Exchange(context.Background(), delta); !errors.Is(err, errWAL) {
		t.Fatal("spliced logs from different terms", err)
	}
	if _, err = b.SyncReplicas(); err != nil {
		t.Fatal(err)
	}
	assertMirror(t, b, a)
	if _, err = a.epochs.observe([]string{"uncertain"}); err == nil {
		t.Fatal("unconfirmed suffix resurrected")
	}
	if got := mustRead(t, a, "new"); got.Inputs["acknowledged"] != 1 {
		t.Fatal(got)
	}
}

func TestReplicaQuorumRequiresDistinctDurableCopies(t *testing.T) {
	dir := t.TempDir()
	left, right := new(replicaRelay), new(replicaRelay)
	cfg := replicaConfig(dir, "a", "primary")
	cfg.Replication, cfg.Replicas = "quorum", []FrameTransport{left, right}
	a := epochNode(t, cfg)
	b, c := epochNode(t, replicaConfig(dir, "b", "standby")), epochNode(t, replicaConfig(dir, "c", "standby"))
	left.target, right.target = b, c
	mustWrite(t, a, change{kind: register, id: "both"}, nil)
	right.drop = true
	mustWrite(t, a, change{kind: register, id: "majority"}, nil)
	assertMirror(t, a, b)
	if _, err := c.Promote(2); !errors.Is(err, ErrBehind) {
		t.Fatal("promoted a lagging voter", err)
	}
	left.drop = true
	if _, err := a.epochs.write(change{kind: register, id: "local"}, nil, nil); err == nil {
		t.Fatal("acknowledged local-only write")
	}
	left.drop = false
	if _, err := a.SyncReplicas(); err == nil {
		t.Fatal("full sync falsely reported")
	}
	assertMirror(t, a, b) // regaining the majority did clear the pending group
	right.drop = false
	if _, err := a.SyncReplicas(); err != nil {
		t.Fatal(err)
	}
	assertMirror(t, a, c)

	other := t.TempDir()
	dcfg := replicaConfig(other, "x", "primary")
	dup := new(replicaRelay)
	dcfg.Replication, dcfg.Replicas = "sync-standby", []FrameTransport{dup, dup}
	d := epochNode(t, dcfg)
	dup.target = epochNode(t, replicaConfig(other, "y", "standby"))
	if _, err := d.epochs.write(change{kind: register, id: "dup"}, nil, nil); err == nil {
		t.Fatal("counted one member twice")
	}
}

func TestReplicaConcurrentPromotions(t *testing.T) {
	dir := t.TempDir()
	a := epochNode(t, replicaConfig(dir, "a", "primary"))
	candidates := []*Node{epochNode(t, replicaConfig(dir, "b", "standby")), epochNode(t, replicaConfig(dir, "c", "standby"))}
	for _, n := range candidates {
		transfer(t, a, n)
	}
	start := make(chan struct{})
	var wg sync.WaitGroup
	for _, n := range candidates {
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			if _, err := n.Promote(2); err != nil && !errors.Is(err, ErrBehind) {
				t.Error(err)
			}
		}()
	}
	close(start)
	wg.Wait()
	winners := 0
	for _, n := range append(candidates, a) {
		info := frontier(t, n)
		_, err := n.epochs.write(change{kind: register, id: "one"}, nil, nil)
		if info.Role == "primary" {
			winners++
			if err != nil || info.LeaderTerm != 2 {
				t.Fatal(info, err)
			}
		} else {
			expectRedirect(t, err, info.LeaderHint)
		}
	}
	if winners != 1 {
		t.Fatalf("%d primaries", winners)
	}
}

func TestReplicaInterruptedPromotionAndDamagedFence(t *testing.T) {
	dir := t.TempDir()
	a := epochNode(t, replicaConfig(dir, "a", "primary"))
	cfg := replicaConfig(dir, "b", "standby")
	b := epochNode(t, cfg)
	transfer(t, a, b)
	// Die after reserving the new term and before its local WAL barrier.
	r := b.epochs.repl
	if err := r.locked(false, func(f fenceRecord) error {
		f.Leader, f.Term, f.LSN = "b", f.Term+1, f.LSN+1
		return r.save(f)
	}); err != nil {
		t.Fatal(err)
	}
	closeEpochNode(t, b)
	_, err := a.epochs.write(change{kind: register, id: "no"}, nil, nil)
	expectRedirect(t, err, "b")
	cfg.Role = "primary"
	b = epochNode(t, cfg)
	if got := frontier(t, b); got.LeaderTerm != 2 || got.AppliedLSN != 2 || got.BootGen != 2 {
		t.Fatal(got)
	}
	buf := bytes.NewReader(readBytes(t, cfg.WAL))
	for _, kind := range []byte{replicaSegment, termPromote, barrier, termPromote, barrier} {
		f, err := readFrame(buf, maxRPCBytes)
		if err != nil || f.kind != kind {
			t.Fatal(f, err)
		}
	}
	if buf.Len() != 0 {
		t.Fatal("extra transitions")
	}
	raw := readBytes(t, cfg.Fence)
	raw[len(raw)-1] ^= 1
	storeBytes(t, cfg.Fence, raw)
	if _, err = b.epochs.write(change{kind: register, id: "no"}, nil, nil); !errors.Is(err, errFence) {
		t.Fatal(err)
	}
	if err = os.Remove(cfg.Fence); err != nil {
		t.Fatal(err)
	}
	if _, err = b.epochs.write(change{kind: register, id: "no"}, nil, nil); err == nil {
		t.Fatal("missing witness")
	}
	closeEpochNode(t, b)
	mustRejectOpen(t, cfg)
	cfg.Role, cfg.Replication, cfg.Fence = "", "", ""
	mustRejectOpen(t, cfg) // stripping --role must not remove fencing
}

func TestReplicaCheckpointInstallRecovery(t *testing.T) {
	dir := t.TempDir()
	a := epochNode(t, replicaConfig(dir, "a", "primary"))
	cfg := replicaConfig(dir, "b", "standby")
	b := epochNode(t, cfg)
	diamond(t, a)
	transfer(t, a, b)
	w := b.epochs.wal
	if err := w.compact(&b.epochs.graph); err != nil {
		t.Fatal(err)
	}
	closeEpochNode(t, b)
	pin := mustRead(t, a, "test")
	mustWrite(t, a, change{kind: commit, id: "test", value: "higher"}, &pin)
	if _, err := a.dispatch("epoch_compact", nil); err != nil {
		t.Fatal(err)
	}
	batch, err := a.ReplicateFrom(0)
	if err != nil {
		t.Fatal(err)
	}
	// New self-contained segment, old external snapshot.
	header := w.frame(nil, batch.Through, installSegment, []byte(w.identity))
	data := append(header, batch.Snapshot...)
	storeBytes(t, cfg.WAL, data[:len(data)-1])
	mustRejectOpen(t, cfg)
	storeBytes(t, cfg.WAL, data)
	b = epochNode(t, cfg)
	assertMirror(t, a, b)
	closeEpochNode(t, b)
	assertMirror(t, a, epochNode(t, cfg))
}

func TestReplicaRecoveryWithNewerSnapshotThanSegment(t *testing.T) {
	dir := t.TempDir()
	cfg := replicaConfig(dir, "a", "primary")
	a := epochNode(t, cfg)
	b := epochNode(t, replicaConfig(dir, "b", "standby"))
	mustWrite(t, a, change{kind: register, id: "x"}, nil)
	if _, err := a.dispatch("epoch_compact", nil); err != nil {
		t.Fatal(err)
	}
	mustWrite(t, a, change{kind: register, id: "y"}, nil)
	// Power loss after installing a second checkpoint but before replacing
	// the old segment. Recovery must stream after the *newer* checkpoint.
	old := readBytes(t, cfg.WAL)
	if _, err := a.dispatch("epoch_compact", nil); err != nil {
		t.Fatal(err)
	}
	closeEpochNode(t, a)
	storeBytes(t, cfg.WAL, old)
	a = epochNode(t, cfg)
	batch := transfer(t, a, b)
	if len(batch.Snapshot) == 0 || len(batch.Frames) == 0 {
		t.Fatal("expected checkpoint and boot suffix")
	}
	assertMirror(t, a, b)
}

func TestReplicaSameClockDifferentFactsAfterTwoPromotions(t *testing.T) {
	dir := t.TempDir()
	ab, ac, ba := new(replicaRelay), new(replicaRelay), new(replicaRelay)
	cfg := replicaConfig(dir, "a", "primary")
	cfg.Replication, cfg.Replicas = "sync-standby", []FrameTransport{ab, ac}
	a := epochNode(t, cfg)
	bc := replicaConfig(dir, "b", "standby")
	bc.Replicas = []FrameTransport{ba}
	b := epochNode(t, bc)
	cc := replicaConfig(dir, "c", "standby")
	c := epochNode(t, cc)
	ab.target, ac.target, ba.target = b, c, a
	if _, err := a.SyncReplicas(); err != nil {
		t.Fatal(err)
	}
	ab.drop = true
	if _, err := a.Observe("input", "unconfirmed"); err == nil {
		t.Fatal("wrongly confirmed a partial transfer")
	}
	if _, err := b.Promote(2); err != nil {
		t.Fatal(err)
	}
	if _, err := b.SyncReplicas(); err != nil {
		t.Fatal(err)
	}
	if _, err := a.Promote(3); err != nil {
		t.Fatal(err)
	}
	ab.drop = false
	// A reuses revision 1. C's cached input is from its earlier term.
	if _, err := a.Observe("input", "confirmed"); err != nil {
		t.Fatal(err)
	}
	assertMirror(t, a, c)
	if _, err := c.Promote(4); err != nil {
		t.Fatal(err)
	}
	if _, err := c.Observe("second", "another value"); err != nil {
		t.Fatal(err)
	}
	closeEpochNode(t, c)
	cc.Role = "primary"
	c = epochNode(t, cc)
	got, err := c.Snapshot(nil)
	if err != nil || got.Records["input"].Content != "confirmed" {
		t.Fatal(got, err)
	}
}

func TestReplicaStreamChunksEndAtGroupBarriers(t *testing.T) {
	dir := t.TempDir()
	a := epochNode(t, replicaConfig(dir, "a", "primary"))
	bcfg := replicaConfig(dir, "b", "standby")
	b := epochNode(t, bcfg)
	mustWrite(t, a, change{kind: register, id: "value"}, nil)
	if _, err := a.dispatch("epoch_compact", nil); err != nil {
		t.Fatal(err)
	}

	// More than one wire chunk. Each actual write group contains 64
	// changes so a transport slicing at a byte limit would tear a group.
	const groups = maxRPCBytes/(maxGroup*maxValue) + 2
	for i := 0; i < groups; i++ {
		requests := make([]*epochWrite, maxGroup)
		value := strings.Repeat(string(rune('a'+i%26)), maxValue)
		for j := range requests {
			requests[j] = &epochWrite{op: change{kind: commit, id: "value", value: value}}
		}
		a.epochs.execute(requests)
		for _, r := range requests {
			if r.err != nil {
				t.Fatal(r.err)
			}
		}
	}
	first := transfer(t, a, b)
	if len(first.Frames) > maxRPCBytes || len(first.Snapshot) == 0 ||
		first.Through >= frontier(t, a).AppliedLSN || (first.Through-2)%maxGroup != 0 {
		t.Fatalf("invalid first cut at %d in %d bytes", first.Through, len(first.Frames))
	}
	if _, err := b.Promote(2); !errors.Is(err, ErrBehind) {
		t.Fatal("partial catch-up eligible", err)
	}
	closeEpochNode(t, b)
	b = epochNode(t, bcfg)
	second := transfer(t, a, b)
	if second.After != first.Through || len(second.Snapshot) != 0 || len(second.Frames) == 0 {
		t.Fatal("did not resume at barrier")
	}
	assertMirror(t, a, b)
	if got := mustRead(t, b, "value"); got.Commits != groups*maxGroup {
		t.Fatal(got.Commits)
	}
}
