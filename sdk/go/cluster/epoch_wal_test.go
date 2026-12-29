//go:build darwin || linux || dragonfly || freebsd || netbsd || openbsd

package cluster

import (
	"bytes"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"sync"
	"testing"
	"time"
)

func walConfig(t *testing.T) Config {
	dir := t.TempDir()
	return Config{ID: "durable", WAL: filepath.Join(dir, "test.wal"), Snapshot: filepath.Join(dir, "test.snap")}
}

func readBytes(t *testing.T, path string) []byte {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return data
}

func storeBytes(t *testing.T, path string, data []byte) {
	t.Helper()
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
}

func closeEpochNode(t *testing.T, n *Node) {
	t.Helper()
	if err := n.Close(); err != nil {
		t.Fatal(err)
	}
}

func mustRejectOpen(t *testing.T, c Config) {
	t.Helper()
	if n, err := NewNode(c); err == nil {
		n.Close()
		t.Fatal("opened conflicting or damaged history")
	}
}

func TestEpochWALEveryFinalByte(t *testing.T) {
	c := walConfig(t)
	n := epochNode(t, c)
	diamond(t, n)
	pin := mustRead(t, n, "test")
	before := readBytes(t, c.WAL)
	mustWrite(t, n, change{kind: commit, id: "test", value: "ok ✓"}, &pin)
	closeEpochNode(t, n)
	after := readBytes(t, c.WAL)
	for cut := len(before); cut <= len(after); cut++ {
		storeBytes(t, c.WAL, after[:cut])
		recovered := epochNode(t, c)
		o := mustRead(t, recovered, "test")
		want := cut == len(after)
		truncated := cut - len(before)
		if want {
			truncated = 0
		}
		if o.Fresh != want || want && (o.Value != "ok ✓" || o.Commits != 1) ||
			!want && (o.CausalEpoch != pin.CausalEpoch || o.Commits != 0) ||
			o.BootGen != 2 || recovered.epochs.truncated != int64(truncated) {
			t.Fatalf("cut %d: %+v, %+v", cut, o, recovered.epochs.info())
		}
		if _, err := recovered.epochs.write(change{kind: commit, id: "test", value: "late"}, &pin, nil); !errors.Is(err, errStale) {
			t.Fatal(cut, err)
		}
		closeEpochNode(t, recovered)
	}
	// The last boot survived. There must be no torn data left in the middle.
	if o := mustRead(t, epochNode(t, c), "test"); o.BootGen != 3 || o.Value != "ok ✓" {
		t.Fatal(o)
	}
}

func TestEpochWALRejectCorruptionAndCompetingWriter(t *testing.T) {
	c := walConfig(t)
	n := epochNode(t, c)
	diamond(t, n)
	mustRejectOpen(t, c)
	before := readBytes(t, c.WAL)
	closeEpochNode(t, n)
	for _, i := range []int{0, 4, 8, 12, 20, 36, 37, 41, len(before) / 2, len(before) - 1} {
		damaged := bytes.Clone(before)
		damaged[i] ^= 0x40
		storeBytes(t, c.WAL, damaged)
		mustRejectOpen(t, c)
		if !bytes.Equal(damaged, readBytes(t, c.WAL)) {
			t.Fatal("modified corrupt file", i)
		}
	}
	storeBytes(t, c.WAL, before)
	other := c
	other.ID = "other"
	mustRejectOpen(t, other)
	other = c
	other.Cluster = "other"
	mustRejectOpen(t, other)
	other = c
	other.Snapshot = c.WAL
	mustRejectOpen(t, other)
	other = c
	other.Journal = other.WAL
	mustRejectOpen(t, other)
	other = c
	other.WAL = ""
	mustRejectOpen(t, other)
}

func TestEpochSnapshotCrashWindowAndSuffix(t *testing.T) {
	c := walConfig(t)
	n := epochNode(t, c)
	diamond(t, n)
	if _, err := n.Observe("source", "bytes"); err != nil {
		t.Fatal(err)
	}
	if _, err := n.RuleOut("failure", "bad", "trace"); err != nil {
		t.Fatal(err)
	}
	pin := mustRead(t, n, "test")
	mustWrite(t, n, change{kind: commit, id: "test", value: "verified"}, &pin)
	saved := mustRead(t, n, "test")
	route, err := n.Route(nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	old := readBytes(t, c.WAL)
	if err := n.epochs.compact(); err != nil {
		t.Fatal(err)
	}
	mustRejectOpen(t, c)
	cut := readBytes(t, c.WAL)
	if len(cut) >= len(old) {
		t.Fatal("compaction did not shrink the log")
	}
	snap := readBytes(t, c.Snapshot)
	r := mustWrite(t, n, change{kind: register, id: "added", parents: []string{"test"}}, nil)
	suffix := readBytes(t, c.WAL)[len(cut):]
	closeEpochNode(t, n)
	for _, base := range [][]byte{old, cut} {
		storeBytes(t, c.WAL, append(bytes.Clone(base), suffix...))
		n = epochNode(t, c)
		if n.epochs.info().ServerInstanceEpoch != r.ServerInstanceEpoch {
			t.Fatal("double replay")
		}
		got := mustRead(t, n, "test")
		if got.InstanceID == saved.InstanceID || got.BootGen != saved.BootGen+1 {
			t.Fatal(got)
		}
		got.InstanceID, got.BootGen = saved.InstanceID, saved.BootGen
		if !reflect.DeepEqual(got, saved) {
			t.Fatal(got, saved)
		}
		if err := n.Complete(route.Ticket, true); err == nil {
			t.Fatal("revived expired lease")
		}
		if _, err := n.epochs.write(change{kind: commit, id: "test"}, &saved, nil); !errors.Is(err, errStale) {
			t.Fatal(err)
		}
		state, err := n.Snapshot(Vector{"durable": 2})
		if err != nil || state.Records["source"].Content != "bytes" || !state.Records["failure"].RuledOut() {
			t.Fatal(state, err)
		}
		if _, err = n.Observe("source", "replacement"); err != nil {
			t.Fatal(err)
		}
		if got := mustRead(t, n, "added"); got.CausalEpoch != 2 || got.Inputs["test"] != saved.CausalEpoch+1 {
			t.Fatal(got)
		}
		closeEpochNode(t, n)
	}
	missing := c
	missing.Snapshot = ""
	mustRejectOpen(t, missing)
	flipped := bytes.Clone(snap)
	flipped[len(flipped)/2] ^= 1
	for _, bad := range [][]byte{snap[:len(snap)-1], append(bytes.Clone(snap), 0), flipped} {
		storeBytes(t, c.Snapshot, bad)
		mustRejectOpen(t, c)
	}
	storeBytes(t, c.Snapshot, snap)
	other := walConfig(t)
	other.Snapshot = c.Snapshot
	mustRejectOpen(t, other)
	n = epochNode(t, c)
	if err := n.epochs.compact(); err != nil {
		t.Fatal(err)
	}
	if err := n.epochs.compact(); err != nil {
		t.Fatal(err)
	}
	closeEpochNode(t, n)
	storeBytes(t, c.Snapshot, snap)
	mustRejectOpen(t, c)
}

func TestEpochWALBatchRecovery(t *testing.T) {
	c := walConfig(t)
	c.Sync = "batch"
	n := epochNode(t, c)
	var wg sync.WaitGroup
	for i := range 128 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if _, err := n.epochs.write(change{kind: register, id: fmt.Sprintf("n%d", i)}, nil, nil); err != nil {
				t.Error(err)
			}
		}()
	}
	wg.Wait()
	closeEpochNode(t, n)
	n = epochNode(t, c)
	if info := n.epochs.info(); info.Nodes != 128 || info.ServerInstanceEpoch != 128 {
		t.Fatal(info)
	}
	// A group can contain rejections. Only successes belong in its barrier.
	start := n.epochs.wal.size
	a, b := mustRead(t, n, "n0"), mustRead(t, n, "n1")
	group := []*epochWrite{
		{op: change{kind: commit, id: a.ID, value: "A"}, guard: &a},
		{op: change{kind: commit, id: a.ID, value: "duplicate"}, guard: &a},
		{op: change{kind: commit, id: b.ID, value: "B"}, guard: &b},
	}
	n.epochs.execute(group)
	if group[0].err != nil || !errors.Is(group[1].err, errStale) || group[2].err != nil {
		t.Fatal(group)
	}
	closeEpochNode(t, n)
	all := readBytes(t, c.WAL)
	for _, cut := range []int{int(start) + frameSize + 4, len(all) - 1, len(all)} {
		storeBytes(t, c.WAL, all[:cut])
		n = epochNode(t, c)
		if mustRead(t, n, a.ID).Fresh != (cut == len(all)) || mustRead(t, n, b.ID).Fresh != (cut == len(all)) {
			t.Fatal(cut)
		}
		closeEpochNode(t, n)
	}
}

func breakWAL(t *testing.T, n *Node) {
	t.Helper()
	// Reopen the same file read-only. WriteAt must fail.
	if err := n.epochs.wal.f.Close(); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(n.epochs.wal.path)
	if err != nil {
		t.Fatal(err)
	}
	n.epochs.wal.f = f
}

func TestEpochWALWriteFailurePoisonsUnpublishedGraph(t *testing.T) {
	c := walConfig(t)
	n := epochNode(t, c)
	diamond(t, n)
	pin := mustRead(t, n, "test")
	breakWAL(t, n)
	var err error
	if _, err = n.epochs.write(change{kind: commit, id: "test", value: "lost"}, &pin, nil); err == nil {
		t.Fatal("acknowledged failed write")
	}
	if _, err = n.epochs.observe([]string{"test"}); err == nil {
		t.Fatal("exposed failed write")
	}
	if _, err = n.epochs.write(change{kind: register, id: "other"}, nil, nil); err == nil {
		t.Fatal("accepted write after failure")
	}
	closeEpochNode(t, n)
	n = epochNode(t, c)
	if got := mustRead(t, n, "test"); got.Fresh || got.Commits != 0 {
		t.Fatal(got)
	}
}

func TestEpochWALDoesNotClobberReplacedFiles(t *testing.T) {
	for _, what := range []string{"wal", "snapshot", "new snapshot", "truncated log"} {
		t.Run(what, func(t *testing.T) {
			c := walConfig(t)
			n := epochNode(t, c)
			diamond(t, n)
			if what != "new snapshot" {
				if err := n.epochs.compact(); err != nil {
					t.Fatal(err)
				}
			}
			path := c.Snapshot
			if what == "wal" || what == "truncated log" {
				path = c.WAL
			}
			if what != "new snapshot" && what != "truncated log" {
				if err := os.Rename(path, path+".old"); err != nil {
					t.Fatal(err)
				}
			}
			storeBytes(t, path, []byte("other"))
			var err error
			if what == "new snapshot" {
				err = n.epochs.compact()
			} else {
				_, err = n.epochs.write(change{kind: register, id: "another"}, nil, nil)
			}
			if err == nil || string(readBytes(t, path)) != "other" {
				t.Fatalf("overwrote %s", what)
			}
		})
	}
}

// A later link may insert before an earlier parent in the very same group.
// Model the spare capacity of a slice decoded from a JSON registration.
func TestEpochBatchRegistrationThenLink(t *testing.T) {
	cfg := walConfig(t)
	cfg.Sync = "batch"
	n := epochNode(t, cfg)
	for _, id := range []string{"a", "b", "c", "d"} {
		mustWrite(t, n, change{kind: register, id: id}, nil)
	}
	parents := make([]string, 3, 4)
	copy(parents, []string{"b", "c", "d"})
	group := []*epochWrite{
		{op: change{kind: register, id: "all", parents: parents}},
		{op: change{kind: link, id: "all", value: "a"}},
	}
	n.epochs.execute(group)
	for _, req := range group {
		if req.err != nil {
			t.Fatal(req.err)
		}
	}
	closeEpochNode(t, n)
	n = epochNode(t, cfg)
	got := mustRead(t, n, "all")
	if !reflect.DeepEqual(got.Inputs, map[string]uint64{"a": 1, "b": 1, "c": 1, "d": 1}) || got.CausalEpoch != 2 {
		t.Fatal(got)
	}
}

func TestEpochFactWriteFailureStopsLegacyReadsAndAcknowledgements(t *testing.T) {
	c := walConfig(t)
	n := epochNode(t, c)
	if _, err := n.Observe("source", "before"); err != nil {
		t.Fatal(err)
	}
	before, err := n.Snapshot(nil)
	if err != nil {
		t.Fatal(err)
	}
	lease, err := n.Route(nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	breakWAL(t, n)
	_, fault := n.Observe("source", "after")
	var rpc *RPCError
	if !errors.As(fault, &rpc) || rpc.Code != StorageCode {
		t.Fatalf("wanted storage failure, got %v", fault)
	}
	check := func(label string, err error) {
		t.Helper()
		if !errors.Is(err, fault) {
			t.Errorf("%s returned %v after an uncertain write", label, err)
		}
	}
	_, err = n.Observe("source", "before")
	check("same-value write", err)
	_, err = n.Merge(before)
	check("no-op merge", err)
	_, err = n.Clock(nil)
	check("clock", err)
	_, err = n.Snapshot(nil)
	check("snapshot", err)
	_, err = n.snapshotRaw(nil)
	check("wire snapshot", err)
	check("flush", n.Flush())
	_, err = n.Route(nil, nil)
	check("route", err)
	check("complete", n.Complete(lease.Ticket, true))
	closeEpochNode(t, n)
	recovered, err := epochNode(t, c).Snapshot(nil)
	if err != nil || !reflect.DeepEqual(before, recovered) {
		t.Fatalf("recovered %+v, err %v", recovered, err)
	}
}

func TestEpochCompactionWaitsForSharedDirectory(t *testing.T) {
	c := walConfig(t)
	n := epochNode(t, c)
	dir, err := os.Open(filepath.Dir(c.Snapshot))
	if err != nil {
		t.Fatal(err)
	}
	defer dir.Close()
	if err = lockEpochFile(dir, false); err != nil {
		t.Fatal(err)
	}
	done := make(chan error, 1)
	go func() { done <- n.epochs.compact() }()
	select {
	case err := <-done:
		t.Fatalf("compaction failed or bypassed a held directory lock: %v", err)
	case <-time.After(20 * time.Millisecond):
	}
	if err = dir.Close(); err != nil {
		t.Fatal(err)
	}
	if err = <-done; err != nil {
		t.Fatal(err)
	}
	mustWrite(t, n, change{kind: register, id: "live"}, nil)
}
