package cluster_test

import (
	"encoding/json"
	"errors"
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"testing"

	ecs "github.com/itsHabib/causal-slab/sdk/go"
	"github.com/itsHabib/causal-slab/sdk/go/cluster"
)

func newNode(t *testing.T, cfg cluster.Config) *cluster.Node {
	t.Helper()
	n, err := cluster.NewNode(cfg)
	check(t, err)
	t.Cleanup(func() { check(t, n.Close()) })
	return n
}

func snapshot(t *testing.T, n *cluster.Node) cluster.State {
	t.Helper()
	s, err := n.Snapshot(nil)
	check(t, err)
	return s
}

func observe(t *testing.T, n *cluster.Node, id, value string) cluster.Vector {
	t.Helper()
	v, err := n.Observe(id, value)
	check(t, err)
	return v
}

func merge(t *testing.T, n *cluster.Node, s cluster.State) cluster.State {
	t.Helper()
	got, err := n.Merge(s)
	check(t, err)
	return got
}

func TestCausalSuccessorSurvivesAllDeliveryOrders(t *testing.T) {
	a := newNode(t, cluster.Config{ID: "a"})
	b := newNode(t, cluster.Config{ID: "b"})
	z := newNode(t, cluster.Config{ID: "z"})
	observe(t, z, "job", "pending")
	older := snapshot(t, z)
	observe(t, z, "job", "running")
	later := snapshot(t, z)
	observe(t, b, "side", "keep")
	observe(t, b, "job", "concurrent")
	concurrent := snapshot(t, b)
	merge(t, a, later)
	joined := merge(t, a, concurrent)
	if joined.Records["job"].Content != "running" {
		t.Fatal("concurrent equal logical times must break ties by writer")
	}
	// Writer a's first revision follows two revisions from each other writer.
	// Neither the largest sequence nor the largest actor ID can identify it.
	observe(t, a, "job", "finished")
	head := snapshot(t, a)
	if head.Records["job"].Revision != 1 || head.Records["job"].Tick != 5 {
		t.Fatalf("unexpected causal time: %+v", head)
	}
	var permutations int
	var visit func([]cluster.State, int)
	visit = func(p []cluster.State, start int) {
		if start < len(p) {
			for i := start; i < len(p); i++ {
				p[i], p[start] = p[start], p[i]
				visit(p, start+1)
				p[i], p[start] = p[start], p[i]
			}
			return
		}
		reader := newNode(t, cluster.Config{ID: "reader"})
		for _, packet := range p {
			merge(t, reader, packet)
			merge(t, reader, packet)
		}
		if got := snapshot(t, reader); !reflect.DeepEqual(got, head) {
			t.Fatalf("order %d overwrote a causal successor: %+v", permutations, got)
		}
		permutations++
	}
	visit([]cluster.State{older, later, concurrent, head}, 0)
	if permutations != 24 {
		t.Fatalf("covered %d permutations", permutations)
	}
}

func TestGossipConvergesAfterReorderingAndRetries(t *testing.T) {
	rng := rand.New(rand.NewSource(23))
	var nodes []*cluster.Node
	for _, id := range []string{"a", "b", "c", "d"} {
		nodes = append(nodes, newNode(t, cluster.Config{ID: id}))
	}
	var packets []cluster.State
	for i := range 400 {
		node := nodes[rng.Intn(len(nodes))]
		id := fmt.Sprintf("key-%d", rng.Intn(32))
		switch {
		case i%17 == 0:
			_, err := node.RuleOut(id, "guess", fmt.Sprintf("failed at %d", i))
			check(t, err)
		case i%3 == 0:
			merge(t, node, packets[rng.Intn(len(packets))])
		default:
			if _, err := node.Observe(id, fmt.Sprint(i)); err != nil && !errors.Is(err, cluster.ErrRuledOut) {
				t.Fatal(err)
			}
		}
		packets = append(packets, snapshot(t, node))
	}
	var expected cluster.State
	for i, node := range nodes {
		for _, j := range rng.Perm(len(packets)) {
			merge(t, node, packets[j])
		}
		head := snapshot(t, node)
		if i == 0 {
			expected = head
		} else if !reflect.DeepEqual(head, expected) {
			t.Fatalf("replica %d diverged", i)
		}
	}
	for _, packet := range packets {
		for id, r := range packet.Records {
			if r.RuledOut() && !expected.Records[id].RuledOut() {
				t.Fatalf("resurrected %s", id)
			}
		}
	}
}

func TestValidationAndDetachedSnapshots(t *testing.T) {
	for _, cfg := range []cluster.Config{
		{}, {ID: "bad/name"}, {ID: "a", Peers: []string{"a"}},
		{ID: "a", CachePages: -1}, {ID: "a", SlotsPerWorker: -1},
	} {
		if _, err := cluster.NewNode(cfg); err == nil {
			t.Fatal("accepted invalid config", cfg)
		}
	}
	a := newNode(t, cluster.Config{ID: "a"})
	b := newNode(t, cluster.Config{ID: "b"})
	clock := observe(t, a, "job", "old")
	clock["a"] = 999
	s := snapshot(t, a)
	delete(s.Records, "job")
	s.Clock["a"] = 999
	if _, err := a.Snapshot(clock); !errors.Is(err, cluster.ErrBehind) {
		t.Fatalf("escaped snapshot or ignored fence: %v", err)
	}
	if _, err := a.RuleOut("job", "bad", " "); err == nil {
		t.Fatal("accepted blank trace")
	}
	for _, id := range []string{"", "cluster:state", "cluster:kv:one", "a,b"} {
		if _, err := a.Observe(id, "value"); err == nil {
			t.Fatal("accepted invalid record ID")
		}
	}
	baseline := snapshot(t, a)
	if baseline.Records["job"].Content != "old" || baseline.Clock["a"] != 1 {
		t.Fatal("mutation leaked from caller")
	}
	observe(t, b, "build", "new")
	for i, mutate := range []func(*cluster.State){
		func(s *cluster.State) { s.Cluster = "other" },
		func(s *cluster.State) { s.Clock["a"] = 2 },
		func(s *cluster.State) { s.Clock["b"] = 0 },
		func(s *cluster.State) { s.Records["clone"] = s.Records["build"] },
		func(s *cluster.State) { s.Records["build"] = cluster.Record{} },
		func(s *cluster.State) { s.Records = nil },
		func(s *cluster.State) { s.Clock[""] = 1 },
	} {
		incoming := snapshot(t, b)
		mutate(&incoming)
		if _, err := a.Merge(incoming); err == nil || !reflect.DeepEqual(snapshot(t, a), baseline) {
			t.Fatalf("malformed packet %d changed state or was accepted", i)
		}
	}
	merge(t, a, snapshot(t, b))
	conflict := snapshot(t, b)
	record := conflict.Records["build"]
	record.Content = "different"
	conflict.Records["build"] = record
	if _, err := a.Merge(conflict); err == nil {
		t.Fatal("accepted two values at the same writer revision")
	}
}

func TestClusterJournalRestartAndRecorder(t *testing.T) {
	path := filepath.Join(t.TempDir(), "cluster.db")
	cfg := cluster.Config{ID: "a", Journal: path}
	n := newNode(t, cfg)
	observe(t, n, "guess", "pending")
	observe(t, n, "guess", "pending")
	_, err := n.RuleOut("guess", "accept a partial response", "expected 20 bytes, got 5")
	check(t, err)
	_, err = n.RuleOut("guess", "accept a partial response", "expected 20 bytes, got 5")
	check(t, err)
	if _, err := n.Observe("guess", "try again"); !errors.Is(err, cluster.ErrRuledOut) {
		t.Fatal("reopened a falsified hypothesis")
	}
	planner, err := ecs.NewKVBlockTablePlanner(cluster.PrefixBlockSize, "model")
	check(t, err)
	tokens := make([]uint32, 128)
	for i := range 2 {
		tokens[70] = uint32(i)
		r, err := n.Route(planner.HashBlocks(tokens), nil)
		check(t, err)
		check(t, n.Complete(r.Ticket, true))
		if i == 0 {
			check(t, n.Flush())
			check(t, n.Flush())
		}
	}
	initial := snapshot(t, n)
	if !reflect.DeepEqual(initial.Clock, cluster.Vector{"a": 2}) {
		t.Fatalf("replays or checkpoints changed revision vector: %+v", initial)
	}
	check(t, n.Close())
	if _, err := n.Snapshot(nil); !errors.Is(err, cluster.ErrClosed) {
		t.Fatalf("closed node still readable: %v", err)
	}
	slab, err := ecs.Open(path)
	check(t, err)
	if slab.StoreRevision() != 5 { // initial metadata, observe, rule out, two worker samples
		t.Fatalf("journal revisions: %d", slab.StoreRevision())
	}
	facts, _, _, rejected := slab.SnapshotWithRuledOut()
	check(t, slab.Close())
	if len(rejected) != 1 || rejected[0].ID != "cluster:ruled:guess" ||
		rejected[0].FalsifyingTrace != "expected 20 bytes, got 5" ||
		!reflect.DeepEqual(rejected[0].EvidenceRefs, []ecs.Revision{{ID: "guess", Rev: 1}}) {
		t.Fatalf("missing persisted tombstone: %+v", rejected)
	}
	var sample cluster.WorkerSample
	for _, f := range facts {
		if f.ID == "cluster:kv:a" {
			check(t, json.Unmarshal([]byte(f.Content), &sample))
		}
	}
	if sample.BlockSize != 64 || sample.Reused != 1 || sample.Invalidated != 1 || len(sample.Hashes) != 2 {
		t.Fatalf("bad worker sample: %+v", sample)
	}
	html := filepath.Join(t.TempDir(), "flight-recorder.html")
	check(t, ecs.ExportStudio(path, html))
	page, err := os.ReadFile(html)
	check(t, err)
	for _, want := range []string{`"invalidated":1`, `"reused":1`, "expected 20 bytes, got 5"} {
		if !strings.Contains(string(page), want) {
			t.Fatalf("recorder lost %q", want)
		}
	}
	if strings.Contains(string(page), sample.Hashes[0]) || strings.Contains(string(page), "cluster:state") {
		t.Fatal("raw private page IDs or replication metadata escaped into HTML")
	}
	if _, err := cluster.NewNode(cluster.Config{ID: "different", Journal: path}); err == nil {
		t.Fatal("reused journal under another writer name")
	}
	restarted := newNode(t, cfg)
	if got := snapshot(t, restarted); !reflect.DeepEqual(initial, got) {
		t.Fatal("restart changed durable state")
	}
	cold, err := restarted.Route(sample.Hashes, initial.Clock)
	check(t, err)
	if cold.Reused != 0 {
		t.Fatal("telemetry reused as live worker residency after restart")
	}
	if got := observe(t, restarted, "other", "next"); got["a"] != 3 {
		t.Fatal("writer revision not restored")
	}
}

func TestConcurrentNodeOperations(t *testing.T) {
	n := newNode(t, cluster.Config{ID: "a", SlotsPerWorker: 16})
	var wg sync.WaitGroup
	for i := range 12 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := range 12 {
				v, err := n.Observe(fmt.Sprint(i), fmt.Sprint(j))
				if err != nil {
					t.Error(err)
					return
				}
				if _, err := n.Snapshot(v); err != nil {
					t.Error(err)
				}
				r, err := n.Route(nil, v)
				if err != nil {
					t.Error(err)
					return
				}
				if err := n.Complete(r.Ticket, true); err != nil {
					t.Error(err)
				}
			}
		}()
	}
	wg.Wait()
	if head := snapshot(t, n); head.Clock["a"] != 144 || len(head.Records) != 12 {
		t.Fatalf("concurrent write lost: %+v", head)
	}
}

func TestAcknowledgedKeysCannotDisappear(t *testing.T) {
	writer := newNode(t, cluster.Config{ID: "a"})
	reader := newNode(t, cluster.Config{ID: "b"})
	observe(t, writer, "x", "one")
	before := merge(t, reader, snapshot(t, writer))
	observe(t, writer, "y", "two")
	incomplete := snapshot(t, writer)
	delete(incomplete.Records, "x")
	if _, err := reader.Merge(incomplete); err == nil || !reflect.DeepEqual(before, snapshot(t, reader)) {
		t.Fatal("an incomplete packet advanced the causal fence")
	}
	merge(t, reader, snapshot(t, writer))
}

func TestRemoteFactInvalidatesLocalJournalClaims(t *testing.T) {
	path := filepath.Join(t.TempDir(), "node.db")
	cfg := cluster.Config{ID: "a", Journal: path}
	a := newNode(t, cfg)
	peer := newNode(t, cluster.Config{ID: "b"})
	observe(t, a, "job", "queued")
	observe(t, a, "docs", "reviewed")
	merge(t, peer, snapshot(t, a))
	check(t, a.Close())

	// Add ordinary ECS claims while the journal's replication writer is closed.
	s, err := ecs.Open(path)
	check(t, err)
	for _, id := range []string{"job", "docs"} {
		fact, ok := s.CurrentRevision(id)
		if !ok {
			t.Fatalf("missing fact projection %s", id)
		}
		_, err = s.DeriveClaim(id+"-summary", "interpret the current observation", fact)
		check(t, err)
	}
	check(t, s.Close())
	a = newNode(t, cfg)
	observe(t, peer, "job", "completed")
	merge(t, a, snapshot(t, peer))
	check(t, a.Close())
	s, err = ecs.Open(path)
	check(t, err)
	defer s.Close()
	if got := s.StaleCone(); !reflect.DeepEqual(got, []string{"job-summary"}) {
		t.Fatalf("wrong stale cone after replication: %v", got)
	}
}

func TestJournalConflictDoesNotPublishSpeculativeWrites(t *testing.T) {
	path := filepath.Join(t.TempDir(), "node.db")
	cfg := cluster.Config{ID: "a", Journal: path}
	n := newNode(t, cfg)
	observe(t, n, "work", "one")
	before := snapshot(t, n)
	other, err := ecs.Open(path)
	check(t, err)
	_, err = other.ObserveFact("work", "different")
	check(t, err)
	check(t, other.Close())
	if _, err := n.Observe("work", "two"); !errors.Is(err, ecs.ErrStoreConflict) ||
		!reflect.DeepEqual(before, snapshot(t, n)) {
		t.Fatalf("published a failed journal commit: %v", err)
	}
	check(t, n.Close())
	if _, err := cluster.NewNode(cfg); err == nil {
		t.Fatal("out-of-band change to a replicated value went unnoticed")
	}
}

func TestFirstSnapshotCannotAdvertiseMissingWrites(t *testing.T) {
	a := newNode(t, cluster.Config{ID: "a"})
	b := newNode(t, cluster.Config{ID: "b"})
	observe(t, a, "first", "one")
	floor, err := a.RuleOut("second", "attempt", "failed")
	check(t, err)
	for _, key := range []string{"first", "second"} {
		partial := snapshot(t, a)
		delete(partial.Records, key)
		if _, err := b.Merge(partial); err == nil {
			t.Fatalf("accepted omission of %q", key)
		}
		if key == "second" {
			partial.RecordCount = len(partial.Records)
			if _, err := b.Merge(partial); err == nil {
				t.Fatal("accepted clock beyond final write")
			}
		}
		if _, err := b.Snapshot(floor); !errors.Is(err, cluster.ErrBehind) {
			t.Fatalf("advanced past missing write: %v", err)
		}
	}
	merge(t, b, snapshot(t, a))
	if !reflect.DeepEqual(snapshot(t, b), snapshot(t, a)) {
		t.Fatal("valid recovery failed")
	}
}

func TestRemoteTombstoneDoesNotRetainLosingEvidence(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "first.db")
	local := newNode(t, cluster.Config{ID: "a", Journal: path})
	remote := newNode(t, cluster.Config{ID: "b"})
	for _, tc := range []struct {
		node  *cluster.Node
		label string
	}{{local, "local"}, {remote, "remote"}} {
		observe(t, tc.node, "fix", tc.label)
		_, err := tc.node.RuleOut("fix", tc.label, tc.label+" evidence")
		check(t, err)
	}
	merge(t, local, snapshot(t, remote))
	check(t, local.Close())
	s, err := ecs.Open(path)
	check(t, err)
	_, _, _, ledger := s.SnapshotWithRuledOut()
	check(t, s.Close())
	if len(ledger) != 1 || ledger[0].FalsifyingTrace != "remote evidence" || ledger[0].EvidenceRefs == nil || len(ledger[0].EvidenceRefs) != 0 {
		t.Fatalf("foreign trace retained unrelated local evidence: %+v", ledger)
	}
	reopened := newNode(t, cluster.Config{ID: "a", Journal: path})
	if snapshot(t, reopened).Records["fix"] != snapshot(t, remote).Records["fix"] {
		t.Fatal("foreign winner lost on restart")
	}
}
