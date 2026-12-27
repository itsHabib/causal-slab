package cluster_test

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/rand"
	"os/exec"
	"slices"
	"sync"
	"testing"

	ecs "github.com/itsHabib/causal-slab/sdk/go"
	"github.com/itsHabib/causal-slab/sdk/go/cluster"
)

func check(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

func TestBoundedHotShard(t *testing.T) {
	rng := rand.New(rand.NewSource(2026122701))
	planner, err := ecs.NewKVBlockTablePlanner(16, "fleet")
	check(t, err)
	for i := range 66 {
		n, agents := 4+i%13, 32+i%33
		workers := make([]string, n)
		for j := range workers {
			workers[j] = fmt.Sprintf("worker-%d", j)
		}
		batch := 0
		if i%2 != 0 {
			batch = agents
		}
		factor := 1 + float64(rng.Intn(5))/8
		r, err := cluster.NewPrefixAffinityRouter(workers, cluster.RouterOptions{
			CapacityFactor: factor, ConcurrentAgents: batch,
		})
		check(t, err)
		prefix := planner.BlockHashes(fmt.Sprintf("shared L0 and L1 frozen prefix for all agents in batch %d", i))
		selected := make([]string, agents)
		for j := range selected {
			selected[j], err = r.Reserve(prefix)
			check(t, err)
			limit := int(math.Ceil(float64(max(j+1, batch)) * factor / float64(n)))
			if got := r.Loads()[selected[j]]; got > limit {
				t.Fatalf("case %d worker %q has %d, limit %d", i, selected[j], got, limit)
			}
		}
		for _, w := range selected {
			check(t, r.Release(w))
		}
		if err := r.Release(selected[0]); err == nil {
			t.Fatal("double release accepted")
		}
	}
}

func TestShuffledOverflowPlacement(t *testing.T) {
	r, err := cluster.NewPrefixAffinityRouter([]string{"a", "b"}, cluster.RouterOptions{
		CapacityFactor: 1, ConcurrentAgents: 2,
	})
	check(t, err)
	first, second := []string{fmt.Sprintf("%064x", 1)}, []string{fmt.Sprintf("%064x", 2)}
	home, err := r.Reserve(first)
	check(t, err)
	overflow, err := r.Reserve(second)
	check(t, err)
	if home == overflow {
		t.Fatal("overflow ignored capacity")
	}
	check(t, r.Release(home))
	check(t, r.Release(overflow))
	secondNext, err := r.Reserve(second)
	check(t, err)
	firstNext, err := r.Reserve(first)
	check(t, err)
	if firstNext != home || secondNext != overflow {
		t.Fatal("arrival order evicted resident prefixes")
	}
	fallback, err := r.RouteWithLoads(second, map[string]int{overflow: 1})
	check(t, err)
	if fallback != home {
		t.Fatal("recorded placement exceeded capacity")
	}
}

func TestConcurrentReserve(t *testing.T) {
	r, err := cluster.NewPrefixAffinityRouter([]string{"b", "a", "c", "d"}, cluster.RouterOptions{
		CapacityFactor: 1, ConcurrentAgents: 64,
	})
	check(t, err)
	prefix := []string{fmt.Sprintf("%064x", 42)}
	home, err := r.Route(prefix)
	check(t, err)
	fallback, err := r.RouteWithLoads(prefix, map[string]int{home: 16})
	check(t, err)
	if fallback == home {
		t.Fatal("saturated worker remains selected")
	}
	var wg sync.WaitGroup
	for range 64 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if _, err := r.Reserve(prefix); err != nil {
				t.Error(err)
			}
		}()
	}
	wg.Wait()
	for w, n := range r.Loads() {
		if n != 16 {
			t.Errorf("unbalanced worker %q: %d", w, n)
		}
	}
	if _, err := r.Reserve(prefix); err == nil {
		t.Fatal("exhausted pool accepted a request")
	}
	if _, err := r.Route([]string{"raw text"}); err == nil {
		t.Fatal("invalid digest accepted")
	}
	if w, err := r.RouteWithLoads(nil, map[string]int{"a": 1}); err != nil || w != "b" {
		t.Fatalf("no-prefix least loaded worker: %q, %v", w, err)
	}
}

func graphFixture(t *testing.T) *ecs.EpistemicGraph {
	t.Helper()
	g := ecs.NewEpistemicGraph()
	check(t, g.PinInvariant("rule", "verify every reference"))
	hot, err := g.ObserveFact("α", "first")
	check(t, err)
	cold, err := g.ObserveFact("β", "second")
	check(t, err)
	check(t, g.RuleOut("h:雪", "try <A&B>", "trace #3:\n\"no\"", hot.Ref(), cold.Ref()))
	prev := hot.Ref()
	for i := 129; i >= 0; i-- {
		id := fmt.Sprintf("c%03d", i)
		c, err := g.DeriveClaim(id, id, prev, ecs.Revision{ID: "rule", Rev: 1})
		check(t, err)
		prev = c.Ref()
	}
	_, err = g.DeriveClaim("control", "independent", cold.Ref())
	check(t, err)
	return g
}

func TestFencedGossip(t *testing.T) {
	g := graphFixture(t)
	for _, badSlab := range []string{"", " ", ".", "..", "a/b", `a\b`} {
		if _, err := cluster.NewShardReplica(badSlab, g, false); err == nil {
			t.Fatalf("accepted invalid replica slab ID %q", badSlab)
		}
	}
	writer, err := cluster.NewShardReplica("s", g, true)
	check(t, err)
	peer, err := cluster.NewShardReplica("s", g, false)
	check(t, err)
	read, err := peer.ReadClaim("c000", 0)
	check(t, err)
	read.Claim.Requires[0].ID = "detached"
	read, err = peer.ReadClaim("c000", 0)
	check(t, err)
	if read.Epoch != 0 || read.Claim.Requires[0].ID != "c001" {
		t.Fatal("mutable read exposed to caller")
	}
	first, err := writer.Invalidate("α")
	check(t, err)
	if !slices.Equal(first.Words, []string{"ffffffffffffffff", "ffffffffffffffff", "000000000000000b"}) {
		t.Fatalf("transitive closure bitmap: %v", first.Words)
	}
	if got, err := peer.ReadClaim("c000", 1); got != nil || !errors.Is(err, ecs.ErrStaleEpoch) {
		t.Fatalf("behind minimum epoch: %+v %v", got, err)
	}
	peer.Fence(first.Epoch)
	peer.Fence(0)
	if got, err := peer.ReadClaim("control", 0); got != nil || !errors.Is(err, ecs.ErrStaleEpoch) {
		t.Fatalf("local fence ignored before delivery: %+v %v", got, err)
	}
	var wg sync.WaitGroup
	for range 32 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			got, err := peer.ReadClaim("c000", 0)
			if got != nil || !(errors.Is(err, ecs.ErrStaleClaim) || errors.Is(err, ecs.ErrStaleEpoch)) {
				t.Errorf("stale read across fence: %+v %v", got, err)
			}
		}()
	}
	applied, err := peer.Apply(first)
	check(t, err)
	wg.Wait()
	if !applied {
		t.Fatal("first packet dropped")
	}
	if got, err := peer.ReadClaim("c000", 0); got != nil || !errors.Is(err, ecs.ErrStaleClaim) {
		t.Fatalf("stale claim after delivery: %+v %v", got, err)
	}
	read, err = peer.ReadClaim("control", 1)
	check(t, err)
	if read.Epoch != 1 {
		t.Fatal("wrong epoch for independent claim")
	}

	lagging, err := cluster.NewShardReplica("s", g, false)
	check(t, err)
	bad := first
	bad.Words = slices.Clone(first.Words)
	bad.Words[0] = "fffffffffffffffe"
	if _, err := lagging.Apply(bad); err == nil || lagging.Epoch() != 0 {
		t.Fatal("partial bitmap advanced epoch")
	}
	second, err := writer.Invalidate("β")
	check(t, err)
	for i, p := range []cluster.InvalidationGossip{second, first, second} {
		applied, err := lagging.Apply(p)
		check(t, err)
		if applied != (i == 0) || lagging.Epoch() != 2 {
			t.Fatal("non-monotone replay")
		}
	}
	for _, id := range []string{"control", "c000"} {
		if _, err := lagging.ReadClaim(id, 2); !errors.Is(err, ecs.ErrStaleClaim) {
			t.Fatalf("late delivery lost invalidation of %s", id)
		}
	}
}

// Exercise both directions with the actual Python SDK, including bits above
// the JSON safe integer limit and differently ordered prerequisites.
func TestPythonGossipAndRingInterop(t *testing.T) {
	g := graphFixture(t)
	writer, err := cluster.NewShardReplica("s", g, true)
	check(t, err)
	first, err := writer.Invalidate("α")
	check(t, err)
	data, err := json.Marshal(first)
	check(t, err)
	cmd := exec.Command("python3", "-B", "-c", `
import json, sys
from ecs import ECS, KVBlockTablePlanner
from ecs.cluster import InvalidationGossip, PrefixAffinityRouter, ShardReplica

m = ECS()
m.observe_fact("β", "second")
m.observe_fact("α", "first")
m.pin_invariant("rule", "verify every reference")
m.rule_out("h:雪", "try <A&B>", falsifying_trace='trace #3:\n"no"', evidence=["β", "α"])
# Repeated pins denote one prerequisite, as in Go's DeriveClaim.
m.derive_claim("control", "independent", depends_on=["β", "β"])
prev = "α"
for i in reversed(range(130)):
    node = f"c{i:03}"
    m.derive_claim(node, node, depends_on=["rule", prev])
    prev = node

peer = ShardReplica("s", m.graph)
peer.apply(InvalidationGossip.from_dict(json.load(sys.stdin)))
peer.read_claim("control", min_epoch=1)
writer = ShardReplica("s", m.graph, writer=True)
writer.invalidate("α")
packet = writer.invalidate("β")
planner = KVBlockTablePlanner(block_size=16, cache_salt="fleet")
router = PrefixAffinityRouter(list("hgfedcba"), concurrent_agents=64)
workers = [router.reserve(planner.plan(f"frozen L0 and L1 α prefix {i % 23:02} in batch").block_hashes)
           for i in range(64)]
print(json.dumps({"workers": workers, "packet": packet.to_dict()}))
`)
	cmd.Dir = "../../.."
	cmd.Stdin = bytes.NewReader(data)
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	output, err := cmd.Output()
	if err != nil {
		t.Fatalf("Python replica: %v: %s", err, stderr.String())
	}
	var reply struct {
		Workers []string                   `json:"workers"`
		Packet  cluster.InvalidationGossip `json:"packet"`
	}
	check(t, json.Unmarshal(output, &reply))
	peer, err := cluster.NewShardReplica("s", g, false)
	check(t, err)
	_, err = peer.Apply(reply.Packet)
	check(t, err)
	if _, err := peer.ReadClaim("control", 2); !errors.Is(err, ecs.ErrStaleClaim) {
		t.Fatalf("missing Python invalidation: %v", err)
	}
	router, err := cluster.NewPrefixAffinityRouter([]string{"a", "b", "c", "d", "e", "f", "g", "h"}, cluster.RouterOptions{ConcurrentAgents: 64})
	check(t, err)
	planner, err := ecs.NewKVBlockTablePlanner(16, "fleet")
	check(t, err)
	if len(reply.Workers) != 64 {
		t.Fatalf("expected 64 decisions, got %d", len(reply.Workers))
	}
	for i, w := range reply.Workers {
		prefix := planner.BlockHashes(fmt.Sprintf("frozen L0 and L1 α prefix %02d in batch", i%23))
		got, err := router.Reserve(prefix)
		check(t, err)
		if got != w {
			t.Fatalf("request %d: Python %s, Go %s", i, w, got)
		}
	}
}
