package cluster_test

import (
	"context"
	"errors"
	"fmt"
	"math/rand"
	"slices"
	"testing"
	"time"

	ecs "github.com/itsHabib/causal-slab/sdk/go"
	"github.com/itsHabib/causal-slab/sdk/go/cluster"
)

func TestBoundedWorkerCacheAndLongestPrefix(t *testing.T) {
	n := newNode(t, cluster.Config{ID: "a", Peers: []string{"b"}, SlotsPerWorker: 2, CachePages: 4})
	check(t, n.ReportWorker("b", nil))
	p, err := ecs.NewKVBlockTablePlanner(64, "workspace")
	check(t, err)
	tokens := make([]uint32, 128)
	hashes := p.HashBlocks(tokens)
	first, err := n.Route(hashes, nil)
	check(t, err)
	second, err := n.Route(hashes, nil)
	check(t, err)
	if first.Worker != second.Worker || first.Reused != 0 || second.Reused != 0 {
		t.Fatal("cold in-flight pages escaped isolation")
	}
	third, err := n.Route(hashes, nil)
	check(t, err)
	if third.Worker == first.Worker {
		t.Fatal("third request exceeded capacity")
	}
	check(t, n.Complete(first.Ticket, true))
	check(t, n.Complete(second.Ticket, false))
	check(t, n.Complete(third.Ticket, false))
	if err := n.Complete(first.Ticket, true); err == nil {
		t.Fatal("completed a ticket twice")
	}
	tokens[90]++
	partial, err := n.Route(p.HashBlocks(tokens), nil)
	check(t, err)
	if partial.Worker != first.Worker || partial.Reused != 1 {
		t.Fatalf("lost partial prefix: %+v", partial)
	}
	check(t, n.Complete(partial.Ticket, false))
	if _, err := n.Route([]string{"not a digest"}, nil); err == nil {
		t.Fatal("accepted raw prefix")
	}
	if _, err := n.Route(p.HashBlocks(make([]uint32, 5*64)), nil); err == nil {
		t.Fatal("oversized request escaped worker limit")
	}
	one := newNode(t, cluster.Config{ID: "only", CachePages: 4})
	for i, expected := range []int{0, 2, 0, 0} {
		prefix := hashes
		if i == 2 {
			full := make([]uint32, 4*64)
			full[0] = 7
			prefix = p.HashBlocks(full)
		}
		r, err := one.Route(prefix, nil)
		check(t, err)
		if r.Reused != expected {
			t.Fatalf("turn %d: got %d reused pages, want %d", i, r.Reused, expected)
		}
		check(t, one.Complete(r.Ticket, true))
	}
}

func TestRPCRouteFailover(t *testing.T) {
	n := newNode(t, cluster.Config{ID: "a", Peers: []string{"b"}, SlotsPerWorker: 1})
	peer := newNode(t, cluster.Config{ID: "b"})
	ctx := context.Background()
	api, _ := client(t, n)
	cb, wire := client(t, peer)
	check(t, n.Sync(ctx, "b", cb))
	request := map[string]any{"prefix_hashes": []string{}}
	var first, second cluster.Reservation
	check(t, api.Call(ctx, "route", request, &first))
	check(t, api.Call(ctx, "route", request, &second))
	if first.Worker != "a" || second.Worker != "b" {
		t.Fatalf("unexpected assignment: %+v %+v", first, second)
	}
	check(t, api.Call(ctx, "worker_down", map[string]string{"worker": "b"}, nil))
	if err := api.Call(ctx, "complete", map[string]any{"ticket": second.Ticket, "success": true}, nil); err == nil {
		t.Fatal("accepted a completion after worker loss")
	}
	var rpc *cluster.RPCError
	if err := api.Call(ctx, "route", request, &second); !errors.As(err, &rpc) || rpc.Code != -32003 {
		t.Fatalf("overcommitted surviving worker: %v", err)
	}
	check(t, n.Sync(ctx, "b", cb))
	check(t, api.Call(ctx, "route", request, &second))
	wire.blocked.Store(true)
	if err := n.Sync(ctx, "b", cb); err == nil {
		t.Fatal("failed link reported success")
	}
	if _, err := n.Route(nil, nil); !errors.Is(err, cluster.ErrNoWorker) {
		t.Fatal("failed round trip left peer eligible")
	}
	wire.blocked.Store(false)
	check(t, n.Sync(ctx, "b", cb))
	fence := observe(t, n, "job", "revised")
	if _, err := n.Route(nil, nil); !errors.Is(err, cluster.ErrNoWorker) {
		t.Fatal("lagging peer remained eligible")
	}
	check(t, n.Sync(ctx, "b", cb))
	b, err := n.Route(nil, fence)
	check(t, err)
	if b.Worker != "b" {
		t.Fatal("fresh peer did not rejoin")
	}
	check(t, api.Call(ctx, "complete", map[string]any{"ticket": first.Ticket, "success": true}, nil))
	check(t, n.Complete(b.Ticket, true))
	if _, err := n.Route(nil, cluster.Vector{"a": 99}); !errors.Is(err, cluster.ErrNoWorker) {
		t.Fatal("ignored client fence")
	}
}

// Eight cold trials, 32 shuffled clients per turn, 22 frozen pages and one
// changing page. Track full plans independently of the router after each
// batch completes. No GPU or TCP listener is involved.
func TestPrefixBlockHitRate(t *testing.T) {
	const (
		agents  = 32
		workers = 8
		turns   = 16
		trials  = 8
		frozen  = 22
	)
	names := make([]string, workers)
	for i := range names {
		names[i] = fmt.Sprintf("worker-%d", i)
	}
	var trace [turns][agents][]string
	p, err := ecs.NewKVBlockTablePlanner(64, "reference")
	check(t, err)
	for i := range agents {
		tokens := make([]uint32, (frozen+1)*64)
		for j := range tokens {
			tokens[j] = uint32(i*len(tokens) + j)
		}
		for turn := range turns {
			tokens[len(tokens)-1] = uint32(turn)
			trace[turn][i] = p.HashBlocks(tokens)
		}
	}
	rng := rand.New(rand.NewSource(2026122701))
	var hits, requested int
	for range trials {
		router := newNode(t, cluster.Config{
			ID: names[0], Peers: names[1:], CachePages: 92, SlotsPerWorker: 4,
		})
		for _, id := range names[1:] {
			other := newNode(t, cluster.Config{ID: id})
			peer, _ := client(t, other)
			check(t, router.Sync(context.Background(), id, peer))
		}
		api, _ := client(t, router)
		resident := make(map[string]map[string]bool)
		for _, plans := range trace {
			next := make(map[string]map[string]bool)
			tickets := make([]string, 0, agents)
			for _, agent := range rng.Perm(agents) {
				var r cluster.Reservation
				params := map[string][]string{"prefix_hashes": plans[agent][:frozen]}
				check(t, api.Call(context.Background(), "route", params, &r))
				if next[r.Worker] == nil {
					next[r.Worker] = make(map[string]bool)
				}
				actual := 0
				for i, h := range plans[agent] {
					if i == actual && resident[r.Worker][h] {
						actual++
					}
					next[r.Worker][h] = true
				}
				if actual != r.Reused || r.Blocks != frozen || len(next[r.Worker]) > 92 {
					t.Fatalf("inconsistent worker %s: %+v resident=%d", r.Worker, r, actual)
				}
				hits += actual
				requested += len(plans[agent])
				tickets = append(tickets, r.Ticket)
			}
			for _, ticket := range tickets {
				params := map[string]any{"ticket": ticket, "success": true}
				check(t, api.Call(context.Background(), "complete", params, nil))
			}
			resident = next
		}
	}
	t.Logf("64-token worker-local prefix hits: %d/%d (%.3f%%)", hits, requested, 100*float64(hits)/float64(requested))
	if hits*100 < 89*requested {
		t.Fatal("prefix reuse below 89% on the reference-shaped workload")
	}
}

// This measures local health update + rerouting. Link detection and model
// latency depend on the deployment and are deliberately outside this timer.
func TestSubMillisecondLocalFailover(t *testing.T) {
	n := newNode(t, cluster.Config{ID: "a", Peers: []string{"b", "c", "d", "e", "f", "g", "h"}})
	v := observe(t, n, "run", "started")
	for _, id := range []string{"b", "c", "d", "e", "f", "g", "h"} {
		check(t, n.ReportWorker(id, v))
	}
	p, err := ecs.NewKVBlockTablePlanner(64, "job")
	check(t, err)
	h := p.HashBlocks(make([]uint32, 64*22))
	// Ensure the original assignment is a peer so it can fall behind.
	check(t, n.MarkDown("a"))
	home, err := n.Route(h, v)
	check(t, err)
	check(t, n.Complete(home.Ticket, true))
	for _, reason := range []string{"drop", "lag"} {
		durations := make([]time.Duration, 1000)
		fallback := ""
		for i := range durations {
			check(t, n.ReportWorker(home.Worker, v))
			warm, err := n.Route(h, v)
			check(t, err)
			check(t, n.Complete(warm.Ticket, true))
			active, err := n.Route(h, v)
			check(t, err)
			if active.Worker != home.Worker || active.Reused != len(h) {
				t.Fatal("missing active warm placement before failover")
			}
			start := time.Now()
			if reason == "drop" {
				err = n.MarkDown(home.Worker)
			} else {
				err = n.ReportWorker(home.Worker, nil)
			}
			next, routeErr := n.Route(h, v)
			durations[i] = time.Since(start)
			check(t, err)
			check(t, routeErr)
			if n.Complete(active.Ticket, true) == nil {
				t.Fatal("failed worker retained its outstanding ticket")
			}
			if next.Worker == home.Worker || next.Worker == "a" || fallback != "" && next.Worker != fallback {
				t.Fatalf("non-deterministic failover: %+v -> %+v", home, next)
			}
			fallback = next.Worker
			check(t, n.Complete(next.Ticket, false))
		}
		slices.Sort(durations)
		p95 := durations[len(durations)*95/100]
		t.Logf("local %s + 22-page reroute p95 %v, %s -> %s", reason, p95, home.Worker, fallback)
		if p95 >= time.Millisecond {
			t.Fatalf("local %s failover p95 %v exceeded 1ms", reason, p95)
		}
	}
}

func TestPeerRestartBetweenHeartbeatsDiscardsColdPlacement(t *testing.T) {
	n := newNode(t, cluster.Config{ID: "a", Peers: []string{"b"}})
	check(t, n.MarkDown("a"))
	syncPeer := func() {
		restarted := newNode(t, cluster.Config{ID: "b"})
		c, _ := client(t, restarted)
		check(t, n.Sync(context.Background(), "b", c))
	}
	syncPeer()
	prefix := []string{fmt.Sprintf("%064x", 1)}
	first, err := n.Route(prefix, nil)
	check(t, err)
	check(t, n.Complete(first.Ticket, true))
	pending, err := n.Route(prefix, nil)
	check(t, err)
	if pending.Reused != 1 {
		t.Fatal("worker never warmed up")
	}
	syncPeer() // same durable clock, different process
	if n.Complete(pending.Ticket, true) == nil {
		t.Fatal("new process accepted previous worker's ticket")
	}
	cold, err := n.Route(prefix, nil)
	check(t, err)
	if cold.Reused != 0 {
		t.Fatal("worker restarted with an impossible cache hit")
	}
}

func TestUnavailableWorkerStillReplicates(t *testing.T) {
	n := newNode(t, cluster.Config{ID: "a", Peers: []string{"b"}})
	peer := newNode(t, cluster.Config{ID: "b"})
	ctx := context.Background()
	b, _ := client(t, peer)
	check(t, n.MarkDown("a"))
	params := map[string]string{"worker": "b"}
	check(t, b.Call(ctx, "worker_down", params, nil))
	observe(t, peer, "still", "replicating")
	check(t, n.Sync(ctx, "b", b))
	if snapshot(t, n).Records["still"].Content != "replicating" {
		t.Fatal("unavailable worker stopped replicating")
	}
	if _, err := n.Route(nil, nil); !errors.Is(err, cluster.ErrNoWorker) {
		t.Fatal("successful gossip revived a disabled worker")
	}
	check(t, b.Call(ctx, "worker_up", params, nil))
	check(t, n.Sync(ctx, "b", b))
	r, err := n.Route(nil, nil)
	check(t, err)
	if r.Worker != "b" {
		t.Fatalf("worker did not rejoin: %+v", r)
	}
}

func TestWorkerLeasesCanBeReclaimed(t *testing.T) {
	n := newNode(t, cluster.Config{ID: "a", SlotsPerWorker: 1})
	if reply := n.HandleRPC([]byte(`{"jsonrpc":"2.0","method":"route","params":{"prefix_hashes":[]}}`)); len(reply) != 0 {
		t.Fatal("notification received a response")
	}
	r, err := n.Route(nil, nil)
	check(t, err)
	check(t, n.Complete(r.Ticket, false))

	short := newNode(t, cluster.Config{ID: "b", SlotsPerWorker: 1, LeaseTTL: time.Nanosecond})
	first, err := short.Route(nil, nil)
	check(t, err)
	// The timer can only fire after the lease deadline. No scheduling bound
	// is assumed for reclamation.
	<-time.After(time.Nanosecond)
	second, err := short.Route(nil, nil)
	check(t, err)
	if first.Ticket == second.Ticket || short.Complete(first.Ticket, true) == nil {
		t.Fatal("expired reservation remained active")
	}
}
