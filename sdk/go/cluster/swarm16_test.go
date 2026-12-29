package cluster

import (
	"encoding/json"
	"fmt"
	"math/bits"
	"slices"
	"sync"
	"testing"
	"time"

	ecs "github.com/itsHabib/causal-slab/sdk/go"
)

// Each layer occupies one packed word. Node i depends on i and its next
// neighbor within an eight-probe service. Thus each action needs four facts,
// giving us a direct oracle independent of the DAG's invalidation algorithm.
func swarmNeighbor(i, offset int) int { return i/8*8 + (i+offset)%8 }

func swarmGraph(t *testing.T) (*ecs.PackedDAG, []string) {
	t.Helper()
	nodes := make([]ecs.DerivedClaimNode, 256)
	facts := make([]string, 64)
	for i := range nodes {
		switch {
		case i < 64:
			facts[i] = fmt.Sprintf("fact:%03d", i)
			nodes[i].ID = facts[i]
			continue
		case i < 192:
			nodes[i].ID = fmt.Sprintf("claim:%03d", i-64)
		default:
			nodes[i].ID = fmt.Sprintf("action:%03d", i-192)
		}
		for offset := range 2 {
			parent := nodes[swarmNeighbor(i-64, offset)]
			nodes[i].Requires = append(nodes[i].Requires, ecs.Revision{ID: parent.ID, Rev: 1})
		}
	}
	dag, err := ecs.NewPackedDAG(nodes)
	if err != nil {
		t.Fatal(err)
	}
	return dag, facts
}

type swarmPins [4][64][4]uint64 // layer, slot, upstream revision

func (p *swarmPins) refresh(dirty [4]uint64) int {
	count := 0
	for layer := 1; layer < 4; layer++ {
		for mask := dirty[layer]; mask != 0; mask &= mask - 1 {
			i := bits.TrailingZeros64(mask)
			// The neighboring parent adds just one new fact to the union.
			p[layer][i] = p[layer-1][i]
			p[layer][i][layer] = p[layer-1][swarmNeighbor(i, 1)][layer-1]
			count++
		}
	}
	return count
}

func runSwarm16(t *testing.T, mode string, dag *ecs.PackedDAG, facts []string) int {
	t.Helper()
	n, err := NewNode(Config{ID: "swarm"})
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := n.Close(); err != nil {
			t.Error(err)
		}
	}()
	type result struct {
		Clock Vector
		State State
	}
	// A worker must still reach both barriers if the protocol breaks.
	call := func(method string, params any, wantCode int) result {
		raw, err := json.Marshal(map[string]any{"jsonrpc": "2.0", "id": 1, "method": method, "params": params})
		if err != nil {
			t.Error(err)
			return result{}
		}
		var reply struct {
			ID     int
			Result result
			Error  *RPCError
		}
		if err := json.Unmarshal(n.HandleRPC(raw), &reply); err != nil {
			t.Error(err)
		}
		code := 0
		if reply.Error != nil {
			code = reply.Error.Code
		}
		if reply.ID != 1 || code != wantCode {
			t.Errorf("%s: id=%d error=%v, want code %d", method, reply.ID, reply.Error, wantCode)
		}
		return reply.Result
	}

	var initial swarmPins
	for i, id := range facts {
		clock, err := n.Observe(id, "ready")
		if err != nil {
			t.Fatal(err)
		}
		initial[0][i][0] = clock[n.id]
	}
	all := [4]uint64{0, ^uint64(0), ^uint64(0), ^uint64(0)}
	initial.refresh(all)

	// Four workers race per probe, with four distinct probes per round.
	// Freeze writes during reads so every mode sees the same changed keys
	// regardless of the winning writer, and actions share a stable snapshot.
	const workers, rounds = 16, 16
	var written, read [rounds]sync.WaitGroup
	for round := range rounds {
		written[round].Add(workers)
		read[round].Add(workers)
	}
	var fences [workers]Vector
	var stats [workers]struct{ recomputed, stale, retries, prevented int }
	local, rpc := make([]time.Duration, workers*rounds), make([]time.Duration, workers*rounds)
	var wg sync.WaitGroup
	wg.Add(workers)
	for worker := range workers {
		go func() {
			defer wg.Done()
			pins, s := initial, &stats[worker]
			peer := (worker + 1) % workers
			fix := fmt.Sprintf("fix:%d", peer)
			call("rule_out", map[string]string{"id": fmt.Sprintf("fix:%d", worker), "falsifying_trace": "probe failed"}, 0)
			for round := range rounds {
				target := facts[round+(worker%4)*16]
				fences[worker] = call("observe", map[string]string{"id": target, "content": fmt.Sprint(worker)}, 0).Clock
				written[round].Done()
				written[round].Wait()

				sample := round*workers + worker
				start := time.Now()
				state := call("state", map[string]Vector{"min_clock": fences[peer]}, 0).State
				rpc[sample] = time.Since(start)
				// All competing writes have unique values. Even overwritten
				// observations must advance the writer's clock.
				wantClock := uint64(len(facts) + workers + (round+1)*workers)
				if state.Clock[n.id] != wantClock || len(state.Records) != len(facts)+workers {
					t.Errorf("round %d: clock %v, records %d", round, state.Clock, len(state.Records))
				}
				if !state.Clock.Covers(fences[peer]) || !state.Records[fix].RuledOut() {
					t.Errorf("worker %d missed peer %d's update", worker, peer)
				}
				start = time.Now()
				var dirty [4]uint64
				for i, id := range facts {
					rev := state.Records[id].Revision
					if pins[0][i][0] == rev {
						continue
					}
					pins[0][i][0] = rev
					switch mode {
					case "full_reverify":
						dirty = all
					case "causal_slab":
						for j, word := range dag.Descendants(id) {
							dirty[j] |= word
						}
					}
				}
				s.recomputed += pins.refresh(dirty)
				for i, action := range pins[3] {
					for offset, rev := range action {
						if rev != state.Records[facts[swarmNeighbor(i, offset)]].Revision {
							s.stale++
							break
						}
					}
				}
				local[sample] = time.Since(start)
				if mode != "naive" && state.Records[fix].RuledOut() {
					s.prevented++
				} else {
					call("observe", map[string]string{"id": fix, "content": "retry"}, -32002)
					s.retries++
				}
				read[round].Done()
				read[round].Wait()
			}
		}()
	}
	wg.Wait()

	var recomputed, stale, retries, prevented int
	for _, s := range stats {
		recomputed += s.recomputed
		stale += s.stale
		retries += s.retries
		prevented += s.prevented
	}
	slices.Sort(local)
	slices.Sort(rpc)
	p99 := (len(local)*99+99)/100 - 1
	t.Logf("%s: stale=%d retries=%d prevented=%d recomputed=%d p99 fenced state RPC=%v p99 local sweep + 64 actions=%v",
		mode, stale, retries, prevented, recomputed, rpc[p99], local[p99])
	if mode == "naive" {
		if stale == 0 || retries != workers*rounds || recomputed != 0 {
			t.Error("expected stale queued actions and rejected retries without preventive refresh")
		}
	} else if stale != 0 || retries != 0 || prevented != workers*rounds {
		t.Errorf("%s failed to guard actions or prevent failed fixes", mode)
	}
	if mode == "full_reverify" && recomputed != workers*rounds*192 {
		t.Error("expected a full refresh after every changed snapshot")
	}
	if mode == "causal_slab" && local[p99] >= 2*time.Millisecond {
		t.Errorf("local invalidation and action verification p99 %v exceeded budget", local[p99])
	}
	return recomputed
}

func TestSwarm16(t *testing.T) {
	dag, facts := swarmGraph(t)
	runSwarm16(t, "naive", dag, facts)
	full := runSwarm16(t, "full_reverify", dag, facts)
	causal := runSwarm16(t, "causal_slab", dag, facts)
	saved := 100 * float64(full-causal) / float64(full)
	t.Logf("saved %.2f%% of full recomputations", saved)
	if saved < 70 {
		t.Errorf("expected at least 70%% savings, got %.2f%%", saved)
	}
}
