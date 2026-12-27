package ecs_test

import (
	"encoding/json"
	"errors"
	"fmt"
	"math/rand"
	"reflect"
	"slices"
	"testing"

	ecs "github.com/itsHabib/causal-slab/sdk/go"
)

func coreOK(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

func graphFact(t *testing.T, g *ecs.EpistemicGraph, id, content string) ecs.FactNode {
	t.Helper()
	f, err := g.ObserveFact(id, content)
	coreOK(t, err)
	return f
}

func graphClaim(t *testing.T, g *ecs.EpistemicGraph, id string, refs ...ecs.Revision) ecs.DerivedClaimNode {
	t.Helper()
	c, err := g.DeriveClaim(id, "statement "+id, refs...)
	coreOK(t, err)
	return c
}

// Use an independent forward pass over the generation order, without reverse
// edges or bitsets. Depth is the longest path from the one mutated fact.
func TestStaleConeSeededDAGs(t *testing.T) {
	const seed = 2026122701
	rng := rand.New(rand.NewSource(seed))
	for n := 1; n <= 128; n++ {
		g := ecs.NewEpistemicGraph()
		nodes := []ecs.Revision{graphFact(t, g, "source", "before").Ref()}
		depth := map[string]int{"source": 0}
		if n >= 2 {
			nodes = append(nodes, graphFact(t, g, "other", "stable").Ref())
		}
		want := [][]string{}
		for len(nodes) < n {
			id := fmt.Sprintf("c%03d", n-len(nodes))
			refs := make([]ecs.Revision, 1+rng.Intn(min(4, len(nodes))))
			d := -1
			for i, j := range rng.Perm(len(nodes))[:len(refs)] {
				refs[i] = nodes[j]
				if parent, ok := depth[refs[i].ID]; ok {
					d = max(d, parent+1)
				}
			}
			c := graphClaim(t, g, id, refs...)
			nodes = append(nodes, c.Ref())
			if d > 0 {
				depth[id] = d
				for len(want) < d {
					want = append(want, nil)
				}
				want[d-1] = append(want[d-1], id)
			}
		}
		if len(g.StaleCone()) != 0 {
			t.Fatalf("n=%d fresh graph contains stale claims", n)
		}
		var flat []string
		for _, wave := range want {
			slices.Sort(wave)
			flat = append(flat, wave...)
		}
		graphFact(t, g, "source", "after")
		if got := g.SpeculativeWaves(); !reflect.DeepEqual(got, want) {
			t.Fatalf("seed=%d n=%d waves=%v, want %v", seed, n, got, want)
		}
		if got := g.StaleCone(); !slices.Equal(got, flat) {
			t.Fatalf("seed=%d n=%d stale=%v, want %v", seed, n, got, flat)
		}
		_, claims, _ := g.Snapshot()
		// The snapshot's ID order is reverse topological. The packed index
		// must preserve the supplied order when producing a wire mask.
		dag, err := ecs.NewPackedDAG(claims)
		coreOK(t, err)
		mask := dag.Descendants("source")
		for i, c := range claims {
			bit := mask[i/64]&(uint64(1)<<(i%64)) != 0
			if bit != (depth[c.ID] > 0) || bit != (c.Status == ecs.ClaimStale) {
				t.Fatalf("n=%d claim=%s status=%s depth=%d bit=%t", n, c.ID, c.Status, depth[c.ID], bit)
			}
		}
	}
}

func TestPackedDAGWordBoundaries(t *testing.T) {
	for n := 1; n <= 256; n++ {
		g := ecs.NewEpistemicGraph()
		ref := graphFact(t, g, "root", "one").Ref()
		for i := 0; i < n; i++ {
			ref = graphClaim(t, g, fmt.Sprintf("c%03d", i), ref).Ref()
		}
		_, claims, _ := g.Snapshot()
		dag, err := ecs.NewPackedDAG(claims)
		coreOK(t, err)
		mask := dag.Descendants("root")
		if len(mask) != (n+63)/64 {
			t.Fatalf("n=%d mask length %d", n, len(mask))
		}
		for i, word := range mask {
			want := ^uint64(0) >> (64 - min(64, n-i*64))
			if word != want {
				t.Fatalf("n=%d word %d: %#x, want %#x", n, i, word, want)
			}
		}
		mask[0] = 0
		if dag.Descendants("root")[0] == 0 {
			t.Fatal("mask aliases packed graph")
		}
		graphFact(t, g, "root", "two")
		if len(g.SpeculativeWaves()) != n || len(g.StaleCone()) != n {
			t.Fatalf("lost a chain descendant at n=%d", n)
		}
	}
}

func TestRevisionPinsAndAtomicRewiring(t *testing.T) {
	var g ecs.EpistemicGraph
	a := graphFact(t, &g, "a", "one")
	b := graphFact(t, &g, "b", "other")
	first := graphClaim(t, &g, "first", a.Ref(), a.Ref())
	if len(first.Requires) != 1 {
		t.Fatal("duplicate pins not normalized")
	}
	second := graphClaim(t, &g, "second", first.Ref())
	first.Requires[0] = b.Ref()
	_, snap, _ := g.Snapshot()
	snap[0].Requires[0] = b.Ref()
	live, _ := g.Claim("first")
	if live.Requires[0] != a.Ref() {
		t.Fatal("returned dependency slice aliases live graph")
	}
	if _, err := g.DeriveClaim("first", "cycle", second.Ref()); err == nil {
		t.Fatal("cycle accepted")
	}
	if graphFact(t, &g, "a", "one") != a || len(g.StaleCone()) != 0 {
		t.Fatal("unchanged observation invalidated graph")
	}
	graphFact(t, &g, "a", "two")
	graphFact(t, &g, "a", "one")
	if got := g.StaleCone(); !slices.Equal(got, []string{"first", "second"}) {
		t.Fatalf("invalid stale cone %v", got)
	}
	for _, r := range []ecs.Revision{a.Ref(), first.Ref(), {ID: "missing", Rev: 1}} {
		if _, err := g.DeriveClaim("other", "late", r); !errors.Is(err, ecs.ErrStaleRevision) {
			t.Fatalf("bad pin %v accepted: %v", r, err)
		}
	}
	first = graphClaim(t, &g, "first", b.Ref())
	if first.Rev != 2 || !slices.Equal(g.StaleCone(), []string{"second"}) {
		t.Fatal("reverification refreshed dependent too early")
	}
	graphClaim(t, &g, "second", first.Ref())
	graphFact(t, &g, "a", "detached")
	if len(g.StaleCone()) != 0 {
		t.Fatal("replaced edge still live")
	}
	graphFact(t, &g, "b", "changed")
	if len(g.StaleCone()) != 2 {
		t.Fatal("new edge missing")
	}
}

func TestInvariantAndNegativeMemory(t *testing.T) {
	g := ecs.NewEpistemicGraph()
	coreOK(t, g.PinInvariant("rule", "one"))
	r, ok := g.CurrentRevision("rule")
	if !ok {
		t.Fatal("missing invariant")
	}
	graphClaim(t, g, "depends", r)
	coreOK(t, g.PinInvariant("rule", "two"))
	if !slices.Equal(g.StaleCone(), []string{"depends"}) {
		t.Fatal("predicate change did not invalidate claim")
	}
	if _, err := g.ObserveFact("rule", "overwrite"); err == nil {
		t.Fatal("kind collision accepted")
	}
	if err := g.RuleOut("bad", "hypothesis", " "); err == nil {
		t.Fatal("missing trace accepted")
	}
	refs := []ecs.Revision{r}
	coreOK(t, g.RuleOut("bad", "hypothesis", "counterexample", refs...))
	refs[0].Rev++
	_, _, _, ledger := g.SnapshotWithRuledOut()
	if len(ledger) != 1 || ledger[0].Rev != 1 || !slices.Equal(ledger[0].EvidenceRefs, []ecs.Revision{r}) {
		t.Fatalf("wrong initial negative-memory revision or pins: %+v", ledger)
	}
	ledger[0].EvidenceRefs[0].Rev++
	if _, err := g.DeriveClaim("revive", "late", ecs.Revision{ID: "bad", Rev: 1}); err == nil {
		t.Fatal("ruled-out dependency accepted")
	}
	coreOK(t, g.RuleOut("bad", "", "counterexample"))
	_, _, _, updated := g.SnapshotWithRuledOut()
	if updated[0].Rev != 2 || updated[0].Description != "hypothesis" || !slices.Equal(updated[0].EvidenceRefs, []ecs.Revision{r}) {
		t.Fatalf("wrong repeated falsification: %+v", updated)
	}
	if _, err := ecs.NewPackedDAG([]ecs.DerivedClaimNode{
		{ID: "a", Requires: []ecs.Revision{{ID: "b", Rev: 1}}},
		{ID: "b", Requires: []ecs.Revision{{ID: "a", Rev: 1}}},
	}); err == nil {
		t.Fatal("cyclic snapshot accepted")
	}
}

func TestRevisionWire(t *testing.T) {
	r := ecs.Revision{ID: "f", Rev: 3}
	data, err := json.Marshal(r)
	coreOK(t, err)
	if string(data) != `["f",3]` {
		t.Fatalf("wrong pin %s", data)
	}
	var got ecs.Revision
	coreOK(t, json.Unmarshal(data, &got))
	for _, bad := range []string{`null`, `["",1]`, `["f",0]`, `["f",1.5]`, `["f",1,2]`, `{"id":"f","rev":1}`} {
		if json.Unmarshal([]byte(bad), &got) == nil || got != r {
			t.Fatalf("bad wire pin %s accepted or changed target", bad)
		}
	}
}
