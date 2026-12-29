package cluster

import (
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"strings"
	"sync"
	"testing"
)

func epochNode(t *testing.T, c Config) *Node {
	t.Helper()
	n, err := NewNode(c)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := n.Close(); err != nil {
			t.Error(err)
		}
	})
	return n
}

func mustWrite(t *testing.T, n *Node, c change, guard *Observation) Receipt {
	t.Helper()
	result, err := n.epochs.write(c, guard, nil)
	if err != nil {
		t.Fatal(err)
	}
	return result
}

func mustRead(t *testing.T, n *Node, id string) Observation {
	t.Helper()
	result, err := n.epochs.observe([]string{id})
	if err != nil {
		t.Fatal(err)
	}
	return result[0]
}

func diamond(t *testing.T, n *Node) {
	t.Helper()
	for _, op := range []change{
		{kind: register, id: "source"},
		{kind: register, id: "left", parents: []string{"source"}},
		{kind: register, id: "right", parents: []string{"source"}},
		{kind: register, id: "test", parents: []string{"left"}},
		{kind: register, id: "separate"},
		{kind: link, id: "test", value: "right"},
	} {
		mustWrite(t, n, op, nil)
	}
}

func TestEpochGraphExactFence(t *testing.T) {
	n := epochNode(t, Config{ID: "graph"})
	diamond(t, n)
	old := mustRead(t, n, "test")
	if old.CausalEpoch != 2 || !maps.Equal(old.Inputs, map[string]uint64{"left": 1, "right": 1}) {
		t.Fatal(old)
	}
	for _, op := range []change{
		{kind: link, id: "source", value: "test"},
		{kind: link, id: "test", value: "test"},
		{kind: register, id: "other", parents: []string{"unknown"}},
		{kind: register, id: "other", parents: []string{"left", "left"}},
		{kind: register, id: "test", parents: []string{"left"}},
		{kind: commit, id: "test", value: strings.Repeat("x", maxValue+1)},
	} {
		if _, err := n.epochs.write(op, nil, nil); err == nil {
			t.Fatalf("accepted %v", op)
		}
	}
	mustWrite(t, n, change{kind: link, id: "test", value: "right"}, nil)
	mustWrite(t, n, change{kind: register, id: "test", parents: []string{"left", "right"}}, nil)
	if n.epochs.info().ServerInstanceEpoch != 6 {
		t.Fatal("no-op moved frontier")
	}
	for _, alter := range []func(*Observation){
		func(o *Observation) { o.BootGen++ }, func(o *Observation) { o.InstanceID = "different" },
		func(o *Observation) { o.CausalEpoch++ }, func(o *Observation) { delete(o.Inputs, "left") },
		func(o *Observation) { o.Inputs["left"]++ }, func(o *Observation) { o.Inputs["unknown"] = 1 },
	} {
		o := mustRead(t, n, "test")
		alter(&o)
		if _, err := n.epochs.write(change{kind: commit, id: "test", value: "bad"}, &o, nil); !errors.Is(err, errStale) {
			t.Fatal(o, err)
		}
	}
	separate := mustRead(t, n, "separate")
	source := mustRead(t, n, "source")
	mustWrite(t, n, change{kind: invalidate, id: "source"}, &source)
	if got := mustRead(t, n, "test"); got.CausalEpoch != old.CausalEpoch+1 || got.Inputs["left"] != 2 || got.Inputs["right"] != 2 {
		t.Fatal("diamond was missed or bumped twice", got)
	}
	if _, err := n.epochs.write(change{kind: commit, id: "test"}, &old, nil); !errors.Is(err, errStale) {
		t.Fatal(err)
	}
	mustWrite(t, n, change{kind: commit, id: "separate", value: "unchanged"}, &separate)
	if got := mustRead(t, n, "separate"); !got.Fresh || got.Commits != 1 || got.Value != "unchanged" {
		t.Fatal(got)
	}
	if _, err := n.epochs.observe([]string{"source", "missing"}); err == nil {
		t.Fatal("partial batch")
	}
}

func TestEpochSameObservationSingleWinner(t *testing.T) {
	n := epochNode(t, Config{ID: "workers"})
	diamond(t, n)
	pin := mustRead(t, n, "test")
	var wg sync.WaitGroup
	results := make(chan error, 64)
	for i := range cap(results) {
		wg.Add(1)
		go func() {
			defer wg.Done()
			_, err := n.epochs.write(change{kind: commit, id: "test", value: fmt.Sprint(i)}, &pin, nil)
			results <- err
		}()
	}
	wg.Wait()
	close(results)
	winners := 0
	for err := range results {
		if err == nil {
			winners++
		} else if !errors.Is(err, errStale) {
			t.Fatal(err)
		}
	}
	if winners != 1 || mustRead(t, n, "test").Commits != 1 {
		t.Fatal(winners)
	}
}

func TestEpochFactAndGossipInvalidate(t *testing.T) {
	n := epochNode(t, Config{ID: "one"})
	peer := epochNode(t, Config{ID: "two"})
	diamond(t, n)
	pin := mustRead(t, n, "test")
	mustWrite(t, n, change{kind: commit, id: "test", value: "ok"}, &pin)
	if _, err := peer.Observe("source", "version 1"); err != nil {
		t.Fatal(err)
	}
	next, err := peer.Snapshot(nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := n.Merge(next); err != nil {
		t.Fatal(err)
	}
	if _, err := n.Observe("source", "version 1"); err != nil {
		t.Fatal(err)
	}
	if got := mustRead(t, n, "test"); got.Fresh || got.Value != "" || got.Commits != 1 || got.CausalEpoch != pin.CausalEpoch+2 {
		t.Fatal(got)
	}
	if _, err := n.RuleOut("source", "old", "counterexample"); err != nil {
		t.Fatal(err)
	}
	if got := mustRead(t, n, "test"); got.CausalEpoch != pin.CausalEpoch+3 {
		t.Fatal(got)
	}
}

// Pause after a changed fact is visible to graph readers, before the legacy
// state cache is refreshed. A router must already exclude a lagging peer.
func TestEpochRoutingUsesPublishedFactClock(t *testing.T) {
	n := epochNode(t, Config{ID: "local", Peers: []string{"peer"}})
	if err := n.MarkDown("local"); err != nil {
		t.Fatal(err)
	}
	if err := n.ReportWorker("peer", Vector{}); err != nil {
		t.Fatal(err)
	}
	mustWrite(t, n, change{kind: register, id: "source"}, nil)
	before := mustRead(t, n, "source")
	peer := epochNode(t, Config{ID: "writer"})
	if _, err := peer.Observe("source", "new"); err != nil {
		t.Fatal(err)
	}
	next, err := peer.Snapshot(nil)
	if err != nil {
		t.Fatal(err)
	}
	raw, err := json.Marshal(next)
	if err != nil {
		t.Fatal(err)
	}
	if _, err = n.epochs.write(change{kind: factState, value: string(raw)}, nil, &next); err != nil {
		t.Fatal(err)
	}
	if mustRead(t, n, "source").CausalEpoch != before.CausalEpoch+1 {
		t.Fatal("fact change not published")
	}
	if lease, err := n.Route(nil, nil); !errors.Is(err, ErrNoWorker) {
		t.Fatalf("admitted behind the published clock: %+v, err %v", lease, err)
	}
	if err := n.ReportWorker("peer", next.Clock); err != nil {
		t.Fatal(err)
	}
	if lease, err := n.Route(nil, nil); err != nil || lease.Worker != "peer" {
		t.Fatalf("current peer not eligible: %+v, err %v", lease, err)
	}
}
