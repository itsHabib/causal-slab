//go:build cgo

package ecs

import (
	"encoding/json"
	"errors"
	"fmt"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func foreignSnapshot() string {
	return fmt.Sprintf(`{"version":1,"session":"root","revision":1,"budget_tokens":4096,
		"page_size":16,"cache_salt":"shared","tokenizer":"code-v1","custom":{"v":100},
		"facts":[{"id":"source","content":"one","rev":1,"source_hash":%q,
			"tags":["tag"],"lod_slices":[{"level":0,"content":"one"}]}],
		"invariants":[],
		"hypotheses":[
			{"id":"guess","rev":1,"status":"OPEN","description":"possible","falsifying_trace":null,"evidence_refs":[["source",1]]},
			{"id":"confirmed","rev":2,"status":"CONFIRMED","description":"known","falsifying_trace":null,"evidence_refs":[]}
		],
		"claims":[
			{"id":"child","rev":1,"claim":"child","requires":[["parent",1]],"status":"VALID"},
			{"id":"parent","rev":1,"claim":"parent","requires":[["guess",1],["source",1]],"status":"VALID"}
		],
		"runtime":{"sdk":"python","last_hashes":["ignored"],"snapshot":"obsolete"}}`, digest("one"))
}

func TestStoreForeignRuntimeAndMetadata(t *testing.T) {
	path := filepath.Join(t.TempDir(), "interop.db")
	s := testStore(t, path)
	j := s.store.db.(*sqliteJournal)
	raw := foreignSnapshot()
	checkStore(t, j.insert(1, raw, digest(raw)))
	checkStore(t, s.Refresh())
	if _, err := s.ObserveFact("guess", "new kind"); err == nil {
		t.Fatal("hypothesis id reused as a fact")
	}
	plan, err := s.Pack("query")
	checkStore(t, err)
	if plan.KV.ReusedVRAMBlocks != 0 || strings.Contains(plan.Prompt, "obsolete") || plan.KV.BlockSize != 16 || s.planner.RootHash() != digest("ecs-kv-rootshared") {
		t.Fatal("foreign prompt reported as reusable or config lost")
	}
	_, written, err := j.latest()
	checkStore(t, err)
	for _, fragment := range []string{`"custom":{"v":100}`, `"lod_slices":[`, `"tags":["tag"]`, `"falsifying_trace":null`, `"status":"CONFIRMED"`, `"status":"OPEN"`} {
		if !strings.Contains(written, fragment) {
			t.Fatal("lost foreign field", fragment)
		}
	}
	checkStore(t, s.RuleOut("guess", "", "counterexample"))
	r := testStore(t, path)
	if !slices.Equal(r.StaleCone(), []string{"parent", "child"}) {
		t.Fatal("hypothesis change did not propagate", r.StaleCone())
	}
	_, _, _, ledger := r.SnapshotWithRuledOut()
	if len(ledger) != 1 || ledger[0].Rev != 2 || ledger[0].Description != "possible" || !slices.Equal(ledger[0].EvidenceRefs, []Revision{{"source", 1}}) {
		t.Fatal(ledger)
	}
	if _, err := r.ObserveFact("source", "two"); err != nil {
		t.Fatal(err)
	}
	_, written, err = j.latest()
	checkStore(t, err)
	if strings.Contains(written, "lod_slices") || !strings.Contains(written, `"tags":["tag"]`) {
		t.Fatal("stale summary retained or tags dropped")
	}
}

func TestStoreRejectsCorruptHead(t *testing.T) {
	path := filepath.Join(t.TempDir(), "broken.db")
	s := testStore(t, path)
	_, err := s.ObserveFact("safe", "one")
	checkStore(t, err)
	other := testStore(t, path)
	j := s.store.db.(*sqliteJournal)
	checkStore(t, j.insert(2, foreignSnapshot(), "bad digest"))
	if err := other.Refresh(); !errors.Is(err, ErrStoreCorrupt) {
		t.Fatal(err)
	}
	if _, err := other.ObserveFact("safe", "two"); !errors.Is(err, ErrStoreCorrupt) {
		t.Fatal(err)
	}
	if ref, ok := other.CurrentRevision("safe"); !ok || ref.Rev != 1 || other.StoreRevision() != 1 {
		t.Fatal("corruption changed live graph")
	}
	if _, err := Open(path); !errors.Is(err, ErrStoreCorrupt) {
		t.Fatal("opened a corrupt journal", err)
	}
}

func TestStoreRejectsInvalidSnapshot(t *testing.T) {
	base := foreignSnapshot()
	rewrite := func(from, to string) string { return strings.Replace(base, from, to, 1) }
	for name, data := range map[string]string{
		"duplicate key":     rewrite(`"revision":1`, `"revision":2,"revision":1`),
		"bad hash":          rewrite(digest("one"), digest("two")),
		"duplicate id":      rewrite(`"id":"confirmed"`, `"id":"source"`),
		"missing field":     rewrite(`"evidence_refs":[]`, `"missing":[]`),
		"empty graph field": rewrite(`"invariants":[]`, `"invariants":null`),
		"future pin":        rewrite(`["parent",1]`, `["parent",2]`),
		"cycle":             rewrite(`["guess",1]`, `["child",1]`),
		"stale parent":      rewrite(`"claim":"parent","requires":[["guess",1],["source",1]],"status":"VALID"`, `"claim":"parent","requires":[["guess",1],["source",1]],"status":"STALE"`),
		"invalid status":    rewrite("CONFIRMED", "MAYBE"),
		"wrong revision":    rewrite(`"revision":1`, `"revision":2`),
		"wrong tokenizer":   rewrite("code-v1", "other"),
		"wrong session":     rewrite("root", "other"),
		"malformed runtime": rewrite("python", "go"),
	} {
		t.Run(name, func(t *testing.T) {
			if data == base || !json.Valid([]byte(data)) {
				t.Fatal("invalid fixture")
			}
			if _, _, err := decodeSnapshot(data, 1, StoreOptions{SessionID: "root"}); err == nil {
				t.Fatal("accepted malformed snapshot")
			}
		})
	}
}
