package repobridge

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	ecs "github.com/itsHabib/causal-slab/sdk/go"
)

func check(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

func newSlab(t *testing.T) *ecs.Slab {
	t.Helper()
	s, err := ecs.NewSlab(8192, 64, "")
	check(t, err)
	return s
}

func claim(t *testing.T, s *ecs.Slab, name string, ids ...string) {
	t.Helper()
	refs := make([]ecs.Revision, len(ids))
	for i, id := range ids {
		refs[i], _ = s.CurrentRevision(id)
	}
	_, err := s.DeriveClaim(name, name, refs...)
	check(t, err)
}

func TestSharedScenario(t *testing.T) {
	var scenario struct {
		Steps []struct {
			Claim     string
			DependsOn []string `json:"depends_on"`
			Files     map[string]*string
			Symbols   map[string]map[string]string
			Test      *TestReceipt
			Expected  Report
		}
		Facts map[string]string
	}
	data, err := os.ReadFile("testdata/parity.json")
	check(t, err)
	check(t, json.Unmarshal(data, &scenario))
	s := newSlab(t)
	for i, step := range scenario.Steps {
		var result Report
		switch {
		case step.Claim != "":
			claim(t, s, step.Claim, step.DependsOn...)
			continue
		case step.Test != nil:
			result, err = RecordTest(s, *step.Test)
		default:
			files := map[string][]byte{}
			for path, value := range step.Files {
				if value == nil {
					files[path] = nil
				} else {
					files[path] = []byte(*value)
				}
			}
			symbols := Symbols{}
			for path, members := range step.Symbols {
				symbols[path] = map[string][]byte{}
				for name, value := range members {
					symbols[path][name] = []byte(value)
				}
			}
			result, err = SyncFiles(s, files, Options{Symbols: symbols})
		}
		check(t, err)
		if !reflect.DeepEqual(result, step.Expected) {
			t.Fatalf("step %d: got %+v, want %+v", i, result, step.Expected)
		}
	}
	facts, claims, locks, ruled := s.SnapshotWithRuledOut()
	got := map[string]string{}
	for _, f := range facts {
		got[f.ID] = f.Content
	}
	if !reflect.DeepEqual(got, scenario.Facts) {
		t.Errorf("facts: %v", got)
	}
	for _, c := range claims {
		if (c.ID == "sibling") != (c.Status == ecs.ClaimValid) {
			t.Errorf("unexpected status: %+v", c)
		}
	}
	if len(locks) != 1 || locks[0].ID != "inv:count" || locks[0].PredicateDesc != "Preserve the input count" {
		t.Errorf("locks: %v", locks)
	}
	want := ecs.RuledOut{ID: "hyp:equal", Rev: 1, Description: "The counts match", FalsifyingTrace: "assert 2 == 3",
		EvidenceRefs: []ecs.Revision{{ID: "test:suite/a%20%5B2%5D", Rev: 1}}}
	if len(ruled) != 1 || !reflect.DeepEqual(ruled[0], want) {
		t.Errorf("negative memory: %v", ruled)
	}
}

func TestFileScope(t *testing.T) {
	s := newSlab(t)
	_, err := s.ObserveFact("file:manual", "outside bridge")
	check(t, err)
	sync := func(files map[string][]byte, opts Options, want ...ecs.Revision) {
		t.Helper()
		r, err := SyncFiles(s, files, opts)
		check(t, err)
		if !slices.Equal(r.Changed, want) {
			t.Fatalf("got %+v, want %+v", r.Changed, want)
		}
	}
	a, b, f, g := "repo:file:a", "repo:file:b", "repo:symbol:a#f", "repo:symbol:b#g"
	sync(map[string][]byte{"a": {}, "b": {0xff}},
		Options{Symbols: Symbols{"a": {"f": []byte("v")}, "b": {"g": []byte("v")}}},
		ecs.Revision{ID: a, Rev: 1}, ecs.Revision{ID: b, Rev: 1}, ecs.Revision{ID: f, Rev: 1}, ecs.Revision{ID: g, Rev: 1})
	sync(map[string][]byte{"unknown": nil}, Options{})
	sync(map[string][]byte{"a": {}}, Options{Symbols: Symbols{"a": {}}}, ecs.Revision{ID: f, Rev: 2})
	claim(t, s, "based-on-g", g)
	sync(map[string][]byte{"a": {}}, Options{Snapshot: true}, ecs.Revision{ID: b, Rev: 2}, ecs.Revision{ID: g, Rev: 2})
	sync(map[string][]byte{"b": nil}, Options{})
	sync(map[string][]byte{"b": {0xff}}, Options{Symbols: Symbols{"b": {"g": []byte("v")}}},
		ecs.Revision{ID: b, Rev: 3}, ecs.Revision{ID: g, Rev: 3})
	sync(map[string][]byte{"b": {0}}, Options{}, ecs.Revision{ID: b, Rev: 4}, ecs.Revision{ID: g, Rev: 4})
	if ref, _ := s.CurrentRevision("file:manual"); ref.Rev != 1 {
		t.Fatal("unrelated data changed")
	}
	if !slices.Equal(s.StaleCone(), []string{"based-on-g"}) {
		t.Fatal("recreation silently revived claim")
	}
}

func TestBoundariesAndRollback(t *testing.T) {
	s := newSlab(t)
	for _, path := range []string{"", "/etc", "a//b", "a/./b", "a/../b", "C:/tmp", "a\\b", "a\nb", "a\x00b"} {
		if _, err := SyncFiles(s, map[string][]byte{"safe": {}, path: {}}, Options{}); err == nil {
			t.Errorf("accepted %q", path)
		}
	}
	if _, err := SyncFiles(s, map[string][]byte{"safe": {}}, Options{Symbols: Symbols{"other": {}}}); err == nil {
		t.Fatal("accepted out-of-scope symbols")
	}
	check(t, s.PinInvariant("repo:file:z", "conflicting kind"))
	if _, err := SyncFiles(s, map[string][]byte{"a": {}, "z": {}}, Options{}); err == nil {
		t.Fatal("accepted kind clash")
	}
	ignored := map[string][]byte{}
	for _, path := range []string{".git/config", "sub/.GIT/HEAD", "logs.db-shm", "store.sqlite3-journal", "a.tmp",
		"state.sqlite-wal", "tmp/copy", "x~", "sub/._copy", ".DS_Store"} {
		ignored[path] = []byte("ignored")
	}
	r, err := SyncFiles(s, ignored, Options{})
	check(t, err)
	if facts, _, _ := s.Snapshot(); len(facts) != 0 || len(r.Changed) != 0 {
		t.Fatalf("partial or ignored facts: %v", facts)
	}
	filter, err := fileFilter("repo", filepath.Join("repo", "state"))
	check(t, err)
	for _, path := range []string{"state", "state-wal", "state-shm", "state-journal"} {
		if ok, err := filter(path); ok || err != nil {
			t.Errorf("store file %q was not skipped: %v", path, err)
		}
	}
}

func TestExplicitReceipt(t *testing.T) {
	// A real test runs in the caller. Only its receipt goes to the SDK.
	out, err := exec.Command("python3", "-I", "-B", "-c", "assert 2 == 3, 'count mismatch'").CombinedOutput()
	if err == nil || !strings.Contains(string(out), "count mismatch") {
		t.Fatalf("expected failure: %v %s", err, out)
	}
	trace := strings.TrimSpace(string(out))
	s := newSlab(t)
	r := TestReceipt{Name: "counts", Trace: trace}
	record := func(want ...ecs.Revision) {
		t.Helper()
		report, err := RecordTest(s, r)
		check(t, err)
		if !slices.Equal(report.Changed, want) {
			t.Fatalf("got %v, want %v", report.Changed, want)
		}
	}
	record(ecs.Revision{ID: "test:counts", Rev: 1})
	facts, _, _, ledger := s.SnapshotWithRuledOut()
	if len(ledger) != 0 || facts[0].Content != fmt.Sprintf("failed sha256:%x", sha256.Sum256([]byte(trace))) {
		t.Fatal("generic failure inferred a cause or exposed raw trace")
	}
	r.HypothesisID, r.Description = "hyp:count", "Counts match"
	r.Invariants = map[string]string{"inv:count": "Keep duplicates"}
	record(ecs.Revision{ID: "hyp:count", Rev: 1}, ecs.Revision{ID: "inv:count", Rev: 1})
	record()
	claim(t, s, "policy", "inv:count")
	r.Passed = true
	r.Invariants["inv:count"] = "Drop duplicates"
	record(ecs.Revision{ID: "inv:count", Rev: 2}, ecs.Revision{ID: "test:counts", Rev: 2})
	if !slices.Equal(s.StaleCone(), []string{"policy"}) {
		t.Fatal("claim stayed fresh after changing its invariant")
	}
	r.Passed = false
	record(ecs.Revision{ID: "hyp:count", Rev: 2}, ecs.Revision{ID: "test:counts", Rev: 3})
	_, _, _, ledger = s.SnapshotWithRuledOut()
	if len(ledger) != 1 || ledger[0].FalsifyingTrace != trace || ledger[0].EvidenceRefs[0].Rev != 3 {
		t.Fatal(ledger)
	}
}

func TestBadReceipt(t *testing.T) {
	s := newSlab(t)
	_, err := s.ObserveFact("taken", "other observation")
	check(t, err)
	for _, bad := range []TestReceipt{{Trace: " "}, {Trace: "x", Description: "no ID"}, {Trace: "x", HypothesisID: "taken"},
		{Trace: "x", HypothesisID: "test:check"}, {Trace: "x", HypothesisID: "x@r1"}} {
		bad.Name = "check"
		bad.Invariants = map[string]string{"inv:a": "preserve A"}
		if _, err := RecordTest(s, bad); err == nil {
			t.Fatalf("accepted %+v", bad)
		}
	}
	facts, _, locks, _ := s.SnapshotWithRuledOut()
	if len(facts) != 1 || facts[0].ID != "taken" || len(locks) != 0 {
		t.Fatalf("partial receipt: %v %v", facts, locks)
	}
}
