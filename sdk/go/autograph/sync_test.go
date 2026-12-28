package autograph_test

import (
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	ecs "github.com/itsHabib/causal-slab/sdk/go"
	"github.com/itsHabib/causal-slab/sdk/go/autograph"
)

func check(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

func write(t *testing.T, root, file, src string) {
	t.Helper()
	target := filepath.Join(root, file)
	check(t, os.MkdirAll(filepath.Dir(target), 0700))
	check(t, os.WriteFile(target, []byte(src), 0600))
}

func edit(t *testing.T, root, file, before, after string) {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(root, file))
	check(t, err)
	if strings.Count(string(data), before) != 1 {
		t.Fatalf("%q must occur once", before)
	}
	write(t, root, file, strings.Replace(string(data), before, after, 1))
}

func fixture(t *testing.T, name string) string {
	t.Helper()
	src := os.DirFS(filepath.Join("testdata", name))
	root := t.TempDir()
	check(t, fs.WalkDir(src, ".", func(file string, entry fs.DirEntry, err error) error {
		if err != nil || entry.IsDir() || strings.HasPrefix(entry.Name(), ".") {
			return err
		}
		data, err := fs.ReadFile(src, file)
		if err == nil {
			write(t, root, file, string(data))
		}
		return err
	}))
	return root
}

func open(t *testing.T, db string) *ecs.Slab {
	t.Helper()
	slab, err := ecs.Open(db)
	check(t, err)
	t.Cleanup(func() { check(t, slab.Close()) })
	return slab
}

func scan(t *testing.T, s *ecs.Slab, dir string) autograph.Report {
	t.Helper()
	report, err := autograph.AutographSync(s, dir)
	check(t, err)
	if !slices.Equal(s.StaleCone(), report.StaleCone) {
		t.Fatalf("reported %v, durable cone %v", report.StaleCone, s.StaleCone())
	}
	return report
}

func claim(t *testing.T, s *ecs.Slab, id string) ecs.DerivedClaimNode {
	t.Helper()
	c, ok := s.Claim(id)
	if !ok {
		t.Fatalf("missing claim %q", id)
	}
	return c
}

// These fixtures can also be run independently. The mutation affects exactly
// one rule, one caller, one test and the two statements supported by it.
func TestMutationAcrossModules(t *testing.T) {
	for _, tc := range []struct {
		name, file, before, rule, caller, test, statement, sibling string
		symbols                                                    int
	}{
		{"dispatch", "limits/rules.go", "== expected", "Complete", "gate/gate.go#Accept", "gate/gate_test.go#TestShortReply",
			"TestShortReply exercises partial replies", "TestRetry limits attempts", 6},
		{"python", "limits/rules.py", "== expected", "complete", "gate/api.py#accept", "tests/test_gate.py#TestGate.test_short_reply",
			"TestGate.test_short_reply exercises partial replies", "TestGate.test_retry limits attempts", 7},
		{"web", "rules.ts", "=== expected", "complete", "gate.mjs#accept", "test/gate.test.mjs#gate%20%3E%20short%20reply",
			"The `gate > short reply` case exercises partial replies", "See `gate > retry limit`", 6},
	} {
		t.Run(tc.name, func(t *testing.T) {
			root := fixture(t, tc.name)
			db := filepath.Join(root, ".causal-slab.db")
			s := open(t, db)
			first := scan(t, s, root)
			if first.Symbols != tc.symbols || first.Tests != 2 || len(first.Changed) != tc.symbols+3 ||
				len(first.StaleCone)+len(first.Unparsed)+len(first.Deferred) != 0 || s.StoreRevision() != 1 {
				t.Fatal("initial scan", first, s.StoreRevision())
			}
			agent, err := autograph.DeriveClaim(s, "agent:reply", tc.statement)
			check(t, err)
			if !slices.Equal(agent.Requires, []ecs.Revision{{ID: "auto:test:" + tc.test, Rev: 1}}) {
				t.Fatal("inferred test pin", agent)
			}
			_, err = autograph.DeriveClaim(s, "agent:limit", tc.sibling)
			check(t, err)
			_, before, _ := s.Snapshot()
			rev := s.StoreRevision()
			check(t, s.Close())
			edit(t, root, tc.file, tc.before, "> 0")
			s = open(t, db)
			change := scan(t, s, root)
			key := tc.file + "#" + tc.rule
			want := []string{"auto:symbol:" + key, "auto:symbol:" + tc.caller, "auto:test:" + tc.test, "agent:reply", "auto:claim:" + tc.test}
			facts := []ecs.Revision{{ID: "auto:body:" + key, Rev: 2}, {ID: "auto:file:" + tc.file, Rev: 2}}
			if !slices.Equal(change.StaleCone, want) || !slices.Equal(change.Changed, facts) || s.StoreRevision() != rev+1 {
				t.Fatalf("mutation %+v, want %v plus %v at revision %d", change, want, facts, rev+1)
			}
			for _, c := range before {
				if !slices.Contains(want, c.ID) && !reflect.DeepEqual(claim(t, s, c.ID), c) {
					t.Errorf("unrelated proof changed: %s", c.ID)
				}
			}
			check(t, s.Close())
			s = open(t, db)
			replay := scan(t, s, root)
			if len(replay.Changed) != 0 || !slices.Equal(replay.StaleCone, want) || s.StoreRevision() != rev+1 {
				t.Fatal("replay silently revalidated evidence", replay)
			}
			if _, err := autograph.DeriveClaim(s, "unsafe", tc.statement); !errors.Is(err, ecs.ErrStaleRevision) {
				t.Fatalf("accepted stale evidence: %v", err)
			}
			inv, err := autograph.Scan(root)
			check(t, err)
			rebuilt, err := autograph.Rebuild(s, inv)
			check(t, err)
			if !slices.Equal(rebuilt.StaleCone, []string{"agent:reply"}) {
				t.Fatal("rebuilding static links certified an agent assertion", rebuilt)
			}
		})
	}
}

func memory(t *testing.T) *ecs.Slab {
	t.Helper()
	s, err := ecs.NewSlab(8192, 64, "")
	check(t, err)
	return s
}

func TestRecursiveGroupDeletionAndDeferredEvidence(t *testing.T) {
	root := t.TempDir()
	s := memory(t)
	write(t, root, "x.go", `package x
func even(n int) bool { return n == 0 || odd(n-1) }
func odd(n int) bool { return n != 0 && even(n-1) }
func Max() int { return 100 }
`)
	write(t, root, "x_test.go", `package x
import "testing"
func TestParity(t *testing.T) { if odd(2) { t.Fatal() } }
`)
	scan(t, s, root)
	edit(t, root, "x.go", "n == 0", "n <= 0")
	write(t, root, "more.go", "package x\nfunc Check(n int) bool { return even(n) }")
	report := scan(t, s, root)
	want := []string{"auto:symbol:x.go#even", "auto:symbol:x.go#odd", "auto:test:x_test.go#TestParity", "auto:claim:x_test.go#TestParity"}
	if !slices.Equal(report.StaleCone, want) || !slices.Equal(report.Deferred, []string{"auto:symbol:more.go#Check"}) {
		t.Fatal("recursive group", report)
	}
	if _, ok := s.Claim(report.Deferred[0]); ok {
		t.Fatal("a new claim was certified using stale evidence")
	}
	inv, err := autograph.Scan(root)
	check(t, err)
	report, err = autograph.Rebuild(s, inv)
	check(t, err)
	if len(report.StaleCone)+len(report.Deferred) != 0 {
		t.Fatal("explicit rebuild", report)
	}
	check(t, os.Remove(filepath.Join(root, "more.go")))
	if r := scan(t, s, root); !slices.Equal(r.StaleCone, []string{"auto:symbol:more.go#Check"}) || len(r.Changed) != 2 {
		t.Fatal("deleted symbol", r)
	}
	if _, err := autograph.DeriveClaim(s, "gone", "Check still exists"); err == nil {
		t.Fatal("a claim used a retired declaration")
	}
}

func TestImportRebindAndNewDependencyAfterRebuild(t *testing.T) {
	root := t.TempDir()
	s := memory(t)
	write(t, root, "go.mod", "module example.org/check\n")
	for _, dir := range []string{"first", "second"} {
		write(t, root, dir+"/value.go", "package value\nfunc Read() int { return 1 }")
	}
	write(t, root, "src/query.go", `package query
import metric "example.org/check/first"
func Value() int { return metric.Read() }
func Other() int { return 42 }
`)
	scan(t, s, root)
	if _, err := autograph.DeriveClaim(s, "ambiguous", "Read picked a number"); err == nil {
		t.Fatal("ambiguous source accepted")
	}
	_, err := autograph.DeriveClaim(s, "which", "Use `first/value.go#Read`")
	check(t, err)
	edit(t, root, "src/query.go", "check/first", "check/second")
	if r := scan(t, s, root); !slices.Equal(r.StaleCone, []string{"auto:symbol:src/query.go#Value"}) {
		t.Fatal("import-only change", r)
	}
	inv, err := autograph.Scan(root)
	check(t, err)
	_, err = autograph.Rebuild(s, inv)
	check(t, err)
	edit(t, root, "first/value.go", "return 1", "return 2")
	if r := scan(t, s, root); !slices.Equal(r.StaleCone, []string{"auto:symbol:first/value.go#Read", "which"}) {
		t.Fatal("old import still pins caller", r)
	}
	edit(t, root, "second/value.go", "return 1", "return 3")
	scan(t, s, root)
	if claim(t, s, "auto:symbol:src/query.go#Value").Status != ecs.ClaimStale {
		t.Fatal("retargeted import lost")
	}
}

func TestRejectedScansDoNotLeakPartialWrites(t *testing.T) {
	root := t.TempDir()
	write(t, root, "x.go", "package x\nfunc Work() {}")
	s := memory(t)
	_, err := s.ObserveFact("auto:symbol:x.go#Work", "reserved")
	check(t, err)
	if _, err := autograph.AutographSync(s, root); err == nil {
		t.Fatal("expected graph kind conflict")
	}
	facts, claims, _ := s.Snapshot()
	if len(facts) != 1 || len(claims) != 0 {
		t.Fatal("partial observation", facts, claims)
	}
	inv, err := autograph.Scan(root)
	check(t, err)
	inv.Unparsed = []string{"x.go"}
	if _, err = autograph.Sync(memory(t), inv); err == nil {
		t.Fatal("accepted symbol from unparsed file")
	}
	inv.Unparsed = nil
	sym := inv.Symbols["auto:symbol:x.go#Work"]
	sym.Calls = []string{"missing"}
	inv.Symbols["auto:symbol:x.go#Work"] = sym
	if _, err = autograph.Sync(memory(t), inv); err == nil {
		t.Fatal("accepted dangling call")
	}
}
