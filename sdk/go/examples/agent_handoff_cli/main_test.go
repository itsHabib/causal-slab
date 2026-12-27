package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	ecs "github.com/itsHabib/causal-slab/sdk/go"
	"github.com/itsHabib/causal-slab/sdk/go/repobridge"
)

// Exercise the same cold-start path from the test binary as from go run.
func TestMain(m *testing.M) {
	if len(os.Args) == 3 && os.Args[1] == "--agent2" {
		main()
		return
	}
	os.Exit(m.Run())
}

func must(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

func TestFourTurns(t *testing.T) {
	var out bytes.Buffer
	err := sdk.run("../..", &out)
	if errors.Is(err, ecs.ErrStoreUnavailable) {
		t.Skip("durable handoff requires cgo and SQLite")
	}
	must(t, err)
	lines := strings.Split(strings.TrimSpace(out.String()), "\n")
	want := [][]string{
		{"turn=1 agent=1", "core=kv.go@r1", "claims=3", "reusable_complete=0/"},
		{"turn=2 agent=1", "FAIL test:TestKVChainAndTail@r1", "ruled_out=hyp:clip-capacity", "ReusedVRAMBlocks:0"},
		{"turn=3 agent=1", "restored=kv.go@r2", "stale=[claim:implementation claim:coverage]", "valid=claim:test", "signed=handoff.json"},
		{"turn=4 agent=2", "signature=verified graph=matched", "skipped=hyp:clip-capacity retry_attempts=0", "PASS test:TestKVChainAndTail@r2", "stale=0"},
	}
	if len(lines) != len(want) {
		t.Fatal(out.String())
	}
	for i, line := range lines {
		for _, field := range append(want[i], "code-v1 tokens=", "block_size=64", "reusable_complete=", "tail_tokens=") {
			if !strings.Contains(line, field) {
				t.Fatalf("missing %q in %s", field, line)
			}
		}
		if i > 0 && strings.Contains(line, "reusable_complete=0/") {
			t.Fatalf("lost previous plan: %s", line)
		}
	}
}

func TestTheLedgerChangesWhichCandidateRuns(t *testing.T) {
	for _, tc := range []struct{ excluded, want string }{
		{"hyp:another-failure", sdk.id},
		{sdk.id, "regression"},
	} {
		c := ecs.HandoverCapsule{RuledOut: []ecs.RuledOut{{ID: tc.excluded}}}
		var called []string
		_, attempts, err := sdk.dispatch(c, func(id string) (verdict, error) {
			called = append(called, id)
			return verdict{}, nil
		})
		must(t, err)
		if !slices.Equal(called, []string{tc.want}) || attempts[tc.want] != 1 || attempts[tc.excluded] != 0 {
			t.Fatalf("excluded=%q calls=%v counts=%v", tc.excluded, called, attempts)
		}
	}
}

func TestHandoffRejectsWrongKeyOrChangedEvidence(t *testing.T) {
	s, err := ecs.NewSlab(8192, 64, "")
	must(t, err)
	repo := filepath.Join(t.TempDir(), "repo")
	original, err := sdk.stage("../..", repo)
	must(t, err)
	_, err = repobridge.SyncRepo(s, repo, nil)
	must(t, err)
	key := []byte("test-only")
	sign := func() []byte {
		c, err := s.Handover("agent-2", capsuleBudget)
		must(t, err)
		must(t, c.Sign(key, sdk.mode, "test-time"))
		data, err := json.Marshal(c)
		must(t, err)
		return data
	}
	data := sign()
	_, err = sdk.verify(s, repo, key, data)
	must(t, err)
	if _, err := sdk.verify(s, repo, []byte("wrong"), data); err == nil {
		t.Fatal("accepted wrong key")
	}
	if _, err := sdk.verify(s, repo, key, bytes.ReplaceAll(data, []byte("agent-2"), []byte("agent-3"))); err == nil {
		t.Fatal("accepted modified capsule")
	}
	must(t, s.PinInvariant("new", "changed after signing"))
	if _, err := sdk.verify(s, repo, key, data); err == nil {
		t.Fatal("accepted old graph")
	}
	data = sign()
	before, ok := s.CurrentRevision("repo:file:" + sdk.core)
	if !ok {
		t.Fatal("missing observed core file")
	}
	must(t, os.WriteFile(filepath.Join(repo, sdk.core), original, 0600))
	if _, err := sdk.verify(s, repo, key, data); err == nil {
		t.Fatal("accepted unobserved worktree edit")
	}
	if after, ok := s.CurrentRevision(before.ID); !ok || before != after {
		t.Fatal("rejected handoff mutated the agent's graph")
	}
}

func TestUnrelatedErrorsAndSkippedChecksAreNotEvidence(t *testing.T) {
	for _, raw := range []string{
		`{"Action":"fail","Test":"Other"}`,
		`{"Action":"output","Test":"TestCourseLookup","Output":"compiler failed"}{"Action":"fail","Test":"TestCourseLookup"}`,
		`{"Action":"output","Test":"TestCourseLookup","Output":"exact lookup passed but mixed-case lookup failed"}`,
	} {
		if _, err := course.parse(strings.NewReader(raw), errors.New("tool error"), false); err == nil {
			t.Fatalf("accepted %s", raw)
		}
	}
	for _, raw := range []string{
		`{"Action":"pass","Test":"TestCourseLookup"}`,
		`{"Action":"pass","Test":"Other"}{"Action":"pass","Test":"Another"}{"Action":"skip","Test":"TestCourseLookup"}`,
	} {
		if _, err := course.parse(strings.NewReader(raw), nil, true); err == nil {
			t.Fatalf("accepted %s", raw)
		}
	}
}

func TestTailIsNotAReusableBlock(t *testing.T) {
	s, err := ecs.NewSlab(8192, 64, "")
	must(t, err)
	a, err := exchange(s, "same partial tail", "")
	must(t, err)
	b, err := exchange(s, "same partial tail", "")
	must(t, err)
	if b.Bundle.KV.PartialTailTokens == 0 {
		t.Fatal("expected a partial tail")
	}
	must(t, report(io.Discard, []turn{a, b}))
	b.Bundle.KV.ReusedVRAMBlocks++
	if err := report(io.Discard, []turn{a, b}); err == nil {
		t.Fatal("counted tail as a reusable block")
	}
}

func TestCourseStageIsReadOnlyAndScoped(t *testing.T) {
	src := t.TempDir()
	for _, name := range course.files {
		path := filepath.Join(src, name)
		must(t, os.MkdirAll(filepath.Dir(path), 0700))
		must(t, os.WriteFile(path, []byte(course.good), 0600))
	}
	const extra = "internal/catalog/extra.go"
	must(t, os.WriteFile(filepath.Join(src, extra), []byte("out of scope"), 0600))
	repo := filepath.Join(t.TempDir(), "repo")
	original, err := course.stage(src, repo)
	must(t, err)
	check := func(dir, file, expected string) {
		t.Helper()
		got, err := os.ReadFile(filepath.Join(dir, file))
		must(t, err)
		if string(got) != expected {
			t.Fatalf("%s: got %q, want %q", file, got, expected)
		}
	}
	check(src, course.core, course.good)
	check(repo, course.core, course.bad)
	check(repo, course.testFile, string(courseTest))
	if string(original) != course.good {
		t.Fatal("lost original core")
	}
	for _, absent := range []string{filepath.Join(src, ".git"), filepath.Join(src, course.testFile), filepath.Join(repo, extra)} {
		if _, err := os.Stat(absent); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("unexpected file %s, stat error %v", absent, err)
		}
	}
}
