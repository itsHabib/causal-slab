//go:build cgo

package ecs

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"
)

func checkStore(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

func testStore(t *testing.T, path string) *Slab {
	t.Helper()
	s, err := Open(path)
	checkStore(t, err)
	t.Cleanup(func() { checkStore(t, s.Close()) })
	return s
}

func TestStoreRestart(t *testing.T) {
	path := filepath.Join(t.TempDir(), "a 'quoted' ☃.sqlite")
	s := testStore(t, path)
	if s.StoreRevision() != 0 || s.StorePath() != path {
		t.Fatal("wrong initial store identity")
	}
	g := s.EpistemicGraph
	f, err := g.ObserveFact("routes", "GET /orders")
	checkStore(t, err)
	checkStore(t, g.PinInvariant("auth", "Require review"))
	claim, err := g.DeriveClaim("route", "Lists orders", f.Ref())
	checkStore(t, err)
	_, err = g.DeriveClaim("client", "Works", claim.Ref())
	checkStore(t, err)
	checkStore(t, g.RuleOut("cache", "stale cache", "miss", f.Ref()))
	checkStore(t, g.RuleOut("empty", "", "no rows"))
	_, err = g.ObserveFact("routes", "GET /orders")
	checkStore(t, err)
	checkStore(t, g.PinInvariant("auth", "Require review"))
	if s.StoreRevision() != 6 {
		t.Fatalf("duplicate scans wrote journal rows: %d", s.StoreRevision())
	}
	_, err = g.ObserveFact("long", strings.Repeat("stable and independent ", 64))
	checkStore(t, err)
	first, err := s.Pack("hello")
	checkStore(t, err)
	checkStore(t, s.Close())
	checkStore(t, s.Close())
	if _, err := g.ObserveFact("bad", "after close"); !errors.Is(err, ErrStoreClosed) {
		t.Fatal(err)
	}
	if err := s.Refresh(); !errors.Is(err, ErrStoreClosed) {
		t.Fatal(err)
	}

	s = testStore(t, path)
	if s.StoreRevision() != 8 {
		t.Fatal(s.StoreRevision())
	}
	again, err := s.Pack("hello")
	checkStore(t, err)
	if first.Prompt != again.Prompt || len(first.KV.BlockHashes) == 0 || len(first.KV.BlockHashes) != again.KV.ReusedVRAMBlocks {
		t.Fatal("lost planner state")
	}
	_, err = s.ObserveFact("routes", "POST /orders")
	checkStore(t, err)
	delta, err := s.Pack("check again")
	checkStore(t, err)
	if !strings.Contains(delta.Delta, "SUPERSEDES routes@r1 -> r2") || strings.Contains(delta.Prompt, "Lists orders") {
		t.Fatal("lost delta or exposed a stale claim")
	}
	reopened := testStore(t, path)
	if !reflect.DeepEqual(reopened.SpeculativeWaves(), [][]string{{"route"}, {"client"}}) {
		t.Fatal(reopened.SpeculativeWaves())
	}
	_, _, _, ledger := reopened.SnapshotWithRuledOut()
	if len(ledger) != 2 || !slices.Equal(ledger[0].EvidenceRefs, []Revision{f.Ref()}) || ledger[1].EvidenceRefs == nil {
		t.Fatalf("lost evidence: %+v", ledger)
	}
	// Compare the very next turn, including compaction thresholds, with
	// the original uninterrupted in-memory stream.
	expected := &Slab{EpistemicGraph: NewEpistemicGraph()}
	expected.copyFrom(s)
	for i := 0; i < 3; i++ {
		a, err := expected.Pack("next")
		checkStore(t, err)
		b, err := reopened.Pack("next")
		checkStore(t, err)
		if !reflect.DeepEqual(a, b) {
			t.Fatal("restarted planner diverged")
		}
	}
}

func TestStoreUpdateAtomic(t *testing.T) {
	path := filepath.Join(t.TempDir(), "atomic.db")
	s := testStore(t, path)
	var escaped *Slab
	checkStore(t, s.Update(func(tx *Slab) error {
		escaped = tx
		f, err := tx.ObserveFact("file", "one")
		if err != nil {
			return err
		}
		if _, err := tx.DeriveClaim("claim", "valid", f.Ref()); err != nil {
			return err
		}
		_, err = tx.Pack("query")
		return err
	}))
	if s.StoreRevision() != 1 {
		t.Fatal("group split into multiple revisions")
	}
	_, err := escaped.ObserveFact("file", "changed after callback")
	checkStore(t, err)
	if len(s.StaleCone()) != 0 {
		t.Fatal("transaction aliased published state")
	}
	before := s.snapshot
	hashes := slices.Clone(s.planner.previous)
	abort := errors.New("abort")
	err = s.Update(func(tx *Slab) error {
		if _, err := tx.ObserveFact("file", "two"); err != nil {
			return err
		}
		if _, err := tx.Pack("discard"); err != nil {
			return err
		}
		return abort
	})
	if !errors.Is(err, abort) {
		t.Fatal(err)
	}
	if _, err := s.Pack(strings.Repeat("x ", 100000)); !errors.Is(err, ErrBudgetExceeded) {
		t.Fatal(err)
	}
	if _, err := s.DeriveClaim("bad", "missing", Revision{"missing", 1}); !errors.Is(err, ErrStaleRevision) {
		t.Fatal(err)
	}
	j := s.store.db.(*sqliteJournal)
	checkStore(t, j.exec("CREATE TRIGGER refuse BEFORE INSERT ON slab_journal BEGIN SELECT RAISE(ABORT, 'denied'); END"))
	if f, err := s.ObserveFact("file", "two"); err == nil || f.Rev != 0 {
		t.Fatal("insert failure returned a speculative fact")
	}
	if b, err := s.Pack("rejected"); err == nil || b.Prompt != "" {
		t.Fatal("insert failure returned a speculative plan")
	}
	if len(s.StaleCone()) != 0 || s.StoreRevision() != 1 || before != s.snapshot || !slices.Equal(hashes, s.planner.previous) {
		t.Fatal("failed transaction leaked")
	}
	checkStore(t, j.exec("DROP TRIGGER refuse"))
	checkStore(t, j.exec("CREATE TRIGGER skip BEFORE INSERT ON slab_journal BEGIN SELECT RAISE(IGNORE); END"))
	if err := s.PinInvariant("skipped", "not committed"); err == nil || s.StoreRevision() != 1 {
		t.Fatal("ignored insert published a phantom revision")
	}
	checkStore(t, j.exec("DROP TRIGGER skip"))
	_, err = s.ObserveFact("file", "two")
	checkStore(t, err)
	if s.StoreRevision() != 2 || !slices.Equal(testStore(t, path).StaleCone(), []string{"claim"}) {
		t.Fatal("rollback left transaction open or damaged reverse edges")
	}
}

// Exit without Close, leaving the parent to recover the committed WAL.
func TestStoreProcessWriter(t *testing.T) {
	path := os.Getenv("ECS_TEST_STORE_WRITER")
	if path == "" {
		return
	}
	s, err := Open(path)
	checkStore(t, err)
	_, err = s.ObserveFact("file", "new")
	checkStore(t, err)
}

func TestStoreProcessConflict(t *testing.T) {
	path := filepath.Join(t.TempDir(), "conflict.db")
	s := testStore(t, path)
	g := s.EpistemicGraph
	old, err := g.ObserveFact("file", "old")
	checkStore(t, err)
	cmd := exec.Command(os.Args[0], "-test.run=^TestStoreProcessWriter$")
	cmd.Env = append(os.Environ(), "ECS_TEST_STORE_WRITER="+path)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("%s: %v", out, err)
	}
	if _, err := s.ObserveFact("file", "old"); !errors.Is(err, ErrStoreConflict) {
		t.Fatal("stale no-op accepted", err)
	}
	if _, err := g.DeriveClaim("late", "wrong", old.Ref()); !errors.Is(err, ErrStoreConflict) {
		t.Fatal("late claim accepted", err)
	}
	if _, err := s.Pack("stale"); !errors.Is(err, ErrStoreConflict) {
		t.Fatal(err)
	}
	if _, ok := s.Claim("late"); ok || s.StoreRevision() != 1 || len(s.planner.previous) != 0 {
		t.Fatal("losing writer leaked state")
	}
	checkStore(t, s.Refresh())
	if revision, _ := g.CurrentRevision("file"); revision.Rev != 2 || s.StoreRevision() != 2 {
		t.Fatal("embedded graph missed refresh")
	}
	if _, err := g.DeriveClaim("late", "still wrong", old.Ref()); !errors.Is(err, ErrStaleRevision) {
		t.Fatal(err)
	}
}

func TestStoreConcurrentWriters(t *testing.T) {
	path := filepath.Join(t.TempDir(), "writers.db")
	a, b := testStore(t, path), testStore(t, path)
	results := make(chan error, 2)
	start := make(chan struct{})
	for i, s := range []*Slab{a, b} {
		go func() {
			<-start
			_, err := s.ObserveFact("race", fmt.Sprint(i))
			results <- err
		}()
	}
	close(start)
	x, y := <-results, <-results
	if x == nil {
		x, y = y, x
	}
	if !errors.Is(x, ErrStoreConflict) || y != nil {
		t.Fatalf("expected one conflict, got %v / %v", x, y)
	}
	checkStore(t, a.Refresh())
	var wg sync.WaitGroup
	for i := 0; i < 12; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if _, err := a.ObserveFact(fmt.Sprint(i), "text"); err != nil {
				t.Error(err)
			}
			if _, err := a.Pack("next"); err != nil {
				t.Error(err)
			}
			a.StoreRevision()
			a.Snapshot()
			if err := a.Refresh(); err != nil {
				t.Error(err)
			}
		}()
	}
	wg.Wait()
	checkStore(t, b.Refresh())
	if b.StoreRevision() != 25 {
		t.Fatal("lost concurrent writes", b.StoreRevision())
	}
}

type testDurableCodec struct{ ByteTokenizer }

func (testDurableCodec) ID() string { return "test-local" }

func TestStoreOptionsAndReservedKeys(t *testing.T) {
	path := filepath.Join(t.TempDir(), "sessions.db")
	root := testStore(t, path)
	checkStore(t, root.PinInvariant("policy", "review"))
	if _, err := root.ObserveFact("inv:policy", "shadow"); err == nil {
		t.Fatal("shadowed an invariant")
	}
	if _, err := root.ObserveFact("inv:new", "fact"); err != nil {
		t.Fatal(err)
	}
	if err := root.PinInvariant("new", "shadow"); err == nil {
		t.Fatal("shadowed a fact")
	}
	if peer := testStore(t, path); peer.StoreRevision() != 2 {
		t.Fatal(peer.StoreRevision())
	}

	for _, codec := range []DurableTokenizer{ByteTokenizer{}, testDurableCodec{}} {
		opts := StoreOptions{SessionID: "trial ' / ✓ " + codec.ID(), PageSize: 4, BudgetTokens: 2000, CacheSalt: "shared", Tokenizer: codec}
		mem, err := OpenWithOptions(path, opts)
		checkStore(t, err)
		if mem.StoreRevision() != 0 {
			t.Fatal("leaked a different session")
		}
		first, err := mem.Pack("two words")
		checkStore(t, err)
		checkStore(t, mem.Close())
		if first.KV.TotalTokens != len(first.Prompt) || first.KV.BlockSize != 4 {
			t.Fatal(first.KV)
		}
		if _, err := OpenWithOptions(path, StoreOptions{SessionID: opts.SessionID, PageSize: 16, Tokenizer: codec}); !errors.Is(err, ErrStoreOptions) {
			t.Fatal("accepted a mismatched block size", err)
		}
		reopen := StoreOptions{SessionID: opts.SessionID}
		if codec.ID() != "byte" {
			if _, err := OpenWithOptions(path, reopen); !errors.Is(err, ErrStoreOptions) {
				t.Fatal("lost custom codec", err)
			}
			reopen.Tokenizer = codec
		}
		resume, err := OpenWithOptions(path, reopen)
		checkStore(t, err)
		next, err := resume.Pack("two words")
		checkStore(t, err)
		if next.KV.ReusedVRAMBlocks != len(first.KV.BlockHashes) || resume.StoreRevision() != 2 {
			t.Fatal(next.KV)
		}
		checkStore(t, resume.Close())
	}
}
