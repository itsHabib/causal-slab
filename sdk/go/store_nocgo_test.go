//go:build !cgo

package ecs

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"testing"
	"time"
)

func TestStoreInMemoryWithoutCGO(t *testing.T) {
	s, err := NewSlab(4096, 64, "")
	checkStore(t, err)
	checkStore(t, s.Update(func(tx *Slab) error {
		_, err := tx.ObserveFact("test", "in memory")
		return err
	}))
	if _, ok := s.CurrentRevision("test"); !ok || s.StorePath() != "" || s.StoreRevision() != 0 {
		t.Fatal("in-memory slab lost state")
	}
}

func readJournal(t *testing.T, path string) []byte {
	t.Helper()
	data, err := os.ReadFile(path)
	checkStore(t, err)
	return data
}

const testSQLiteHeader = "SQLite format 3\x00"

func checkOnlyJournal(t *testing.T, path string) {
	t.Helper()
	entries, err := os.ReadDir(filepath.Dir(path))
	checkStore(t, err)
	// On removable volumes macOS writes Finder metadata even for a single
	// new file. Accept only this journal's AppleDouble v2 companion, with
	// its actual magic and version. Any application sidecar still fails.
	if runtime.GOOS == "darwin" && len(entries) == 2 && entries[0].Type().IsRegular() &&
		entries[0].Name() == "._"+filepath.Base(path) {
		header := readJournal(t, filepath.Join(filepath.Dir(path), entries[0].Name()))
		if bytes.HasPrefix(header, []byte("\x00\x05\x16\x07\x00\x02\x00\x00Mac OS X")) {
			entries = entries[1:]
		}
	}
	if len(entries) != 1 || entries[0].Name() != filepath.Base(path) || !entries[0].Type().IsRegular() {
		t.Fatalf("expected one regular file, got %v", entries)
	}
}

func TestStoreRejectsSQLite(t *testing.T) {
	path := filepath.Join(t.TempDir(), "existing.db")
	// Empty one-page SQLite database produced by PRAGMA page_size=512 and VACUUM.
	page := [512]byte{16: 2, 18: 1, 19: 1, 21: 64, 22: 32, 23: 32, 31: 1, 43: 1, 100: 13, 105: 2}
	copy(page[:], testSQLiteHeader)
	checkStore(t, os.WriteFile(path, page[:], 0600))
	if s, err := Open(path); err == nil {
		s.Close()
		t.Fatal("opened a SQLite file as a static journal")
	}
	if !bytes.Equal(readJournal(t, path), page[:]) {
		t.Fatal("changed a foreign database")
	}
	checkOnlyJournal(t, path)
}

// A complete but damaged commit must not be mistaken for a torn tail.
// Change claim text while keeping the JSON valid, without relying on frame offsets.
func checkStoreAppendFailure(t *testing.T, s *Slab) {
	t.Helper()
	path := s.StorePath()
	before := readJournal(t, path)
	peer := testStore(t, path)
	const marker = "second committed claim"
	_, err := peer.DeriveClaim("other", marker, Revision{"file", 1})
	checkStore(t, err)
	checkStore(t, peer.Close())
	damaged := readJournal(t, path)
	i := bytes.LastIndex(damaged, []byte(marker))
	if i < len(before) {
		t.Fatal("missing claim payload in appended frame")
	}
	damaged[i] ^= 1
	checkStore(t, os.WriteFile(path, damaged, 0600))
	if _, err := Open(path); !errors.Is(err, ErrStoreCorrupt) {
		t.Fatal("opened a damaged commit", err)
	}
	if err := s.Refresh(); !errors.Is(err, ErrStoreCorrupt) {
		t.Fatal("refreshed from a damaged commit", err)
	}
	if f, err := s.ObserveFact("file", "two"); !errors.Is(err, ErrStoreCorrupt) || f.Rev != 0 {
		t.Fatal("published a speculative fact after corruption", f, err)
	}
	if !bytes.Equal(readJournal(t, path), damaged) {
		t.Fatal("changed a corrupt journal")
	}
	// Restore the original commit for the shared rollback and retry checks.
	checkStore(t, os.WriteFile(path, before, 0600))
}

func TestStoreAppendAndRecover(t *testing.T) {
	path := filepath.Join(t.TempDir(), "store.db")
	s := testStore(t, path)
	_, err := s.ObserveFact("file", "one")
	checkStore(t, err)
	first := readJournal(t, path)
	if len(first) == 0 || bytes.HasPrefix(first, []byte(testSQLiteHeader)) {
		t.Fatal("expected a non-SQLite journal after the first commit")
	}
	_, err = s.ObserveFact("file", "one")
	checkStore(t, err)
	abort := errors.New("abort")
	err = s.Update(func(tx *Slab) error {
		if err := tx.PinInvariant("aborted", "discard"); err != nil {
			return err
		}
		return abort
	})
	if !errors.Is(err, abort) || !bytes.Equal(first, readJournal(t, path)) {
		t.Fatal("no-op or rollback changed the journal", err)
	}
	checkStore(t, s.Update(func(tx *Slab) error {
		if _, err := tx.ObserveFact("file", "two"); err != nil {
			return err
		}
		return tx.PinInvariant("review", "required")
	}))
	full := readJournal(t, path)
	if len(full) <= len(first) || !bytes.HasPrefix(full, first) || s.StoreRevision() != 2 {
		t.Fatal("second commit did not append to the first")
	}
	checkOnlyJournal(t, path)
	checkStore(t, s.Close())

	// Tear the start, middle and end of the last commit. A new write must
	// survive another reopen without replaying any of the missing batch.
	for _, end := range []int{len(first) + 1, (len(first) + len(full)) / 2, len(full) - 1} {
		t.Run(fmt.Sprint(end), func(t *testing.T) {
			copyPath := filepath.Join(t.TempDir(), "torn.db")
			checkStore(t, os.WriteFile(copyPath, full[:end], 0600))
			recovered := testStore(t, copyPath)
			facts, _, inv := recovered.Snapshot()
			if recovered.StoreRevision() != 1 || len(facts) != 1 || facts[0].Content != "one" || len(inv) != 0 {
				t.Fatal("partial transaction survived", facts, inv)
			}
			_, err := recovered.ObserveFact("file", "replacement")
			checkStore(t, err)
			checkStore(t, recovered.Close())
			next := testStore(t, copyPath)
			facts, _, inv = next.Snapshot()
			if next.StoreRevision() != 2 || len(facts) != 1 || facts[0].Content != "replacement" || len(inv) != 0 {
				t.Fatal("failed to resume after torn commit", facts, inv)
			}
		})
	}
}

// Both processes start at revision one. The child exits without Close
// immediately after its attempt, even when it wins.
func TestStoreProcessRace(t *testing.T) {
	const committed, conflicted = 20, 21
	if path := os.Getenv("ECS_TEST_STORE_RACE"); path != "" {
		s, err := Open(path)
		checkStore(t, err)
		_, err = s.ObserveFact("owner", "none")
		checkStore(t, err)
		fmt.Print("1")
		_, err = io.ReadAll(os.Stdin)
		checkStore(t, err)
		_, err = s.ObserveFact("owner", "child")
		if errors.Is(err, ErrStoreConflict) {
			os.Exit(conflicted)
		}
		checkStore(t, err)
		os.Exit(committed)
	}

	path := filepath.Join(t.TempDir(), "race.db")
	s := testStore(t, path)
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, os.Args[0], "-test.run=^TestStoreProcessRace$")
	cmd.Env = append(os.Environ(), "ECS_TEST_STORE_RACE="+path)
	cmd.Stderr = os.Stderr
	in, err := cmd.StdinPipe()
	checkStore(t, err)
	out, err := cmd.StdoutPipe()
	checkStore(t, err)
	checkStore(t, cmd.Start())
	t.Cleanup(func() {
		if cmd.ProcessState == nil {
			_ = cmd.Wait()
		}
	})
	var ready [1]byte
	_, err = io.ReadFull(out, ready[:])
	checkStore(t, err)
	checkStore(t, s.Refresh())
	if ready[0] != '1' || s.StoreRevision() != 1 {
		t.Fatal("child did not publish its initial commit")
	}
	checkStore(t, in.Close())
	_, err = s.ObserveFact("owner", "parent")
	exit := cmd.Wait()
	winner := "parent"
	switch {
	case err == nil && cmd.ProcessState.ExitCode() == conflicted:
	case errors.Is(err, ErrStoreConflict) && cmd.ProcessState.ExitCode() == committed:
		winner = "child"
	default:
		t.Fatalf("expected one winner: parent %v, child %v", err, exit)
	}
	reopened := testStore(t, path)
	facts, _, _ := reopened.Snapshot()
	if reopened.StoreRevision() != 2 || len(facts) != 1 || facts[0].Content != winner || facts[0].Rev != 2 {
		t.Fatalf("winner %q did not survive child exit: %v", winner, facts)
	}
}
