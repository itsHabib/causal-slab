package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"testing"

	ecs "github.com/itsHabib/causal-slab/sdk/go"
	"github.com/itsHabib/causal-slab/sdk/go/autograph"
)

func TestCommandJournalInventoryAndClaim(t *testing.T) {
	root := t.TempDir()
	db := filepath.Join(root, "source.db")
	args := []string{"--root", root, "--db", db}
	invoke := func(target any, options ...string) {
		t.Helper()
		var out, stderr bytes.Buffer
		if err := run(append(args, options...), &out, &stderr); err != nil {
			t.Fatalf("%v: %s", err, stderr.String())
		}
		if err := json.Unmarshal(out.Bytes(), target); err != nil {
			t.Fatalf("invalid JSON: %v", err)
		}
	}
	write := func(file, src string) {
		t.Helper()
		if err := os.WriteFile(filepath.Join(root, file), []byte(src), 0600); err != nil {
			t.Fatal(err)
		}
	}
	write("value.go", "package value\nfunc Read() int { return 1 }")
	write("value.ts", "export const read = () => 2")
	var inv autograph.Inventory
	invoke(&inv, "--inventory", "--go-only")
	if len(inv.Files) != 1 || len(inv.Symbols) != 1 || inv.Files["value.go"] == "" {
		t.Fatal(inv)
	}
	if _, err := os.Stat(db); !errors.Is(err, os.ErrNotExist) {
		t.Fatal("inventory opened a journal", err)
	}
	agent := []string{"--claim-id", "agent", "--claim", "Read returns a number"}
	var report autograph.Report
	invoke(&report, agent...)
	if report.Symbols != 2 || len(report.Changed) != 4 || len(report.StaleCone) != 0 {
		t.Fatal(report)
	}
	invoke(&report, agent...)
	if len(report.Changed) != 0 {
		t.Fatal("replay", report)
	}
	write("value.go", "package value\nfunc Read() int { return 3 }")
	invoke(&report)
	if !slices.Equal(report.StaleCone, []string{"auto:symbol:value.go#Read", "agent"}) {
		t.Fatal("stale proof", report)
	}
	invoke(&report, "--rebuild")
	if !slices.Equal(report.StaleCone, []string{"agent"}) {
		t.Fatal("rebuild", report)
	}
	s, err := ecs.Open(db)
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	if s.StoreRevision() != 3 {
		t.Fatalf("expected three commits, got %d", s.StoreRevision())
	}
}

func TestCommandRejectsInvalidModesAndRollsBack(t *testing.T) {
	root := t.TempDir()
	db := filepath.Join(root, "journal.db")
	if err := os.WriteFile(filepath.Join(root, "calc.js"), []byte("export const answer = 42"), 0600); err != nil {
		t.Fatal(err)
	}
	for _, options := range [][]string{
		{"--go-only"}, {"--inventory", "--rebuild"}, {"--claim-id", "opinion"},
		{"--claim-id", "opinion", "--claim", "Unknown is correct"},
	} {
		var out, stderr bytes.Buffer
		args := append([]string{"--root", root, "--db", db}, options...)
		if err := run(args, &out, &stderr); err == nil || out.Len() != 0 {
			t.Fatalf("accepted %v", options)
		}
	}
	s, err := ecs.Open(db)
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	if s.StoreRevision() != 0 {
		t.Fatal("partial scan persisted after rejected claim")
	}
}
