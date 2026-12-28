package ecs

import (
	"bytes"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func readRecording(t *testing.T, out string) recording {
	t.Helper()
	raw, err := os.ReadFile(out)
	checkStore(t, err)
	page := string(raw)
	for _, need := range []string{"#FAF8F4", "default-src 'none'", "connect-src 'none'", "min-height: 44px", "min-width: 44px"} {
		if !strings.Contains(page, need) {
			t.Fatalf("missing %q", need)
		}
	}
	for _, bad := range []string{"unsafe-eval", "unsafe-inline", "https://", "http://", "private-body", "private-query", "private-salt", "<script>alert", "__RECORDING__"} {
		if strings.Contains(page, bad) {
			t.Fatalf("leaked %q", bad)
		}
	}
	for _, tag := range []string{"script", "style"} {
		_, after, ok := strings.Cut(page, "<"+tag+">")
		code, _, end := strings.Cut(after, "</"+tag+">")
		hash := sha256.Sum256([]byte(code))
		if !ok || !end || !strings.Contains(page, tag+"-src 'sha256-"+base64.StdEncoding.EncodeToString(hash[:])+"'") {
			t.Fatalf("wrong CSP hash for %s", tag)
		}
	}
	_, after, _ := strings.Cut(page, `<script id="recording" type="application/json">`)
	data, _, _ := strings.Cut(after, "</script>")
	var r recording
	checkStore(t, json.Unmarshal([]byte(data), &r))
	return r
}

func TestStudioHistory(t *testing.T) {
	dir := t.TempDir()
	path, out := filepath.Join(dir, "events.db"), filepath.Join(dir, "flight.html")
	m, err := OpenWithOptions(path, StoreOptions{SessionID: "work", CacheSalt: "private-salt"})
	checkStore(t, err)
	defer m.Close()
	checkStore(t, m.Update(func(tx *Slab) error {
		a, err := tx.ObserveFact("price", strings.Repeat("private-body ", 82))
		if err != nil {
			return err
		}
		if _, err = tx.DeriveClaim("total", "Use the discount", a.Ref()); err != nil {
			return err
		}
		_, err = tx.Pack("private-query")
		return err
	}))
	trace := "</script><script>alert(0)</script> https://example.org/δ\nWas 41, expected 40"
	checkStore(t, m.Update(func(tx *Slab) error {
		if err := tx.Update(func(edit *Slab) error {
			_, err := edit.ObserveFact("price", "new")
			return err
		}); err != nil {
			return err
		}
		if err := tx.RuleOut("bad", "Rounding failed", trace, Revision{"price", 1}); err != nil {
			return err
		}
		_, err := tx.Pack("private-query")
		return err
	}))
	_, err = m.ObserveFact("cluster:kv:east", `{"hashes":["`+strings.Repeat("a", 64)+`"],"reused":1,"invalidated":3,"block_size":64}`)
	checkStore(t, err)
	checkStore(t, m.Close())
	before, err := os.ReadFile(path)
	checkStore(t, err)
	opts := StudioOptions{SessionID: "work"}
	checkStore(t, ExportStudio(path, out, opts))
	after, err := os.ReadFile(path)
	checkStore(t, err)
	if !bytes.Equal(before, after) {
		t.Fatal("export changed the journal")
	}
	r := readRecording(t, out)
	if r.Version != 1 || r.Session != "work" || len(r.Frames) != 3 {
		t.Fatalf("bad recording: %+v", r)
	}
	edit := r.Frames[1]
	if edit.Revision != 2 || len(edit.Nodes) != 3 || edit.Nodes[0].InvalidationNS == nil || *edit.Nodes[0].InvalidationNS < 0 ||
		edit.Nodes[1].Status != "STALE" || edit.Nodes[1].Requires[0] != (Revision{"price", 1}) || edit.Nodes[2].Trace != trace {
		t.Fatalf("wrong invalidation: %+v", edit)
	}
	first := r.Frames[0].Workers[0]
	next := edit.Workers[0]
	if next.BlockSize != 64 || next.Reused+next.Invalidated != first.Blocks || next.Invalidated == 0 || next.Frozen == nil {
		t.Fatalf("missing prefix change: %+v -> %+v", first, next)
	}
	last := r.Frames[2]
	if len(last.Nodes) != 0 || len(last.Workers) != 1 || last.Workers[0].ID != "east" || last.Workers[0].Invalidated != 3 {
		t.Fatalf("unrelated nodes, missing worker, or repeated plan: %+v", last)
	}
	if ExportStudio(path, path, opts) == nil || ExportStudio(path, out) == nil {
		t.Fatal("accepted bad destination or session")
	}
}

func TestStudioSQLiteInEitherBuild(t *testing.T) {
	dir := t.TempDir()
	db, py, target := filepath.Join(dir, "history #1?.db"), filepath.Join(dir, "py.html"), filepath.Join(dir, "export.html")
	cmd := exec.Command("python3", "-B", "examples/flight_recorder.py", "--db", db, "--out", py)
	cmd.Dir = "../.."
	if log, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("record example: %v\n%s", err, log)
	}
	before, err := os.ReadFile(db)
	checkStore(t, err)
	checkStore(t, ExportStudio(db, target))
	after, err := os.ReadFile(db)
	checkStore(t, err)
	got := readRecording(t, target)
	if !bytes.Equal(before, after) || len(got.Frames) != 5 || !reflect.DeepEqual(readRecording(t, py), got) {
		t.Fatal("unexpected SQLite change or inconsistent mixed-language replay")
	}
	for i, want := range []string{"Passed", "", "Failed", "Passed", ""} {
		var outcome string
		for _, n := range got.Frames[i].Nodes {
			if n.ID == "test:TestGate.test_short_reply" {
				outcome = n.Outcome
			}
		}
		if outcome != want {
			t.Fatalf("revision %d: test outcome %q, want %q", i+1, outcome, want)
		}
	}
}

func TestStudioNoCreateAndNoCorruptReplay(t *testing.T) {
	dir := t.TempDir()
	path, out := filepath.Join(dir, "native.db"), filepath.Join(dir, "private.html")
	if ExportStudio(path, out) == nil {
		t.Fatal("accepted missing journal")
	}
	if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
		t.Fatal("created input journal")
	}
	j, err := openFileJournal(path, "root", true)
	checkStore(t, err)
	checkStore(t, j.close())
	s := testStore(t, path)
	_, err = s.ObserveFact("f", "private-body")
	checkStore(t, err)
	checkStore(t, s.Close())
	raw, err := os.ReadFile(path)
	checkStore(t, err)
	checkStore(t, os.WriteFile(path, append(raw, []byte("SNAPS")...), 0600))
	checkStore(t, ExportStudio(path, out))
	if got := readRecording(t, out); len(got.Frames) != 1 {
		t.Fatalf("torn tail was replayed: %+v", got)
	}
	raw[fileHeaderSize+headerSize+1] ^= 1
	checkStore(t, os.WriteFile(path, raw, 0600))
	if err = ExportStudio(path, out); !errors.Is(err, ErrStoreCorrupt) {
		t.Fatalf("corruption accepted: %v", err)
	}
	if got := readRecording(t, out); len(got.Frames) != 1 {
		t.Fatal("prior HTML lost")
	}
}
