//go:build cgo

package ecs_test

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	ecs "github.com/itsHabib/causal-slab/sdk/go"
	"github.com/itsHabib/causal-slab/sdk/go/repobridge"
)

// Seven durable batches exercise every ordered pair of SDKs. Only the DB
// crosses process boundaries; stdout independently checks the same KV input.
func TestWALRoundTrip(t *testing.T) {
	if err := exec.Command("node", "-e", "require('node:sqlite')").Run(); err != nil {
		t.Skip("WAL interop requires Node with node:sqlite")
	}
	must := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	path := filepath.Join(t.TempDir(), "three languages 🐚.db")
	s, err := ecs.Open(path)
	must(err)
	defer s.Close()
	planner, err := ecs.NewKVBlockTablePlanner(4, "test")
	must(err)
	want := planner.BlockHashes("const π = calculate(42) + 🐚;\r\n")
	run := func(lang, phase string) {
		t.Helper()
		cmd := exec.Command("node", "testdata/wal.mjs", path, phase)
		if lang == "python" {
			cmd = exec.Command("python3", "-B", "testdata/wal.py", path, phase)
		}
		out, err := cmd.Output()
		if exit, ok := err.(*exec.ExitError); ok {
			t.Fatalf("%s %s %v\n%s", lang, phase, err, exit.Stderr)
		}
		must(err)
		var got []string
		must(json.Unmarshal(out, &got))
		if len(want) == 0 || !slices.Equal(want, got) {
			t.Fatalf("%s %s KV digest mismatch: %v vs %v", lang, phase, want, got)
		}
	}
	must(s.Update(func(tx *ecs.Slab) error {
		_, err := repobridge.SyncFiles(tx, map[string][]byte{"main.go": []byte("version one")}, repobridge.Options{})
		must(err)
		must(tx.PinInvariant("policy", "Keep the independent check"))
		_, err = tx.ObserveFact("unicode", "A\n🐚\x00漢")
		must(err)
		ref, ok := tx.CurrentRevision("repo:file:main.go")
		if !ok {
			t.Fatal("missing tracked file")
		}
		c, err := tx.DeriveClaim("api", "uses v1", ref)
		must(err)
		_, err = tx.DeriveClaim("user", "client uses v1", c.Ref())
		must(err)
		_, err = tx.Pack("check")
		return err
	}))
	run("node", "edit")
	if _, err := s.ObserveFact("loser", "reject"); !errors.Is(err, ecs.ErrStoreConflict) {
		t.Fatalf("expected CAS failure, got %v", err)
	}
	must(s.Refresh())
	if !slices.Equal(s.StaleCone(), []string{"api", "user"}) {
		t.Fatal(s.StaleCone())
	}
	run("python", "restore")
	must(s.Refresh())
	if !slices.Equal(s.StaleCone(), []string{"user"}) {
		t.Fatal(s.StaleCone())
	}
	must(s.Update(func(tx *ecs.Slab) error {
		_, err := tx.ObserveFact("metadata", "edited")
		must(err)
		plan, err := tx.Pack("check")
		if plan.KV.ReusedVRAMBlocks != 0 {
			t.Fatal("claimed cross-renderer reuse")
		}
		return err
	}))
	run("python", "check")
	run("node", "verify")
	must(s.Refresh())
	if s.StoreRevision() != 6 || len(s.StaleCone()) != 0 {
		t.Fatal(s.StoreRevision(), s.StaleCone())
	}
	_, _, _, ledger := s.SnapshotWithRuledOut()
	if len(ledger) != 1 || ledger[0].ID != "unchanged" ||
		!slices.Equal(ledger[0].EvidenceRefs, []ecs.Revision{{ID: "test:compat", Rev: 1}}) {
		t.Fatal(ledger)
	}
	plan, err := s.Pack("check")
	must(err)
	if plan.KV.ReusedVRAMBlocks != 0 {
		t.Fatal("claimed cross-renderer reuse")
	}
	run("python", "finish")
	// Replay all seven revisions while the SQLite writer is still open.
	out := filepath.Join(filepath.Dir(path), "history.html")
	must(ecs.ExportStudio(path, out))
	cmd := exec.Command("python3", "-B", "-c", `
from ecs.studio import recording
from pathlib import Path
import json, sys
snap = recording(sys.argv[1])
doc = Path(sys.argv[2]).read_text(encoding="utf-8")
raw = doc.split('<script id="recording" type="application/json">')[1].split('</script>')[0]
assert len(snap["frames"]) == 7 and snap == json.loads(raw)
assert all(f["workers"][0]["frozen"] is not None for f in snap["frames"])
`, path, out)
	cmd.Dir = "../.."
	if raw, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("cross-SDK recording: %v\n%s", err, raw)
	}
}

func TestNamedWALCodecs(t *testing.T) {
	if err := exec.Command("node", "-e", "require('node:sqlite')").Run(); err != nil {
		t.Skip("requires node:sqlite")
	}
	path := filepath.Join(t.TempDir(), "sessions.db")
	for _, n := range []string{"1", "4", "64"} {
		js := "const [,path,n]=process.argv; const m=ECS.open(path,{sessionId:'named '+n,pageSize:+n,tokenizer:new ByteTokenizer()}); m.observeFact('x','old'); m.close()"
		cmd := exec.Command("node", "--input-type=module", "-e", "import { ECS,ByteTokenizer } from '../../bindings/node/ecs.mjs'; "+js, path, n)
		if b, err := cmd.CombinedOutput(); err != nil {
			t.Fatal(err, string(b))
		}
		py := "import sys; sys.path.insert(0,'../..'); from causal_slab import ECS; m=ECS.open(sys.argv[1],session_id='named '+sys.argv[2]); assert m.step_prompt().kv.block_size==int(sys.argv[2]); m.close()"
		if b, err := exec.Command("python3", "-B", "-c", py, path, n).CombinedOutput(); err != nil {
			t.Fatal(err, string(b))
		}
		m, err := ecs.OpenWithOptions(path, ecs.StoreOptions{SessionID: "named " + n})
		if err != nil {
			t.Fatal(err)
		}
		b, err := m.Pack("repeat")
		if err != nil || m.StoreRevision() != 3 || b.KV.TotalTokens != len(b.Prompt) || b.KV.ReusedVRAMBlocks != 0 {
			t.Fatal(err, b.KV)
		}
		if err := m.Close(); err != nil {
			t.Fatal(err)
		}
	}
}

// Each process opens revision one before any process can write revision two.
// No ordering assumptions or sleeps. The two losers have to re-read the graph.
func TestMixedWriterConflict(t *testing.T) {
	if err := exec.Command("node", "-e", "require('node:sqlite')").Run(); err != nil {
		t.Skip("requires node:sqlite")
	}
	path := filepath.Join(t.TempDir(), "mixed.db")
	m, err := ecs.Open(path)
	coreOK(t, err)
	defer m.Close()
	_, err = m.ObserveFact("owner", "none")
	coreOK(t, err)
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	type contender struct {
		stdin io.WriteCloser
		lines *bufio.Reader
		cmd   *exec.Cmd
	}
	start := func(name string, args ...string) contender {
		t.Helper()
		cmd := exec.CommandContext(ctx, name, append(args, path)...)
		cmd.Dir = "../.."
		cmd.Stderr = os.Stderr
		in, err := cmd.StdinPipe()
		coreOK(t, err)
		out, err := cmd.StdoutPipe()
		coreOK(t, err)
		coreOK(t, cmd.Start())
		t.Cleanup(func() {
			if cmd.ProcessState == nil {
				_ = cmd.Wait()
			}
		})
		reader := bufio.NewReader(out)
		ready, err := reader.ReadString('\n')
		coreOK(t, err)
		if strings.TrimSpace(ready) != "1" {
			t.Fatalf("%s opened the wrong revision: %q", name, ready)
		}
		return contender{in, reader, cmd}
	}
	py := start("python3", "-B", "-c", `
from causal_slab import ECS, StoreConflict
import sys
with ECS.open(sys.argv[1]) as m:
    print(m.store_revision, flush=True)
    sys.stdin.read()
    try:
        m.observe_fact("owner", "python")
        print("python")
    except StoreConflict:
        assert m.graph.get_fact("owner").full_content == "none"
        assert m.refresh() == 2
        print("conflict")
`)
	js := start("node", "--input-type=module", "-e", `
import {ECS, StoreConflict} from './bindings/node/ecs.mjs';
import {readFileSync} from 'node:fs';
const m = ECS.open(process.argv[1]);
console.log(m.storeRevision);
readFileSync(0);
try {
  m.observeFact('owner', 'node');
  console.log('node');
} catch (e) {
  if (!(e instanceof StoreConflict) || m.graph.getFact('owner').content !== 'none' || m.refresh() !== 2) throw e;
  console.log('conflict');
} finally { m.close(); }
`)
	coreOK(t, py.stdin.Close())
	coreOK(t, js.stdin.Close())
	var wins []string
	if _, err := m.ObserveFact("owner", "go"); err == nil {
		wins = append(wins, "go")
	} else if !errors.Is(err, ecs.ErrStoreConflict) || m.StoreRevision() != 1 {
		t.Fatalf("unexpected writer outcome: %v", err)
	}
	for _, child := range []contender{py, js} {
		out, err := io.ReadAll(child.lines)
		coreOK(t, err)
		coreOK(t, child.cmd.Wait())
		if result := strings.TrimSpace(string(out)); result != "conflict" {
			wins = append(wins, result)
		}
	}
	coreOK(t, m.Refresh())
	facts, _, _ := m.Snapshot()
	if len(wins) != 1 || len(facts) != 1 || facts[0].Content != wins[0] || facts[0].Rev != 2 || m.StoreRevision() != 2 {
		t.Fatalf("expected exactly one durable winner: wins=%v facts=%v head=%d", wins, facts, m.StoreRevision())
	}
}
