package ecs_test

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os/exec"
	"reflect"
	"slices"
	"testing"

	ecs "github.com/itsHabib/causal-slab/sdk/go"
)

type codeVector struct {
	CodeIDs    []uint32 `json:"code_ids"`
	CodeHashes []string `json:"code_hashes"`
}

type pythonVector struct {
	codeVector
	Graph struct {
		Facts      []ecs.FactNode
		Invariants []struct{ ID, Predicate string }
		Claims     []struct {
			ID, Claim string
			Parents   []string `json:"depends_on"`
		}
		Hypotheses []ecs.RuledOut
	}
	SlabID       string `json:"slab_id"`
	Prompt, Salt string
	Size         int
	Tokens       []uint32
	Hashes       []string
	TokenHashes  []string `json:"token_hashes"`
	Waves        [][]string
	Capsule      ecs.HandoverCapsule
}

type nodeVector struct {
	codeVector
	Hashes, Stale           []string
	TokenHashes             []string `json:"token_hashes"`
	Prompt, Hash, Signature string
	PythonSignature         string `json:"python_signature"`
}

func vectorsFrom(t *testing.T, cmd *exec.Cmd, target any) []byte {
	t.Helper()
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	output, err := cmd.Output()
	if err != nil {
		t.Fatalf("%s: %v: %s", cmd, err, stderr.String())
	}
	coreOK(t, json.Unmarshal(output, target))
	return output
}

// Reconstruct each graph independently, including the mutation. With the
// complete single-line facts fitting the budget, both renderers must select
// the same content and produce the very same signed Python-format capsule.
func reproduce(t *testing.T, py pythonVector) ecs.HandoverCapsule {
	t.Helper()
	g := ecs.NewEpistemicGraph()
	for _, inv := range py.Graph.Invariants {
		coreOK(t, g.PinInvariant(inv.ID, inv.Predicate))
	}
	for _, f := range py.Graph.Facts {
		graphFact(t, g, f.ID, f.Content)
	}
	for _, h := range py.Graph.Hypotheses {
		coreOK(t, g.RuleOut(h.ID, h.Description, h.FalsifyingTrace))
	}
	for _, c := range py.Graph.Claims {
		deps := make([]ecs.Revision, len(c.Parents))
		for i, id := range c.Parents {
			deps[i] = ecs.Revision{ID: id, Rev: 1}
		}
		_, err := g.DeriveClaim(c.ID, c.Claim, deps...)
		coreOK(t, err)
	}
	graphFact(t, g, "root", "v2")
	if !reflect.DeepEqual(g.SpeculativeWaves(), py.Waves) {
		t.Fatalf("wave mismatch at %s", py.SlabID)
	}
	cap, err := g.Handover("ecs:"+py.SlabID, 65536)
	coreOK(t, err)
	return cap
}

func TestCrossLanguageGolden(t *testing.T) {
	var python []pythonVector
	raw := vectorsFrom(t, exec.Command("python3", "-B", "testdata/vectors.py"), &python)
	cmd := exec.Command("node", "testdata/vectors.mjs")
	cmd.Stdin = bytes.NewReader(raw)
	var node []nodeVector
	vectorsFrom(t, cmd, &node)
	if len(node) != 128 || len(python) != len(node) {
		t.Fatalf("incomplete vectors: Python=%d Node=%d", len(python), len(node))
	}

	key := []byte("ecs-interop-fixture")
	corpus := sha256.New()
	codeCorpus := sha256.New()
	blocks, codeBlocks, tokens := 0, 0, 0
	for i, py := range python {
		js := node[i]
		code, err := ecs.NewKVBlockTablePlanner(py.Size, py.Salt)
		coreOK(t, err)
		ids := ecs.CodeTokenizer{}.Encode(py.Prompt)
		full := code.BlockHashes(py.Prompt)
		if !slices.Equal(ids, py.CodeIDs) || !slices.Equal(ids, js.CodeIDs) ||
			!slices.Equal(full, py.CodeHashes) || !slices.Equal(full, js.CodeHashes) {
			t.Fatalf("code-v1 IDs or hashes mismatch at witness %d", i+1)
		}
		fmt.Fprintln(codeCorpus, ids, full)
		codeBlocks += len(full)
		tokens += len(ids)
		planner, err := ecs.NewKVBlockTablePlanner(py.Size, py.Salt, ecs.ByteTokenizer{})
		coreOK(t, err)
		hashes := planner.Plan(py.Prompt, 0).BlockHashes
		tokenHashes := planner.HashBlocks(py.Tokens)
		if len(hashes) < 2 || !slices.Equal(hashes, py.Hashes) || !slices.Equal(hashes, js.Hashes) ||
			!slices.Equal(tokenHashes, py.TokenHashes) || !slices.Equal(tokenHashes, js.TokenHashes) {
			t.Fatalf("chained KV block mismatch at witness %d", i+1)
		}
		if len(py.Graph.Claims) != i+1 || !slices.Equal(py.Capsule.StaleInvalidatedIDs, js.Stale) {
			t.Fatalf("graph mismatch at witness %d", i+1)
		}
		if !py.Capsule.Verify(key, py.SlabID) || py.Capsule.CapsuleHMACSHA256 != js.PythonSignature {
			t.Fatalf("Python service envelope mismatch at witness %d", i+1)
		}
		cap := reproduce(t, py)
		coreOK(t, cap.Sign(key, py.SlabID, py.Capsule.IssuedAtUTC))
		if cap.RenderedPrompt != py.Capsule.RenderedPrompt || cap.CapsuleHash != py.Capsule.CapsuleHash ||
			cap.CapsuleHMACSHA256 != js.PythonSignature {
			t.Fatalf("independent capsule mismatch at witness %d", i+1)
		}
		promptOnly := ecs.HandoverCapsule{RenderedPrompt: js.Prompt}
		coreOK(t, promptOnly.Sign(key, py.SlabID, py.Capsule.IssuedAtUTC))
		if promptOnly.CapsuleHash != js.Hash || promptOnly.CapsuleHMACSHA256 != js.Signature {
			t.Fatalf("Node prompt envelope mismatch at witness %d", i+1)
		}
		for _, digest := range hashes {
			fmt.Fprint(corpus, digest)
		}
		for _, digest := range tokenHashes {
			fmt.Fprint(corpus, digest)
		}
		fmt.Fprint(corpus, js.Signature, js.PythonSignature)
		blocks += len(hashes) + len(tokenHashes)
	}
	// Also pin the combined digests so synchronized drift cannot pass.
	const golden = "c0baa1be3b0624a2c46c1fb2c775fe015f1f7275fe62e68353b5b316da586ec8"
	if got := fmt.Sprintf("%x", corpus.Sum(nil)); got != golden {
		t.Fatalf("golden corpus changed: %s", got)
	}
	const subwords = "353cc432856e4c2f48ed22045580f88eb6fd582a3d6917d6d97b264835db4449"
	if got := fmt.Sprintf("%x", codeCorpus.Sum(nil)); got != subwords {
		t.Fatalf("code-v1 corpus changed: %s", got)
	}
	t.Logf("code-v1: %d tokens, %d full blocks, digest %x", tokens, codeBlocks, codeCorpus.Sum(nil))
	t.Logf("seed 2026122701, %d DAGs, %d full KV blocks, %d signed envelopes", len(node), blocks, 2*len(node))
}
