package ecs_test

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"slices"
	"testing"

	ecs "github.com/itsHabib/causal-slab/sdk/go"
)

func TestKVChainAndTail(t *testing.T) {
	for _, size := range []int{-1, 0, 65537} {
		if _, err := ecs.NewKVBlockTablePlanner(size, ""); err == nil {
			t.Fatalf("accepted block size %d", size)
		}
	}
	p, err := ecs.NewKVBlockTablePlanner(4, "s", ecs.ByteTokenizer{})
	coreOK(t, err)
	// Shared with Python's test_ecs_sdk_and_compute and Node's test_ecs.
	const last = "a73a3823d1df40de8f94087087da56d04f60c5d47a429294bcb8378ffa0a0693"
	a := p.Plan("abcdefghx", 8)
	if len(a.BlockHashes) != 2 || a.BlockHashes[1] != last || a.TotalBlocks != 3 || a.PartialTailTokens != 1 || a.ReusedVRAMBlocks != 0 {
		t.Fatalf("first plan %+v", a)
	}
	a.BlockHashes[0] = "external mutation"
	b := p.Plan("abcdefghx", 7)
	if b.ReusedVRAMBlocks != 2 || b.PinnedVRAMBlocks != 1 || b.NewlyAllocatedBlocks != 1 || b.ReusePct != 66.67 {
		t.Fatalf("partial pages cannot be reused: %+v", b)
	}
	c := p.Plan("Abcdefghx", 8)
	if c.ReusedVRAMBlocks != 0 || c.BlockHashes[1] == last {
		t.Fatal("changing a parent did not change its child")
	}
	if p.Plan("", 0).TotalBlocks != 0 || p.Plan("abc", 0).NewlyAllocatedBlocks != 1 {
		t.Fatal("empty or partial prompt miscounted")
	}
}

func TestKVModelIDsAndUTF8(t *testing.T) {
	p, err := ecs.NewKVBlockTablePlanner(2, "café", ecs.ByteTokenizer{})
	coreOK(t, err)
	ids := []uint32{0, 257, 0xff01, 0xffffffff, 9}
	expected := fmt.Sprintf("%x", sha256.Sum256([]byte("ecs-kv-rootcafé")))
	if expected != p.RootHash() {
		t.Fatal("salt was lost")
	}
	hashes := p.HashBlocks(ids)
	if len(hashes) != 2 {
		t.Fatalf("got %d complete blocks", len(hashes))
	}
	for i, h := range hashes {
		sum := sha256.New()
		fmt.Fprint(sum, expected)
		coreOK(t, binary.Write(sum, binary.LittleEndian, ids[i*2:i*2+2]))
		expected = fmt.Sprintf("%x", sum.Sum(nil))
		if expected != h {
			t.Fatalf("block %d got %s, want %s", i, h, expected)
		}
	}
	if p.PlanTokens(ids, 4).ReusedVRAMBlocks != 0 {
		t.Fatal("stateless hash changed previous plan")
	}
	if !slices.Equal(p.BlockHashes("é😀"), p.HashBlocks([]uint32{195, 169, 240, 159, 152, 128})) {
		t.Fatal("byte tokenizer did not preserve UTF-8")
	}
}
