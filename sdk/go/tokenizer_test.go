package ecs_test

import (
	"encoding/json"
	"errors"
	"os"
	"slices"
	"strings"
	"testing"
	"unicode/utf8"

	ecs "github.com/itsHabib/causal-slab/sdk/go"
)

// A lossless model stand-in with a token that can cross a slab boundary.
func joinNewline(text string) []uint32 {
	var ids []uint32
	for text != "" {
		if strings.HasPrefix(text, "\n[") {
			ids = append(ids, 0xffffffff)
			text = text[2:]
			continue
		}
		r, n := utf8.DecodeRuneInString(text)
		ids = append(ids, uint32(r))
		text = text[n:]
	}
	return ids
}

func TestTokenizerGolden(t *testing.T) {
	raw, err := os.ReadFile("testdata/tokenizer.json")
	coreOK(t, err)
	var cases []struct {
		Codec, Text, Salt string
		Size              int
		IDs               []uint32
		Hashes            []string
	}
	coreOK(t, json.Unmarshal(raw, &cases))
	for _, c := range cases {
		var codec ecs.Tokenizer = ecs.CodeTokenizer{}
		var options []ecs.Tokenizer
		switch c.Codec {
		case "code-v1":
			// Exercise the actual default.
		case "byte":
			codec = ecs.ByteTokenizer{}
			options = []ecs.Tokenizer{codec}
		case "join-newline":
			codec = ecs.TokenizerFunc(joinNewline)
			options = []ecs.Tokenizer{codec}
		default:
			t.Fatalf("unknown fixture codec %q", c.Codec)
		}
		p, err := ecs.NewKVBlockTablePlanner(c.Size, c.Salt, options...)
		coreOK(t, err)
		plan := p.Plan(c.Text, 0)
		if !slices.Equal(codec.Encode(c.Text), c.IDs) || !slices.Equal(plan.BlockHashes, c.Hashes) ||
			!slices.Equal(p.BlockHashes(c.Text), c.Hashes) || plan.TotalTokens != len(c.IDs) ||
			plan.PartialTailTokens != len(c.IDs)%c.Size {
			t.Fatalf("%s %q: IDs %v, plan %+v", c.Codec, c.Text, codec.Encode(c.Text), plan)
		}
	}
}

func TestCodeSlabBudgetAndAlignment(t *testing.T) {
	codec := ecs.CodeTokenizer{}
	s, err := ecs.NewSlab(96, 16, "")
	coreOK(t, err)
	graphFact(t, s.EpistemicGraph, "a", strings.Repeat("hello", 40)+" 🦊")
	b, err := s.Pack("Read")
	coreOK(t, err)
	prefix := codec.Encode(b.L0 + b.L1)
	if len(b.Prompt) <= 96 || b.KV.TotalTokens > 96 || b.KV.TotalTokens != len(codec.Encode(b.Prompt)) ||
		len(codec.Encode(b.L0))%16 != 0 || len(prefix)%16 != 0 || len(b.PrefixHashes)*16 != len(prefix) {
		t.Fatalf("unexpected token budget or prefix %+v", b)
	}
	if _, err := s.Pack(strings.Repeat("☃", 100)); !errors.Is(err, ecs.ErrBudgetExceeded) {
		t.Fatalf("expected overflow, got %v", err)
	}
	again, err := s.Pack("Read")
	coreOK(t, err)
	if again.KV.ReusedVRAMBlocks != len(b.KV.BlockHashes) {
		t.Fatal("rejected prompt changed plan history")
	}
}

func TestCustomCodecFrozenPrefix(t *testing.T) {
	s, err := ecs.NewSlab(1024, 1, "", ecs.TokenizerFunc(joinNewline))
	coreOK(t, err)
	graphFact(t, s.EpistemicGraph, "a", "π")
	first, err := s.Pack("hello")
	coreOK(t, err)
	again, err := s.Pack("hello")
	coreOK(t, err)
	stable := len(joinNewline(first.L0+first.L1)) - 1
	if again.KV.TotalTokens != len(joinNewline(first.Prompt)) || len(again.PrefixHashes) != stable ||
		again.KV.PinnedVRAMBlocks != stable || again.KV.ReusedVRAMBlocks != again.KV.TotalTokens {
		t.Fatalf("merged tail counted as frozen: %+v", again)
	}
}

func TestCodecEdges(t *testing.T) {
	for _, opts := range [][]ecs.Tokenizer{{nil}, {ecs.TokenizerFunc(nil)}, {ecs.ByteTokenizer{}, ecs.CodeTokenizer{}}} {
		if _, err := ecs.NewKVBlockTablePlanner(1, "", opts...); err == nil {
			t.Fatal("accepted invalid tokenizer configuration")
		}
	}
	p, err := ecs.NewKVBlockTablePlanner(1, "")
	coreOK(t, err)
	p.Plan("\xff", 1)
	if p.Plan("\ufffd", 1).ReusedVRAMBlocks != 0 {
		t.Fatal("invalid byte aliased a valid Unicode scalar")
	}
}
