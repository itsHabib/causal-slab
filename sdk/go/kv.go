package ecs

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math"
	"slices"
	"sync"
)

func digest(text string) string {
	sum := sha256.Sum256([]byte(text))
	return hex.EncodeToString(sum[:])
}

// KVBlockPlan accounts for full reusable blocks and any partial tail.
// Reuse is the matching prefix of the previous plan, not a VRAM measurement.
type KVBlockPlan struct {
	BlockSize            int      `json:"block_size"`
	TotalTokens          int      `json:"total_tokens"`
	TotalBlocks          int      `json:"total_blocks"`
	BlockHashes          []string `json:"block_hashes"`
	PartialTailTokens    int      `json:"partial_tail_tokens"`
	PinnedVRAMBlocks     int      `json:"pinned_vram_blocks"`
	ReusedVRAMBlocks     int      `json:"reused_vram_blocks"`
	NewlyAllocatedBlocks int      `json:"newly_allocated_blocks"`
	ReusePct             float64  `json:"reuse_pct"`
}

// KVBlockTablePlanner is a chain of SHA-256 block IDs scoped to a cache salt.
// Create one with NewKVBlockTablePlanner per prompt stream.
type KVBlockTablePlanner struct {
	blockSize int
	rootHash  string
	tokenizer Tokenizer
	mu        sync.Mutex
	previous  []string
}

// NewKVBlockTablePlanner defaults to CodeTokenizer. Pass ByteTokenizer{} to
// reproduce byte plans, or a Tokenizer for the model that will serve the prompt.
func NewKVBlockTablePlanner(blockSize int, cacheSalt string, tokenizers ...Tokenizer) (*KVBlockTablePlanner, error) {
	if blockSize < 1 || blockSize > 65536 {
		return nil, fmt.Errorf("ecs: block size %d outside [1, 65536]", blockSize)
	}
	var tokenizer Tokenizer = CodeTokenizer{}
	if len(tokenizers) != 0 {
		if len(tokenizers) != 1 || tokenizers[0] == nil {
			return nil, fmt.Errorf("ecs: expected a single non-nil tokenizer")
		}
		tokenizer = tokenizers[0]
		if f, ok := tokenizer.(TokenizerFunc); ok && f == nil {
			return nil, fmt.Errorf("ecs: nil tokenizer function")
		}
	}
	return &KVBlockTablePlanner{blockSize: blockSize, rootHash: digest("ecs-kv-root" + cacheSalt), tokenizer: tokenizer}, nil
}

// RootHash returns the seed for the first block.
func (p *KVBlockTablePlanner) RootHash() string { return p.rootHash }

// BlockHashes hashes complete blocks with the chosen tokenizer without
// advancing the plan.
func (p *KVBlockTablePlanner) BlockHashes(prompt string) []string {
	return p.HashBlocks(p.tokenizer.Encode(prompt))
}

// HashBlocks hashes supplied model token IDs without advancing the plan.
func (p *KVBlockTablePlanner) HashBlocks(tokens []uint32) []string {
	hashes := make([]string, len(tokens)/p.blockSize)
	if len(hashes) == 0 {
		return hashes
	}
	// The wire format uses the previous lowercase HEX digest as 64 ASCII
	// bytes, followed by one little-endian uint32 per token (even for bytes).
	const parentLen = 2 * sha256.Size
	block := make([]byte, parentLen+4*p.blockSize)
	copy(block, p.rootHash)
	for i := range hashes {
		for j := 0; j < p.blockSize; j++ {
			binary.LittleEndian.PutUint32(block[parentLen+4*j:], tokens[i*p.blockSize+j])
		}
		sum := sha256.Sum256(block)
		hex.Encode(block[:parentLen], sum[:])
		hashes[i] = string(block[:parentLen])
	}
	return hashes
}

// Plan compares a tokenized prompt to the last plan. Only matching full
// blocks wholly within frozenTokens are counted as pinned.
func (p *KVBlockTablePlanner) Plan(prompt string, frozenTokens int) KVBlockPlan {
	return p.PlanTokens(p.tokenizer.Encode(prompt), frozenTokens)
}

// PlanTokens is Plan for pre-tokenized model inputs.
func (p *KVBlockTablePlanner) PlanTokens(tokens []uint32, frozenTokens int) KVBlockPlan {
	return p.plan(p.HashBlocks(tokens), len(tokens), frozenTokens)
}

func (p *KVBlockTablePlanner) plan(hashes []string, n, frozen int) KVBlockPlan {
	p.mu.Lock()
	defer p.mu.Unlock()
	reused := 0
	for reused < len(hashes) && reused < len(p.previous) && p.previous[reused] == hashes[reused] {
		reused++
	}
	p.previous = slices.Clone(hashes)
	blocks, tail := len(hashes), n%p.blockSize
	if tail > 0 {
		blocks++
	}
	var pct float64
	if blocks > 0 {
		pct = math.RoundToEven(10000*float64(reused)/float64(blocks)) / 100
	}
	return KVBlockPlan{
		BlockSize: p.blockSize, TotalTokens: n, TotalBlocks: blocks, BlockHashes: hashes,
		PartialTailTokens: tail, PinnedVRAMBlocks: min(reused, max(0, frozen/p.blockSize)),
		ReusedVRAMBlocks: reused, NewlyAllocatedBlocks: blocks - reused, ReusePct: pct,
	}
}
