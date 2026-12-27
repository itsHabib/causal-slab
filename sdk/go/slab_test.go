package ecs_test

import (
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"testing"

	ecs "github.com/itsHabib/causal-slab/sdk/go"
)

func TestSlabStablePrefixAndCompaction(t *testing.T) {
	s, err := ecs.NewSlab(4096, 16, "tenant", ecs.ByteTokenizer{})
	coreOK(t, err)
	coreOK(t, s.PinInvariant("access", "require review"))
	f := graphFact(t, s.EpistemicGraph, "path", "before")
	graphFact(t, s.EpistemicGraph, "unchanged", strings.Repeat("A", 128))
	graphClaim(t, s.EpistemicGraph, "prior", f.Ref())
	coreOK(t, s.RuleOut("pool", "full", "idle"))
	a, err := s.Pack("query α")
	coreOK(t, err)
	if len(a.L0)%16 != 0 || len(a.L1)%16 != 0 || len(a.PrefixHashes) != (len(a.L0)+len(a.L1))/16 ||
		!strings.Contains(a.Prompt, "statement prior") || !strings.Contains(a.L0, "require review") {
		t.Fatalf("bad initial snapshot %+v", a)
	}
	graphFact(t, s.EpistemicGraph, "path", "after")
	b, err := s.Pack("query β")
	coreOK(t, err)
	if !slices.Equal(a.PrefixHashes, b.PrefixHashes) || b.KV.PinnedVRAMBlocks != len(b.PrefixHashes) ||
		!strings.HasPrefix(b.Prompt, a.L0+a.L1) || !strings.Contains(b.Delta, "SUPERSEDES path@r1 -> r2") ||
		strings.Contains(b.Prompt, "statement prior") || !strings.Contains(b.Prompt, "[STALE_INVALIDATED] prior") ||
		!strings.Contains(b.Prompt, "trace=idle") || b.KV.TotalTokens != len(b.Prompt) {
		t.Fatalf("bad delta %+v", b)
	}
	for i := 0; i < 32; i++ {
		c, err := s.Pack("next")
		coreOK(t, err)
		if c.Compacted {
			if c.L0 != a.L0 || c.Delta != "" || strings.Contains(c.Prompt, "before") || !strings.Contains(c.L1, "after") {
				t.Fatalf("bad compacted slab %+v", c)
			}
			return
		}
	}
	t.Fatal("never reclaimed superseded bytes")
}

func TestSlabReclaimsPaddingBeforeBudgetFailure(t *testing.T) {
	s, err := ecs.NewSlab(96, 32, "", ecs.ByteTokenizer{})
	coreOK(t, err)
	graphFact(t, s.EpistemicGraph, "a", "x")
	_, err = s.Pack("")
	coreOK(t, err)
	graphFact(t, s.EpistemicGraph, "b", "y")
	next, err := s.Pack("")
	coreOK(t, err)
	if !next.Compacted || len(next.Prompt) > 96 || !strings.Contains(next.L1, "[b@r1]") {
		t.Fatalf("unused page padding should fit the second fact: %+v", next)
	}
}

func TestSlabKeepsFittingDeltaIfRebuildNeedsAnotherPage(t *testing.T) {
	s, err := ecs.NewSlab(160, 64, "", ecs.ByteTokenizer{})
	coreOK(t, err)
	graphFact(t, s.EpistemicGraph, "a", "x")
	graphFact(t, s.EpistemicGraph, "b", strings.Repeat("y", 47))
	_, err = s.Pack("")
	coreOK(t, err)
	graphFact(t, s.EpistemicGraph, "a", "xx")
	// The live facts grow from 64 to 65 bytes. A rebuilt L1 would take
	// two pages, even though the original page and the delta still fit.
	for range 16 {
		turn, err := s.Pack("")
		coreOK(t, err)
		if turn.Compacted || len(turn.Prompt) > 160 || !strings.Contains(turn.Delta, "xx") {
			t.Fatalf("lost fitting delta: %+v", turn)
		}
	}
}

func TestSlabFailedPackLeavesPreviousPlanIntact(t *testing.T) {
	if _, err := ecs.NewSlab(0, 8, ""); err == nil {
		t.Fatal("accepted zero budget")
	}
	s, err := ecs.NewSlab(160, 8, "", ecs.ByteTokenizer{})
	coreOK(t, err)
	graphFact(t, s.EpistemicGraph, "f", "abc")
	first, err := s.Pack("hello")
	coreOK(t, err)
	if _, err = s.Pack(strings.Repeat("x", 200)); !errors.Is(err, ecs.ErrBudgetExceeded) {
		t.Fatalf("overflow: %v", err)
	}
	next, err := s.Pack("hello")
	coreOK(t, err)
	if next.Prompt != first.Prompt || next.KV.ReusedVRAMBlocks != len(first.KV.BlockHashes) {
		t.Fatal("failed pack advanced state")
	}
}

func TestConcurrentObservationsAndSnapshots(t *testing.T) {
	s, err := ecs.NewSlab(32768, 32, "")
	coreOK(t, err)
	var wg sync.WaitGroup
	for i := 0; i < 32; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			f, err := s.ObserveFact(fmt.Sprintf("f%d", i), "before")
			if err != nil {
				t.Error(err)
				return
			}
			if _, err = s.DeriveClaim(fmt.Sprintf("c%d", i), "old", f.Ref()); err != nil {
				t.Error(err)
				return
			}
			if _, err = s.Pack("query"); err != nil {
				t.Error(err)
				return
			}
			if _, err = s.ObserveFact(f.ID, "after"); err != nil {
				t.Error(err)
				return
			}
			if _, err = s.Handover("next", 4096); err != nil {
				t.Error(err)
				return
			}
			s.Snapshot()
			s.SpeculativeWaves()
		}(i)
	}
	wg.Wait()
	if n := len(s.StaleCone()); n != 32 {
		t.Fatalf("expected 32 stale claims, got %d", n)
	}
}
