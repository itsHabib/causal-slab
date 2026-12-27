package ecs

import (
	"errors"
	"fmt"
	"slices"
	"strings"
	"unicode/utf8"
)

// PromptBundle separates the page-aligned frozen prefix from edits, claims
// and the query. PrefixHashes are the routing key independent of that suffix.
type PromptBundle struct {
	Prompt       string
	L0           string
	L1           string
	Delta        string
	PrefixHashes []string
	KV           KVBlockPlan
	Compacted    bool
}

type liveRecord struct {
	rev  int
	size int
}

// Slab pairs a revision-pinned graph with a page-aligned L0 invariant prefix,
// L1 fact snapshot and append-only changes. Construct it with NewSlab or Open.
type Slab struct {
	*EpistemicGraph
	store               *slabStore
	cacheSalt           string
	budget              int
	planner             *KVBlockTablePlanner
	snapshot            string
	delta               string
	live                map[string]liveRecord
	deadBytes           int
	cumulativeDeadBytes int
}

// NewSlab uses the given UTF-8 byte budget, tokens per page and cache salt.
func NewSlab(budgetTokens, pageSize int, cacheSalt string) (*Slab, error) {
	if budgetTokens <= 0 {
		return nil, errors.New("ecs: budget must be positive")
	}
	planner, err := NewKVBlockTablePlanner(pageSize, cacheSalt)
	if err != nil {
		return nil, err
	}
	return &Slab{EpistemicGraph: NewEpistemicGraph(), budget: budgetTokens, planner: planner, cacheSalt: cacheSalt}, nil
}

func (s *Slab) aligned(text string) string {
	if rem := len(text) % s.planner.blockSize; rem != 0 {
		return text + strings.Repeat(" ", s.planner.blockSize-rem)
	}
	return text
}

func (s *Slab) footer(query string) string {
	var b strings.Builder
	var stale []string
	for _, c := range byID(s.claims) {
		if c.Status == ClaimValid {
			b.WriteString(c.line())
		} else {
			stale = append(stale, c.ID)
		}
	}
	for _, r := range byID(s.ruledOut) {
		b.WriteString(r.line())
	}
	if len(stale) > 0 {
		fmt.Fprintf(&b, "[STALE_INVALIDATED] %s\n", strings.Join(stale, ","))
	}
	if query != "" {
		b.WriteString("[QUERY]\n")
		b.WriteString(query)
	}
	return b.String()
}

func appendFact(b *strings.Builder, f FactNode, previous int) liveRecord {
	start := b.Len()
	if previous > 0 {
		fmt.Fprintf(b, "[SUPERSEDES %s@r%d -> r%d]\n", f.ID, previous, f.Rev)
	} else {
		fmt.Fprintf(b, "[%s@r%d]\n", f.ID, f.Rev)
	}
	b.WriteString(f.Content)
	b.WriteByte('\n')
	return liveRecord{rev: f.Rev, size: b.Len() - start}
}

// Pack snapshots the latest graph. Subsequent fact edits append SUPERSEDES
// records until the cumulative cost of reading dead bytes reaches one live
// rewrite, or the budget requires an earlier compaction. If the live prompt
// still does not fit, Pack returns ErrBudgetExceeded without advancing state.
func (s *Slab) Pack(query string) (PromptBundle, error) {
	if s.store != nil {
		return durableWrite(s, func(tx *Slab) (PromptBundle, error) { return tx.Pack(query) })
	}
	if !utf8.ValidString(query) {
		return PromptBundle{}, errors.New("ecs: query is not UTF-8")
	}
	// The graph lock also serializes turn bookkeeping and planner updates.
	s.mu.Lock()
	defer s.mu.Unlock()

	var rules strings.Builder
	rules.WriteString("Later SUPERSEDES records replace earlier fact revisions.\n")
	for _, i := range byID(s.invariants) {
		rules.WriteString(i.line())
	}
	l0, footer := s.aligned(rules.String()), s.footer(query)
	facts := byID(s.facts)
	live := make(map[string]liveRecord, len(facts))
	dead, liveBytes := s.deadBytes, 0
	var changes strings.Builder
	for _, f := range facts {
		record := s.live[f.ID]
		if record.rev != f.Rev {
			dead += record.size
			record = appendFact(&changes, f, record.rev)
		}
		live[f.ID] = record
		liveBytes += record.size
	}
	tax := s.cumulativeDeadBytes + dead
	l1, delta := s.snapshot, s.delta+changes.String()
	needsSpace := len(l0)+len(l1)+len(delta)+len(footer) > s.budget
	initial := len(s.live) == 0
	// Even a newly appended fact can fit in the snapshot's former padding.
	compact := !initial && ((dead > 0 && tax >= liveBytes) || (needsSpace && len(delta) > 0))
	if initial || compact {
		var snapshot strings.Builder
		rebuilt := make(map[string]liveRecord, len(facts))
		for _, f := range facts {
			rebuilt[f.ID] = appendFact(&snapshot, f, 0)
		}
		candidate := s.aligned(snapshot.String())
		if !initial && !needsSpace && len(l0)+len(candidate)+len(footer) > s.budget {
			// Padding a newly enlarged snapshot can take an extra page.
			// Keep the still-fitting delta layout and its original sizes.
			compact = false
		} else {
			live, l1, delta = rebuilt, candidate, ""
			dead, tax = 0, 0
		}
	}
	n := len(l0) + len(l1) + len(delta) + len(footer)
	if n > s.budget {
		return PromptBundle{}, fmt.Errorf("%w: packed prompt needs %d bytes, have %d", ErrBudgetExceeded, n, s.budget)
	}
	s.dirty = true
	s.snapshot, s.delta, s.live = l1, delta, live
	s.deadBytes, s.cumulativeDeadBytes = dead, tax
	prompt := l0 + l1 + delta + footer
	frozen := len(l0) + len(l1)
	plan := s.planner.Plan(prompt, frozen)
	return PromptBundle{
		Prompt: prompt, L0: l0, L1: l1, Delta: delta, Compacted: compact, KV: plan,
		PrefixHashes: slices.Clone(plan.BlockHashes[:frozen/plan.BlockSize]),
	}, nil
}
