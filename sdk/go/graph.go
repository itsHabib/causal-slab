package ecs

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/bits"
	"slices"
	"strings"
	"sync"
	"time"
	"unicode/utf8"
)

const (
	ClaimValid = "VALID"
	ClaimStale = "STALE"
)

// ErrStaleRevision means an input read by a previous observer is no longer valid.
var ErrStaleRevision = errors.New("ecs: stale dependency")

// Revision pins an observation to the exact input a caller read. Its JSON
// representation is the [id, revision] pair used by the service.
type Revision struct {
	ID  string
	Rev int
}

func (r Revision) MarshalJSON() ([]byte, error) {
	if !validNodeID(r.ID) || r.Rev < 1 {
		return nil, fmt.Errorf("ecs: invalid revision %q@r%d", r.ID, r.Rev)
	}
	return json.Marshal([2]any{r.ID, r.Rev})
}

func (r *Revision) UnmarshalJSON(data []byte) error {
	var pair []json.RawMessage
	if err := json.Unmarshal(data, &pair); err != nil {
		return err
	}
	if len(pair) != 2 {
		return errors.New("ecs: revision needs [id, revision]")
	}
	var v Revision
	if err := json.Unmarshal(pair[0], &v.ID); err != nil {
		return err
	}
	if err := json.Unmarshal(pair[1], &v.Rev); err != nil {
		return err
	}
	if !validNodeID(v.ID) || v.Rev < 1 {
		return errors.New("ecs: invalid revision")
	}
	*r = v
	return nil
}

// FactNode is a snapshot of observed content at one revision.
type FactNode struct {
	ID         string `json:"id"`
	Rev        int    `json:"rev"`
	Content    string `json:"content"`
	SourceHash string `json:"source_hash"`
}

func (f FactNode) Ref() Revision { return Revision{f.ID, f.Rev} }

// InvariantNode is a constraint that cannot be evicted to meet a budget.
type InvariantNode struct {
	ID            string `json:"id"`
	Rev           int    `json:"rev"`
	PredicateDesc string `json:"predicate_desc"`
	PinHash       string `json:"pin_hash"`
}

func (i InvariantNode) Ref() Revision { return Revision{i.ID, i.Rev} }

// DerivedClaimNode depends on the exact revisions in Requires. Check Status
// when inspecting a claim because stale claims remain visible in the graph.
type DerivedClaimNode struct {
	ID       string     `json:"id"`
	Rev      int        `json:"rev"`
	Claim    string     `json:"claim"`
	Requires []Revision `json:"requires"`
	Status   string     `json:"status,omitempty"`
}

func (c DerivedClaimNode) Ref() Revision { return Revision{c.ID, c.Rev} }

func (c DerivedClaimNode) clone() DerivedClaimNode {
	c.Requires = slices.Clone(c.Requires)
	return c
}

// RuledOut records a dead end and the observation that falsified it.
type RuledOut struct {
	ID              string     `json:"id"`
	Rev             int        `json:"rev"`
	Description     string     `json:"description"`
	FalsifyingTrace string     `json:"falsifying_trace"`
	EvidenceRefs    []Revision `json:"evidence_refs"`
}

type bitset []uint64

func (b bitset) has(i int) bool {
	return i/64 < len(b) && b[i/64]&(uint64(1)<<(i%64)) != 0
}

func (b bitset) set(i int) bitset {
	for len(b) <= i/64 {
		b = append(b, 0)
	}
	b[i/64] |= uint64(1) << (i % 64)
	return b
}

func (b bitset) count() int {
	n := 0
	for _, word := range b {
		n += bits.OnesCount64(word)
	}
	return n
}

func (b bitset) each(visit func(int)) {
	for i, word := range b {
		for ; word != 0; word &= word - 1 {
			visit(64*i + bits.TrailingZeros64(word))
		}
	}
}

// PackedDAG is the reverse dependency index shared by local invalidation and
// replicated shards. Bit i represents claims[i] in the constructor input.
type PackedDAG struct {
	ids      []string
	index    map[string]int
	children map[string]bitset
}

// NewPackedDAG indexes a snapshot in caller-supplied order. Dependencies
// outside claims are roots. It checks topology, not revision freshness.
func NewPackedDAG(claims []DerivedClaimNode) (*PackedDAG, error) {
	d := &PackedDAG{}
	for _, c := range claims {
		if _, ok := d.index[c.ID]; ok || !validNodeID(c.ID) {
			return nil, fmt.Errorf("ecs: duplicate or invalid claim id %q", c.ID)
		}
		if err := d.replace(DerivedClaimNode{}, c); err != nil {
			return nil, err
		}
	}
	return d, nil
}

// Descendants returns the transitive dependent claims as low-bit-first
// uint64 words. The result belongs to the caller and excludes the root.
func (d *PackedDAG) Descendants(id string) []uint64 {
	mask := make(bitset, (len(d.ids)+63)/64)
	queue := []string{id}
	for head := 0; head < len(queue); head++ {
		for wi, word := range d.children[queue[head]] {
			fresh := word &^ mask[wi]
			mask[wi] |= fresh
			for ; fresh != 0; fresh &= fresh - 1 {
				queue = append(queue, d.ids[64*wi+bits.TrailingZeros64(fresh)])
			}
		}
	}
	return mask
}

func (d *PackedDAG) replace(old, c DerivedClaimNode) error {
	// Adding parent -> c closes a cycle exactly when c already reaches parent.
	var downstream bitset
	if len(d.children[c.ID]) > 0 {
		downstream = d.Descendants(c.ID)
	}
	for _, ref := range c.Requires {
		i, known := d.index[ref.ID]
		if !validNodeID(ref.ID) || ref.ID == c.ID || known && downstream.has(i) {
			return fmt.Errorf("ecs: invalid or cyclic dependency %q -> %q", ref.ID, c.ID)
		}
	}
	if d.index == nil {
		d.index = make(map[string]int)
		d.children = make(map[string]bitset)
	}
	i, exists := d.index[c.ID]
	if !exists {
		i = len(d.ids)
		d.ids = append(d.ids, c.ID)
		d.index[c.ID] = i
	}
	for _, ref := range old.Requires {
		d.children[ref.ID][i/64] &^= uint64(1) << (i % 64)
	}
	for _, ref := range c.Requires {
		d.children[ref.ID] = d.children[ref.ID].set(i)
	}
	return nil
}

// EpistemicGraph stores facts, pinned invariants, falsifications and claims.
// Its zero value is an empty graph.
type EpistemicGraph struct {
	mu sync.RWMutex
	// Set once by Open. Embedded graph writes must use the same journal as Pack.
	owner *Slab
	dirty bool // a staged graph or prompt write in Update
	// Enabled only inside a durable Update. Excludes serialization and I/O.
	invalidationNS map[string]int64
	// Other SDKs also record OPEN and CONFIRMED hypotheses. Their IDs can
	// be pinned and later ruled out, but don't belong in the negative ledger.
	pending    map[string]storedHypothesis
	facts      map[string]FactNode
	invariants map[string]InvariantNode
	ruledOut   map[string]RuledOut
	claims     map[string]DerivedClaimNode
	dag        PackedDAG
}

func NewEpistemicGraph() *EpistemicGraph { return &EpistemicGraph{} }

func validText(s string) bool { return utf8.ValidString(s) && strings.TrimSpace(s) != "" }

func validNodeID(s string) bool {
	return validText(s) && !strings.Contains(s, "@r") && !strings.ContainsAny(s, ",[]|\r\n")
}

func (g *EpistemicGraph) revision(id string) int {
	return max(g.facts[id].Rev, g.invariants[id].Rev, g.claims[id].Rev, g.ruledOut[id].Rev, g.pending[id].Rev)
}

// CurrentRevision reports the latest revision, even if the claim is stale.
func (g *EpistemicGraph) CurrentRevision(id string) (Revision, bool) {
	g.mu.RLock()
	defer g.mu.RUnlock()
	rev := g.revision(id)
	return Revision{id, rev}, rev > 0
}

// Node IDs share a namespace. A writer must match the existing node kind.
func (g *EpistemicGraph) checkID(id string, previous int) error {
	if !validNodeID(id) {
		return errors.New("ecs: expected a valid non-empty UTF-8 id")
	}
	if previous == math.MaxInt {
		return fmt.Errorf("ecs: revision overflow for %q", id)
	}
	if previous != g.revision(id) {
		return fmt.Errorf("ecs: node %q has another kind", id)
	}
	if g.facts == nil {
		g.facts = make(map[string]FactNode)
		g.invariants = make(map[string]InvariantNode)
		g.claims = make(map[string]DerivedClaimNode)
		g.ruledOut = make(map[string]RuledOut)
	}
	return nil
}

func (g *EpistemicGraph) changed(id string) {
	g.dirty = true
	if g.invalidationNS != nil && g.revision(id) > 1 {
		start := time.Now()
		defer func() { g.invalidationNS[id] = time.Since(start).Nanoseconds() }()
	}
	if len(g.dag.children[id]) == 0 {
		return
	}
	bitset(g.dag.Descendants(id)).each(func(i int) {
		c := g.claims[g.dag.ids[i]]
		c.Status = ClaimStale
		g.claims[c.ID] = c
	})
}

// ObserveFact advances the revision only when the content changes. Every
// dependent claim becomes stale in the same atomic write.
func (g *EpistemicGraph) ObserveFact(id, content string) (FactNode, error) {
	if g.owner != nil {
		return durableWrite(g.owner, func(tx *Slab) (FactNode, error) { return tx.ObserveFact(id, content) })
	}
	if content == "" || !utf8.ValidString(content) {
		return FactNode{}, errors.New("ecs: fact needs UTF-8 content")
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	if key, ok := strings.CutPrefix(id, "inv:"); ok && g.invariants[key].Rev > 0 {
		return FactNode{}, errors.New("ecs: fact would shadow an invariant")
	}
	old := g.facts[id]
	if err := g.checkID(id, old.Rev); err != nil {
		return FactNode{}, err
	}
	if old.Content == content {
		return old, nil
	}
	f := FactNode{ID: id, Rev: old.Rev + 1, Content: content, SourceHash: digest(content)}
	g.facts[id] = f
	g.changed(id)
	return f, nil
}

// PinInvariant records a mandatory predicate or revises it in place.
func (g *EpistemicGraph) PinInvariant(id, predicate string) error {
	if g.owner != nil {
		return g.owner.Update(func(tx *Slab) error { return tx.PinInvariant(id, predicate) })
	}
	if !validText(predicate) {
		return errors.New("ecs: invariant needs a predicate")
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.facts["inv:"+id].Rev > 0 {
		return errors.New("ecs: invariant would shadow a fact")
	}
	old := g.invariants[id]
	if err := g.checkID(id, old.Rev); err != nil {
		return err
	}
	if old.PredicateDesc == predicate {
		return nil
	}
	g.invariants[id] = InvariantNode{ID: id, Rev: old.Rev + 1, PredicateDesc: predicate, PinHash: digest(predicate)}
	g.changed(id)
	return nil
}

// RuleOut retains a falsifying trace. Its ID cannot later become a claim.
// Repeated falsifications advance the revision and retain omitted evidence.
// An explicitly empty, non-nil slice discards the prior evidence.
func (g *EpistemicGraph) RuleOut(id, description, trace string, evidence ...Revision) error {
	if g.owner != nil {
		return g.owner.Update(func(tx *Slab) error { return tx.RuleOut(id, description, trace, evidence...) })
	}
	if !validText(trace) || !utf8.ValidString(description) || strings.ContainsAny(description, "\r\n") || strings.Contains(description, " | trace=") {
		return errors.New("ecs: negative memory needs a falsifying trace and single-line UTF-8 description")
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	old := g.ruledOut[id]
	if h, ok := g.pending[id]; ok {
		old = h.RuledOut
	}
	if err := g.checkID(id, old.Rev); err != nil {
		return err
	}
	if description == "" {
		description = old.Description
	}
	if evidence == nil {
		evidence = old.EvidenceRefs
	}
	for _, ref := range evidence {
		if !validNodeID(ref.ID) || ref.Rev < 1 {
			return errors.New("ecs: invalid evidence reference")
		}
	}
	g.ruledOut[id] = RuledOut{
		ID: id, Rev: old.Rev + 1, Description: description, FalsifyingTrace: trace,
		EvidenceRefs: append([]Revision{}, evidence...),
	}
	delete(g.pending, id)
	g.changed(id)
	return nil
}

// DeriveClaim adds or re-verifies a claim. Missing, obsolete or stale pins
// and cycles are rejected before the old claim or its edges are changed.
func (g *EpistemicGraph) DeriveClaim(id, claim string, refs ...Revision) (DerivedClaimNode, error) {
	if g.owner != nil {
		return durableWrite(g.owner, func(tx *Slab) (DerivedClaimNode, error) { return tx.DeriveClaim(id, claim, refs...) })
	}
	if !validText(claim) || strings.ContainsAny(claim, "\r\n") || len(refs) == 0 {
		return DerivedClaimNode{}, errors.New("ecs: claim needs single-line text and dependencies")
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	old := g.claims[id]
	if err := g.checkID(id, old.Rev); err != nil {
		return DerivedClaimNode{}, err
	}
	seen := make(map[string]bool, len(refs))
	requires := make([]Revision, 0, len(refs))
	for _, r := range refs {
		if r.Rev < 1 || g.revision(r.ID) != r.Rev || g.claims[r.ID].Status == ClaimStale || g.ruledOut[r.ID].Rev != 0 {
			return DerivedClaimNode{}, fmt.Errorf("%w: %q@r%d", ErrStaleRevision, r.ID, r.Rev)
		}
		if !seen[r.ID] {
			requires = append(requires, r)
			seen[r.ID] = true
		}
	}
	c := DerivedClaimNode{ID: id, Rev: old.Rev + 1, Claim: claim, Requires: requires, Status: ClaimValid}
	if err := g.dag.replace(old, c); err != nil {
		return DerivedClaimNode{}, err
	}
	g.claims[id] = c
	g.changed(id)
	return c.clone(), nil
}

// Claim returns an isolated snapshot, including stale status.
func (g *EpistemicGraph) Claim(id string) (DerivedClaimNode, bool) {
	g.mu.RLock()
	defer g.mu.RUnlock()
	c, ok := g.claims[id]
	return c.clone(), ok
}

func byID[T any](items map[string]T) []T {
	ids := make([]string, 0, len(items))
	for id := range items {
		ids = append(ids, id)
	}
	slices.Sort(ids)
	result := make([]T, len(ids))
	for i, id := range ids {
		result[i] = items[id]
	}
	return result
}

// Snapshot copies one consistent graph revision. Each slice is sorted by ID.
func (g *EpistemicGraph) Snapshot() (facts []FactNode, claims []DerivedClaimNode, invariants []InvariantNode) {
	facts, claims, invariants, _ = g.SnapshotWithRuledOut()
	return facts, claims, invariants
}

// SnapshotWithRuledOut also copies negative memory in the same read,
// so a replica can fingerprint all four node types atomically.
func (g *EpistemicGraph) SnapshotWithRuledOut() (facts []FactNode, claims []DerivedClaimNode, invariants []InvariantNode, ruledOut []RuledOut) {
	g.mu.RLock()
	defer g.mu.RUnlock()
	claims = byID(g.claims)
	for i, c := range claims {
		claims[i] = c.clone()
	}
	return byID(g.facts), claims, byID(g.invariants), g.ledger()
}

func (g *EpistemicGraph) ledger() []RuledOut {
	items := byID(g.ruledOut)
	for i, r := range items {
		items[i].EvidenceRefs = slices.Clone(r.EvidenceRefs)
	}
	return items
}

// SpeculativeWaves groups stale claims by topological depth. Members of one
// wave can be checked together once earlier waves have been verified.
func (g *EpistemicGraph) SpeculativeWaves() [][]string {
	g.mu.RLock()
	defer g.mu.RUnlock()
	var stale bitset
	for i, id := range g.dag.ids {
		if g.claims[id].Status == ClaimStale {
			stale = stale.set(i)
		}
	}
	// Kahn's algorithm restricted to the stale subgraph. Count only stale
	// parents. A diamond join must wait for *both* branches.
	degrees := make([]int, len(g.dag.ids))
	ready := make([]int, 0, stale.count())
	stale.each(func(i int) {
		for _, r := range g.claims[g.dag.ids[i]].Requires {
			if g.claims[r.ID].Status == ClaimStale {
				degrees[i]++
			}
		}
		if degrees[i] == 0 {
			ready = append(ready, i)
		}
	})
	waves := [][]string{}
	for len(ready) > 0 {
		wave := make([]string, 0, len(ready))
		var next []int
		for _, i := range ready {
			id := g.dag.ids[i]
			wave = append(wave, id)
			g.dag.children[id].each(func(j int) {
				if stale.has(j) {
					degrees[j]--
					if degrees[j] == 0 {
						next = append(next, j)
					}
				}
			})
		}
		slices.Sort(wave)
		waves = append(waves, wave)
		ready = next
	}
	return waves
}

// StaleCone returns all transitively invalidated claims in wave order.
func (g *EpistemicGraph) StaleCone() []string {
	ids := []string{}
	for _, wave := range g.SpeculativeWaves() {
		ids = append(ids, wave...)
	}
	return ids
}
