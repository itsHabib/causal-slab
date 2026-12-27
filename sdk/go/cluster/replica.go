package cluster

import (
	"cmp"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
	"sync"
	"unicode/utf8"

	ecs "github.com/itsHabib/causal-slab/sdk/go"
)

// InvalidationGossip is cumulative. Words are 16-digit lowercase hex uint64s
// so JSON intermediaries can preserve all bits. Sorted claim IDs come first,
// then sorted fact IDs. Bit i is bit i%64 of word i/64, low bit first.
type InvalidationGossip struct {
	SlabID    string   `json:"slab_id"`
	GraphHash string   `json:"graph_hash"`
	Epoch     uint64   `json:"epoch"`
	Words     []string `json:"words"`
}

// ShardReplica keeps a frozen graph snapshot and accumulates invalidations.
// Use one writer per generation. Gossip must come from a trusted link.
// Carry the latest writer epoch on every read or fence replicas before
// serving reads. An isolated replica cannot infer a write.
type ShardReplica struct {
	mu                sync.RWMutex
	slabID, graphHash string
	writer            bool
	epoch, floor      uint64
	dag               *ecs.PackedDAG
	claims            []ecs.DerivedClaimNode
	index             map[string]int
	words             []uint64
}

// graphHash uses the same length-prefixed UTF-8 fields as ecs.cluster.
func graphHash(facts []ecs.FactNode, claims []ecs.DerivedClaimNode, invariants []ecs.InvariantNode, ledger []ecs.RuledOut) string {
	h := sha256.New()
	h.Write([]byte("ecs-shard-v1"))
	add := func(fields ...any) {
		for _, field := range fields {
			s := fmt.Sprint(field)
			fmt.Fprintf(h, "%d:%s", len(s), s)
		}
	}
	for _, f := range facts {
		add("fact", f.ID, f.Rev, f.SourceHash)
	}
	for _, inv := range invariants {
		add("invariant", inv.ID, inv.Rev, inv.PinHash)
	}
	addRefs := func(revs []ecs.Revision) {
		add(len(revs))
		refs := slices.Clone(revs)
		slices.SortFunc(refs, func(a, b ecs.Revision) int {
			return cmp.Or(cmp.Compare(a.ID, b.ID), cmp.Compare(a.Rev, b.Rev))
		})
		for _, ref := range refs {
			add(ref.ID, ref.Rev)
		}
	}
	for _, r := range ledger {
		add("hypothesis", r.ID, r.Rev, "FALSIFIED", r.Description, r.FalsifyingTrace)
		addRefs(r.EvidenceRefs)
	}
	for _, c := range claims {
		add("claim", c.ID, c.Rev, c.Status, c.Claim)
		addRefs(c.Requires)
	}
	return hex.EncodeToString(h.Sum(nil))
}

func mark(words []uint64, i int) {
	words[i/64] |= 1 << uint(i%64)
}

func marked(words []uint64, i int) bool {
	return words[i/64]&(1<<uint(i%64)) != 0
}

func validSlabSegment(id string) bool {
	return utf8.ValidString(id) && strings.TrimSpace(id) != "" && id != "." && id != ".." && !strings.ContainsAny(id, "/\\")
}

// NewShardReplica copies a snapshot. All replicas for one generation must
// start with the same slabID and graph. Install a new generation with a
// fresh slabID after re-verifying claims.
func NewShardReplica(slabID string, graph *ecs.EpistemicGraph, writer bool) (*ShardReplica, error) {
	if graph == nil || !validSlabSegment(slabID) {
		return nil, errors.New("cluster: expected a graph and a non-empty slab ID path segment")
	}
	facts, claims, invariants, ledger := graph.SnapshotWithRuledOut()
	size := len(facts) + len(claims)
	if size > 4096 {
		return nil, errors.New("cluster: replica exceeds 4096 nodes")
	}
	dag, err := ecs.NewPackedDAG(claims)
	if err != nil {
		return nil, err
	}
	r := &ShardReplica{
		slabID: slabID, graphHash: graphHash(facts, claims, invariants, ledger), writer: writer,
		dag: dag, claims: claims, index: make(map[string]int, size), words: make([]uint64, (size+63)/64),
	}
	for i, c := range claims {
		r.index[c.ID] = i
		if c.Status == ecs.ClaimStale {
			mark(r.words, i)
			r.markDescendants(c.ID)
		}
	}
	for i, f := range facts {
		r.index[f.ID] = len(claims) + i
	}
	return r, nil
}

func (r *ShardReplica) markDescendants(id string) {
	for i, w := range r.dag.Descendants(id) {
		r.words[i] |= w
	}
}

// Epoch returns the latest applied epoch, initially zero.
func (r *ShardReplica) Epoch() uint64 {
	r.mu.RLock()
	defer r.mu.RUnlock()
	return r.epoch
}

// Fence raises the minimum readable epoch even before gossip arrives.
func (r *ShardReplica) Fence(epoch uint64) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.floor = max(r.floor, epoch)
}

// Invalidate marks a fact's entire transitive cone on the writer and returns
// a detached packet. Deliver the packet to each replica with Apply.
func (r *ShardReplica) Invalidate(factID string) (InvalidationGossip, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	i, ok := r.index[factID]
	if !r.writer || !ok || i < len(r.claims) || r.epoch == math.MaxUint64 {
		return InvalidationGossip{}, errors.New("cluster: invalid writer, fact or epoch")
	}
	if r.epoch < r.floor {
		return InvalidationGossip{}, ecs.ErrStaleEpoch
	}
	mark(r.words, i)
	r.markDescendants(factID)
	r.epoch++
	p := InvalidationGossip{SlabID: r.slabID, GraphHash: r.graphHash, Epoch: r.epoch, Words: make([]string, len(r.words))}
	for j, w := range r.words {
		p.Words[j] = fmt.Sprintf("%016x", w)
	}
	return p, nil
}

// validMask checks the complete causal closure, including every intermediate
// claim. A truncated bitmap must never advance the replica epoch.
func (r *ShardReplica) validMask(words []uint64, epoch uint64) bool {
	if n := len(r.index) % 64; n != 0 && words[len(words)-1]>>n != 0 {
		return false
	}
	for i, w := range words {
		if r.words[i]&^w != 0 {
			return false
		}
	}
	var newRoots uint64
	anyRoot := false
	for i := len(r.claims); i < len(r.index); i++ {
		if marked(words, i) {
			anyRoot = true
			if !marked(r.words, i) {
				newRoots++
			}
		}
	}
	if !anyRoot || newRoots > epoch-r.epoch {
		return false
	}
	for i, c := range r.claims {
		stale := c.Status == ecs.ClaimStale
		for _, dep := range c.Requires {
			if j, ok := r.index[dep.ID]; ok && marked(words, j) {
				stale = true
				break
			}
		}
		if stale != marked(words, i) {
			return false
		}
	}
	return true
}

// Apply installs cumulative gossip from the same graph generation. False
// with a nil error means this packet was a duplicate or an older delivery.
func (r *ShardReplica) Apply(p InvalidationGossip) (bool, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.writer || p.SlabID != r.slabID || p.GraphHash != r.graphHash || p.Epoch == 0 || len(p.Words) != len(r.words) {
		return false, errors.New("cluster: wrong replica, graph generation or gossip shape")
	}
	if p.Epoch < r.epoch {
		return false, nil
	}
	words := make([]uint64, len(p.Words))
	for i, encoded := range p.Words {
		w, err := strconv.ParseUint(encoded, 16, 64)
		if err != nil || !lowerHex(encoded, 16) {
			return false, errors.New("cluster: invalid gossip word")
		}
		words[i] = w
	}
	if p.Epoch == r.epoch {
		if !slices.Equal(words, r.words) {
			return false, errors.New("cluster: conflicting packets at the same epoch")
		}
		return false, nil
	}
	if !r.validMask(words, p.Epoch) {
		return false, errors.New("cluster: regressive or incomplete invalidation bitmap")
	}
	r.words, r.epoch = words, p.Epoch
	return true, nil
}

// ReadClaim returns a valid claim and applied epoch from the same snapshot.
// A lagging replica returns ecs.ErrStaleEpoch. An invalidated claim returns
// ecs.ErrStaleClaim, even if the caller did not request an epoch.
func (r *ShardReplica) ReadClaim(claimID string, minEpoch uint64) (*ecs.ClaimRead, error) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	if r.epoch < max(r.floor, minEpoch) {
		return nil, ecs.ErrStaleEpoch
	}
	i, ok := r.index[claimID]
	if !ok || i >= len(r.claims) {
		return nil, errors.New("cluster: unknown claim")
	}
	if marked(r.words, i) {
		return nil, ecs.ErrStaleClaim
	}
	c := r.claims[i]
	c.Requires = slices.Clone(c.Requires)
	return &ecs.ClaimRead{SlabID: r.slabID, Epoch: r.epoch, Claim: c}, nil
}
