package cluster

import (
	"encoding/json"
	"errors"
	"maps"
	"slices"
	"unicode/utf8"

	"github.com/itsHabib/causal-slab/sdk/go/internal/wire"
)

type Observation = wire.Observation
type Receipt = wire.Receipt
type EpochInfo = wire.EpochInfo

const (
	maxNodes       = 4096
	maxInputs      = 32
	maxValue       = 4096
	maxCounter     = 1<<53 - 1
	StaleCode      = wire.StaleCode
	StorageCode    = wire.StorageCode
	NotPrimaryCode = wire.NotPrimaryCode
)

var (
	errStale = &RPCError{Code: StaleCode, Message: "stale observation"}
	errGraph = errors.New("cluster: invalid epoch graph change")
)

// Each registered edge points from an input to a dependent. Epochs on
// immediate parents already summarize all upstream changes, including ABA.
type vertex struct {
	Parents []string
	Epoch   uint64
	Commits uint64
	Fresh   bool
	Value   string
}

type epochGraph struct {
	Boot, Epoch uint64
	Term        uint64 `json:",omitempty"`
	Nodes       map[string]*vertex
	Facts       State
	children    map[string][]string // derived, never serialized
}

type change struct {
	kind      byte
	term      uint64
	id, value string
	parents   []string
}

func (g *epochGraph) sequence() uint64 { return g.Boot + g.Epoch }

func validVertex(id string) bool { return len(id) <= 128 && validID(id) }

func (g *epochGraph) observe(id, instance string) (Observation, error) {
	v := g.Nodes[id]
	if v == nil {
		return Observation{}, errGraph
	}
	o := Observation{ID: id, InstanceID: instance, BootGen: g.Boot, CausalEpoch: v.Epoch,
		Inputs: make(map[string]uint64, len(v.Parents)), Commits: v.Commits, Fresh: v.Fresh, Value: v.Value}
	for _, p := range v.Parents {
		o.Inputs[p] = g.Nodes[p].Epoch
	}
	return o, nil
}

func (g *epochGraph) check(o Observation, instance string) error {
	current, err := g.observe(o.ID, instance)
	if err != nil || o.InstanceID != instance || o.BootGen != g.Boot || o.LeaderTerm != g.Term ||
		o.CausalEpoch != current.CausalEpoch || o.Inputs == nil || !maps.Equal(o.Inputs, current.Inputs) {
		return errStale
	}
	return nil
}

// Walk each affected vertex once, even when a diamond has several paths
// from a changed input or a gossip message changes multiple inputs at once.
func (g *epochGraph) cone(roots []string) map[string]bool {
	seen := make(map[string]bool)
	queue := slices.Clone(roots)
	for i := 0; i < len(queue); i++ {
		id := queue[i]
		if !seen[id] {
			seen[id] = true
			queue = append(queue, g.children[id]...)
		}
	}
	return seen
}

func (g *epochGraph) bump(ids []string) {
	for id := range g.cone(ids) {
		v := g.Nodes[id]
		v.Epoch++
		v.Value, v.Fresh = "", false
	}
}

// Apply only validated changes. Replay uses the same transitions as the live
// writer. A rejected request leaves no state behind, including in a batch.
func (g *epochGraph) apply(c change, facts *State) (bool, error) {
	if g.sequence() >= maxCounter {
		return false, errGraph
	}
	v := g.Nodes[c.id]
	switch c.kind {
	case termPromote:
		if c.term != g.Term+1 {
			return false, errGraph
		}
		g.Term = c.term
		g.Boot++ // one LSN and a new generation, independent of graph mutations
		return true, nil
	case boot:
		g.Boot++
		return true, nil
	case register:
		if !validVertex(c.id) || len(c.parents) > maxInputs {
			return false, errGraph
		}
		for i, p := range c.parents {
			if g.Nodes[p] == nil || i > 0 && c.parents[i-1] >= p {
				return false, errGraph
			}
		}
		if v != nil {
			if slices.Equal(v.Parents, c.parents) {
				return false, nil
			}
			return false, errGraph
		}
		if len(g.Nodes) >= maxNodes {
			return false, errGraph
		}
		// A later link in this batch may insert in place. Keep the original
		// registration immutable until the group has been encoded.
		g.Nodes[c.id] = &vertex{Parents: slices.Clone(c.parents), Epoch: 1}
		for _, p := range c.parents {
			g.children[p] = append(g.children[p], c.id)
		}
	case link:
		parent := c.value
		if v == nil || g.Nodes[parent] == nil {
			return false, errGraph
		}
		i, found := slices.BinarySearch(v.Parents, parent)
		if found {
			return false, nil
		}
		if len(v.Parents) >= maxInputs || g.cone([]string{c.id})[parent] {
			return false, errGraph
		}
		v.Parents = slices.Insert(v.Parents, i, parent)
		g.children[parent] = append(g.children[parent], c.id)
		g.bump([]string{c.id})
	case invalidate, commit:
		if v == nil || len(c.value) > maxValue || !utf8.ValidString(c.value) {
			return false, errGraph
		}
		g.bump([]string{c.id})
		if c.kind == commit {
			v.Commits++
			v.Value, v.Fresh = c.value, true
		}
	case factState:
		if facts == nil {
			var restored State
			if decodeJSON([]byte(c.value), &restored) != nil || restored.validate(g.Facts.Cluster) != nil ||
				!restored.Clock.Covers(g.Facts.Clock) || !restored.compatible(g.Facts) {
				return false, errGraph
			}
			facts = &restored
		}
		var changed []string
		for id := range g.Nodes {
			if facts.Records[id] != g.Facts.Records[id] {
				changed = append(changed, id)
			}
		}
		g.bump(changed)
		g.Facts = *facts
	default:
		return false, errGraph
	}
	g.Epoch++
	return true, nil
}

// A snapshot carries forward edges only. Rebuild the reverse index and
// reject missing endpoints, duplicate edges and cycles before admitting work.
func (g *epochGraph) restore(cluster string) error {
	if g.Boot == 0 || g.Term > g.Boot || g.Boot > maxCounter || g.Epoch > maxCounter || g.sequence() > maxCounter ||
		g.Nodes == nil || len(g.Nodes) > maxNodes || g.Facts.validate(cluster) != nil {
		return errGraph
	}
	g.children = make(map[string][]string)
	degree := make(map[string]int, len(g.Nodes))
	var ready []string
	for id, v := range g.Nodes {
		if !validVertex(id) || v == nil || len(v.Parents) > maxInputs || v.Epoch == 0 || v.Epoch > g.Epoch ||
			v.Commits >= v.Epoch || len(v.Value) > maxValue || !v.Fresh && v.Value != "" || v.Fresh && v.Commits == 0 {
			return errGraph
		}
		degree[id] = len(v.Parents)
		if len(v.Parents) == 0 {
			ready = append(ready, id)
		}
		for i, p := range v.Parents {
			if g.Nodes[p] == nil || i > 0 && v.Parents[i-1] >= p {
				return errGraph
			}
			g.children[p] = append(g.children[p], id)
		}
	}
	for i := 0; i < len(ready); i++ {
		for _, child := range g.children[ready[i]] {
			degree[child]--
			if degree[child] == 0 {
				ready = append(ready, child)
			}
		}
	}
	if len(ready) != len(g.Nodes) {
		return errGraph
	}
	return nil
}

func (n *Node) epochRPC(method string, params json.RawMessage) (any, error) {
	invalid := &RPCError{Code: -32602, Message: "Invalid params"}
	s := n.epochs
	// Registers, links and compaction have no observation token. A client
	// may still bind them to the history it probed before opening a new
	// connection. The history is immutable for the lifetime of this store.
	matches := func(expected string) bool {
		return expected == "" || s.repl != nil && s.repl.history == expected
	}
	switch method {
	case "epoch_promote":
		var p struct {
			MinTerm uint64 `json:"min_term"`
		}
		if decodeJSON(params, &p) != nil || p.MinTerm == 0 {
			return nil, invalid
		}
		return n.Promote(p.MinTerm)
	case "epoch_sync":
		if decodeJSON(params, &struct{}{}) != nil {
			return nil, invalid
		}
		return n.SyncReplicas()
	case "epoch_register":
		var p struct {
			ID              string   `json:"id"`
			Parents         []string `json:"parents"`
			ExpectedHistory string   `json:"expected_history"`
		}
		if decodeJSON(params, &p) != nil {
			return nil, invalid
		}
		if !matches(p.ExpectedHistory) {
			return nil, ErrBehind
		}
		slices.Sort(p.Parents)
		return s.write(change{kind: register, id: p.ID, parents: p.Parents}, nil, nil)
	case "epoch_link":
		var p struct {
			ID              string `json:"id"`
			Parent          string `json:"parent"`
			ExpectedHistory string `json:"expected_history"`
		}
		if decodeJSON(params, &p) != nil {
			return nil, invalid
		}
		if !matches(p.ExpectedHistory) {
			return nil, ErrBehind
		}
		return s.write(change{kind: link, id: p.ID, value: p.Parent}, nil, nil)
	case "epoch_commit", "epoch_invalidate":
		var p struct {
			Observation Observation `json:"observation"`
			Value       *string     `json:"value"`
		}
		if decodeJSON(params, &p) != nil || p.Observation.ID == "" || (method == "epoch_commit") != (p.Value != nil) {
			return nil, invalid
		}
		op := change{kind: invalidate, id: p.Observation.ID}
		if p.Value != nil {
			op.kind, op.value = commit, *p.Value
		}
		return s.write(op, &p.Observation, nil)
	case "epoch_compact", "epoch_info":
		var p struct {
			ExpectedHistory string `json:"expected_history"`
		}
		if decodeJSON(params, &p) != nil {
			return nil, invalid
		}
		if !matches(p.ExpectedHistory) {
			return nil, ErrBehind
		}
		s.mu.Lock()
		defer s.mu.Unlock()
		if s.fault != nil {
			return nil, s.fault
		}
		if method == "epoch_compact" {
			if err := s.requirePrimary(); err != nil {
				return nil, err
			}
			if s.wal == nil || s.wal.snapshot == "" {
				return nil, errors.New("cluster: configure --wal and --snapshot")
			}
			if err := s.compact(); err != nil {
				return nil, err
			}
		}
		return s.liveInfo()
	case "epoch_observe":
		var p struct {
			IDs []string `json:"ids"`
		}
		if decodeJSON(params, &p) != nil || len(p.IDs) == 0 || len(p.IDs) > maxNodes {
			return nil, invalid
		}
		return s.observe(p.IDs)
	}
	return nil, &RPCError{Code: -32601, Message: "Method not found"}
}
