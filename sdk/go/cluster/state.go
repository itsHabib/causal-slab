package cluster

import (
	"cmp"
	"errors"
	"fmt"
	"maps"
	"strings"
	"unicode/utf8"
)

var (
	ErrBehind   = errors.New("cluster: revision vector behind requested fence")
	ErrRuledOut = errors.New("cluster: permanently ruled out")
	ErrClosed   = errors.New("cluster: node closed")
)

// Vector gives the highest revision incorporated from each writer. A missing
// writer has revision zero. Use one persistent, unique ID per writer.
type Vector map[string]uint64

// Covers reports whether v has incorporated every event in floor.
func (v Vector) Covers(floor Vector) bool {
	for writer, revision := range floor {
		if v[writer] < revision {
			return false
		}
	}
	return true
}

const (
	retiredValue = "[RULED_OUT]"
	maxWriters   = 256
	// Keep all counters (including the logical sum) exact for JSON readers.
	maxRevision = ((1 << 53) - 1) / maxWriters
)

func validID(s string) bool {
	return utf8.ValidString(s) && strings.TrimSpace(s) != "" &&
		!strings.Contains(s, "@r") && !strings.ContainsAny(s, ",[]|") &&
		!strings.ContainsFunc(s, func(r rune) bool { return r < ' ' || r == 127 })
}

func validName(s string) bool {
	return len(s) <= 128 && validID(s) && validSlabSegment(s)
}

func (v Vector) valid() bool {
	if len(v) > maxWriters {
		return false
	}
	for id, seq := range v {
		if !validName(id) || seq > maxRevision {
			return false
		}
	}
	return true
}

func (v Vector) sum() uint64 {
	var total uint64
	for _, count := range v {
		total += count
	}
	return total
}

// Record is a fact or a permanent falsification. Tick is the sum of the
// writer's vector immediately after its write. It strictly increases along
// every causal path, including when the next write comes from another node.
type Record struct {
	Writer          string `json:"writer"`
	Revision        uint64 `json:"revision"`
	Tick            uint64 `json:"tick"`
	Content         string `json:"content,omitempty"`
	Description     string `json:"description,omitempty"`
	FalsifyingTrace string `json:"falsifying_trace,omitempty"`
}

// RuledOut reports whether this ID is permanently tombstoned.
func (r Record) RuledOut() bool { return r.FalsifyingTrace != "" }

func (r Record) sameValue(other Record) bool {
	return r.Content == other.Content && r.Description == other.Description && r.FalsifyingTrace == other.FalsifyingTrace
}

func (r Record) valid(id string) bool {
	if !validID(id) || strings.HasPrefix(id, "cluster:") {
		return false
	}
	if r.RuledOut() {
		return r.Content == "" && r.Description != "" && utf8.ValidString(r.FalsifyingTrace) && strings.TrimSpace(r.FalsifyingTrace) != "" &&
			utf8.ValidString(r.Description) && !strings.ContainsAny(r.Description, "\r\n") &&
			!strings.Contains(r.Description, " | trace=")
	}
	return r.Description == "" && utf8.ValidString(r.Content) && r.Content != "" && r.Content != retiredValue
}

// A total order makes the per-ID join associative, commutative and idempotent.
// A concurrent fix cannot undo a falsification, regardless of its tick.
func (r Record) wins(other Record) bool {
	if r.RuledOut() != other.RuledOut() {
		return r.RuledOut()
	}
	return cmp.Or(cmp.Compare(r.Tick, other.Tick), cmp.Compare(r.Writer, other.Writer)) > 0
}

// State is a complete cumulative gossip snapshot for one cluster. Its vector
// also includes losing concurrent writes. Never reconstruct it from Records.
type State struct {
	Cluster string            `json:"cluster"`
	Clock   Vector            `json:"clock"`
	Records map[string]Record `json:"records"`
	// A fresh recipient has no local baseline to flag an omitted key.
	RecordCount int `json:"record_count"`
}

func (s State) clone() State {
	return State{Cluster: s.Cluster, Clock: maps.Clone(s.Clock), Records: maps.Clone(s.Records), RecordCount: s.RecordCount}
}

type dot struct {
	writer string
	seq    uint64
}

func (s State) validate(cluster string) error {
	if s.Cluster != cluster || s.Clock == nil || s.Records == nil || !s.Clock.valid() ||
		s.RecordCount != len(s.Records) || (len(s.Clock) == 0) != (len(s.Records) == 0) {
		return errors.New("cluster: invalid group, clock or records")
	}
	for _, seq := range s.Clock {
		if seq == 0 {
			return errors.New("cluster: zero writer revision in gossip")
		}
	}
	total := s.Clock.sum()
	seen := make(map[dot]bool, len(s.Records))
	for id, r := range s.Records {
		d := dot{r.Writer, r.Revision}
		if seen[d] || r.Revision == 0 || r.Revision > s.Clock[r.Writer] ||
			r.Tick < r.Revision || r.Tick-r.Revision > total-s.Clock[r.Writer] || !r.valid(id) {
			return fmt.Errorf("cluster: invalid record %q", id)
		}
		seen[d] = true
	}
	// A winning concurrent writer can hide the last write of a peer.
	// With one writer the most recent revision must still be present.
	if len(s.Clock) == 1 {
		for writer, seq := range s.Clock {
			if !seen[dot{writer, seq}] {
				return errors.New("cluster: missing latest writer revision")
			}
		}
	}
	return nil
}

// A cumulative packet that has seen a write must contain that write or a
// stronger winner for the same key. Check in both directions so neither
// delayed packets nor omitted records can contradict an acknowledged fence.
func (s State) compatible(other State) bool {
	for id, r := range other.Records {
		if s.Clock[r.Writer] < r.Revision {
			continue
		}
		winner, exists := s.Records[id]
		if !exists || winner != r && (!winner.wins(r) ||
			winner.Writer == r.Writer && winner.Revision <= r.Revision) {
			return false
		}
	}
	return true
}

// join consumes only validated snapshots. A writer that has lost its journal
// must use a fresh ID rather than reusing a counter already seen by a peer.
func (s State) join(peer State, self string) (State, error) {
	if peer.Clock[self] > s.Clock[self] {
		return State{}, errors.New("cluster: peer is ahead of the local writer's own sequence")
	}
	if !s.compatible(peer) || !peer.compatible(s) {
		return State{}, errors.New("cluster: incomplete or conflicting cumulative gossip")
	}
	next := s.clone()
	for id, seq := range peer.Clock {
		next.Clock[id] = max(next.Clock[id], seq)
	}
	for id, incoming := range peer.Records {
		current, ok := s.Records[id]
		if !ok || incoming.wins(current) {
			next.Records[id] = incoming
		}
	}
	next.RecordCount = len(next.Records)
	return next, next.validate(s.Cluster)
}
