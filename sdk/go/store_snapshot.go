package ecs

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"
	"unicode/utf8"
)

type storedSnapshot struct {
	Version    int               `json:"version"`
	Session    string            `json:"session"`
	Revision   int64             `json:"revision"`
	Budget     int               `json:"budget_tokens"`
	PageSize   int               `json:"page_size"`
	CacheSalt  string            `json:"cache_salt"`
	Tokenizer  string            `json:"tokenizer"`
	Facts      []json.RawMessage `json:"facts"`
	Invariants []json.RawMessage `json:"invariants"`
	Claims     []json.RawMessage `json:"claims"`
	Hypotheses []json.RawMessage `json:"hypotheses"`
	Runtime    json.RawMessage   `json:"runtime"`
}

type storedHypothesis struct {
	RuledOut
	Status string `json:"status"`
}

type storedRuntime struct {
	SDK            string                  `json:"sdk"`
	Snapshot       string                  `json:"snapshot"`
	Delta          string                  `json:"delta"`
	Live           map[string]storedRecord `json:"live"`
	Dead           int                     `json:"dead_bytes"`
	Cumulative     int                     `json:"cumulative_dead_bytes"`
	LastHashes     []string                `json:"last_hashes"`
	FrozenBlocks   *int                    `json:"frozen_blocks,omitempty"`
	InvalidationNS map[string]int64        `json:"invalidation_ns,omitempty"`
}

type storedRecord struct {
	Rev  int `json:"rev"`
	Size int `json:"size"`
}

// Preserve optional fields from other SDKs, including tags and LOD slices.
// Revision-dependent annotations must not follow edits to the underlying text.
type fields map[string]json.RawMessage
type nodeExtras struct {
	rev    int
	status string
	values fields
}
type snapshotExtras struct {
	top   fields
	nodes map[string]nodeExtras
}

func (x snapshotExtras) forNode(id string, rev int, status string) fields {
	n := x.nodes[id]
	if n.values == nil || n.rev == rev && n.status == status {
		return n.values
	}
	out := maps.Clone(n.values)
	delete(out, "tokens")
	delete(out, "stale_causes")
	if n.rev != rev {
		delete(out, "lod_slices")
		delete(out, "lods")
		delete(out, "summary")
		delete(out, "confidence")
		delete(out, "contract_slice")
	}
	return out
}

// Decode only exact field names. encoding/json otherwise accepts missing,
// null and case-insensitive aliases for the same field.
func readFields(raw json.RawMessage, target any, required string) (fields, error) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	if start, err := dec.Token(); err != nil || start != json.Delim('{') {
		return nil, errors.New("expected a JSON object")
	}
	obj := make(fields)
	for dec.More() {
		token, err := dec.Token()
		if err != nil {
			return nil, err
		}
		key, ok := token.(string)
		if !ok || obj[key] != nil {
			return nil, fmt.Errorf("invalid or duplicate field %q", key)
		}
		var value json.RawMessage
		if err := dec.Decode(&value); err != nil {
			return nil, err
		}
		obj[key] = value
	}
	if end, err := dec.Token(); err != nil || end != json.Delim('}') || len(bytes.TrimSpace(raw[dec.InputOffset():])) != 0 {
		return nil, errors.New("invalid end of JSON object")
	}
	known := make(fields)
	for _, key := range strings.Fields(required) {
		value, ok := obj[key]
		if !ok || key != "falsifying_trace" && bytes.Equal(value, []byte("null")) {
			return nil, fmt.Errorf("missing or null %q", key)
		}
		known[key] = value
		delete(obj, key)
	}
	if len(obj) != 0 {
		var err error
		raw, err = json.Marshal(known)
		if err != nil {
			return nil, err
		}
	} else {
		obj = nil
	}
	return obj, json.Unmarshal(raw, target)
}

func withFields(v any, extra fields) (json.RawMessage, error) {
	raw, err := json.Marshal(v)
	if err != nil || len(extra) == 0 {
		return raw, err
	}
	var obj fields
	if err := json.Unmarshal(raw, &obj); err != nil {
		return nil, err
	}
	maps.Copy(obj, extra)
	return json.Marshal(obj)
}

func encodeSnapshot(s *Slab, rev int64, x snapshotExtras, session string) (string, error) {
	codec, ok := s.planner.tokenizer.(DurableTokenizer)
	if !ok {
		return "", ErrStoreOptions
	}
	doc := storedSnapshot{
		Version: 1, Session: session, Revision: rev, Budget: s.budget, PageSize: s.planner.blockSize,
		CacheSalt: s.cacheSalt, Tokenizer: codec.ID(),
		Facts: []json.RawMessage{}, Invariants: []json.RawMessage{},
		Claims: []json.RawMessage{}, Hypotheses: []json.RawMessage{},
	}
	add := func(list *[]json.RawMessage, id string, rev int, status string, node any) error {
		extra := x.forNode(id, rev, status)
		if h, ok := node.(storedHypothesis); ok && h.Status != "FALSIFIED" && h.FalsifyingTrace == "" {
			values := fields{"falsifying_trace": json.RawMessage("null")}
			maps.Copy(values, extra)
			extra = values
		}
		raw, err := withFields(node, extra)
		if err != nil {
			return err
		}
		*list = append(*list, raw)
		return nil
	}
	for _, f := range byID(s.facts) {
		if err := add(&doc.Facts, f.ID, f.Rev, "", f); err != nil {
			return "", err
		}
	}
	for _, i := range byID(s.invariants) {
		if err := add(&doc.Invariants, i.ID, i.Rev, "", i); err != nil {
			return "", err
		}
	}
	for _, c := range byID(s.claims) {
		if err := add(&doc.Claims, c.ID, c.Rev, c.Status, c); err != nil {
			return "", err
		}
	}
	hypotheses := make(map[string]storedHypothesis, len(s.ruledOut)+len(s.pending))
	maps.Copy(hypotheses, s.pending)
	for id, r := range s.ruledOut {
		hypotheses[id] = storedHypothesis{r, "FALSIFIED"}
	}
	for _, h := range byID(hypotheses) {
		if err := add(&doc.Hypotheses, h.ID, h.Rev, h.Status, h); err != nil {
			return "", err
		}
	}
	rt := storedRuntime{
		SDK: "go", Snapshot: s.snapshot, Delta: s.delta, Live: make(map[string]storedRecord, len(s.live)),
		FrozenBlocks: s.packedPrefix, InvalidationNS: s.invalidationNS,
		Dead: s.deadBytes, Cumulative: s.cumulativeDeadBytes, LastHashes: append([]string{}, s.planner.previous...),
	}
	for id, rec := range s.live {
		rt.Live[id] = storedRecord{rec.rev, rec.size}
	}
	var err error
	doc.Runtime, err = json.Marshal(rt)
	if err != nil {
		return "", err
	}
	raw, err := withFields(doc, x.top)
	return string(raw), err
}

func decodeSnapshot(data string, rev int64, opts StoreOptions) (*Slab, snapshotExtras, error) {
	var x snapshotExtras
	if !utf8.ValidString(data) {
		return nil, x, errors.New("snapshot is not UTF-8")
	}
	var doc storedSnapshot
	top, err := readFields([]byte(data), &doc, "version session revision budget_tokens page_size cache_salt tokenizer facts invariants claims hypotheses runtime")
	if err != nil {
		return nil, x, err
	}
	if doc.Version != 1 || doc.Session != opts.SessionID || doc.Revision != rev {
		return nil, x, errors.New("unsupported or mismatched snapshot header")
	}
	codec := opts.Tokenizer
	if codec == nil {
		switch doc.Tokenizer {
		case "code-v1":
			codec = CodeTokenizer{}
		case "byte":
			codec = ByteTokenizer{}
		default:
			return nil, x, fmt.Errorf("%w: provide tokenizer %q", ErrStoreOptions, doc.Tokenizer)
		}
	}
	if codec.ID() != doc.Tokenizer || opts.PageSize != 0 && opts.PageSize != doc.PageSize ||
		opts.CacheSalt != "" && opts.CacheSalt != doc.CacheSalt || opts.BudgetTokens != 0 && opts.BudgetTokens != doc.Budget {
		return nil, x, ErrStoreOptions
	}
	s, err := NewSlab(doc.Budget, doc.PageSize, doc.CacheSalt, codec)
	if err != nil {
		return nil, x, err
	}
	x.top, x.nodes = top, make(map[string]nodeExtras)
	if err := doc.loadGraph(s.EpistemicGraph, x.nodes); err != nil {
		return nil, x, err
	}
	if err := doc.loadRuntime(s); err != nil {
		return nil, x, err
	}
	return s, x, nil
}

func (doc *storedSnapshot) loadGraph(g *EpistemicGraph, extras map[string]nodeExtras) error {
	register := func(id string, rev int, status string, extra fields) error {
		if rev < 1 || g.revision(id) != 0 {
			return fmt.Errorf("duplicate or invalid node %q@r%d", id, rev)
		}
		if err := g.checkID(id, 0); err != nil {
			return err
		}
		if extra != nil {
			extras[id] = nodeExtras{rev, status, extra}
		}
		return nil
	}
	for _, raw := range doc.Facts {
		var f FactNode
		extra, err := readFields(raw, &f, "id rev content source_hash")
		if err != nil {
			return err
		}
		if f.Content == "" || f.SourceHash != digest(f.Content) {
			return fmt.Errorf("invalid fact %q", f.ID)
		}
		if err := register(f.ID, f.Rev, "", extra); err != nil {
			return err
		}
		g.facts[f.ID] = f
	}
	for _, raw := range doc.Invariants {
		var i InvariantNode
		extra, err := readFields(raw, &i, "id rev predicate_desc pin_hash")
		if err != nil {
			return err
		}
		if !validText(i.PredicateDesc) || i.PinHash != digest(i.PredicateDesc) || g.facts["inv:"+i.ID].Rev != 0 {
			return fmt.Errorf("invalid invariant %q", i.ID)
		}
		if err := register(i.ID, i.Rev, "", extra); err != nil {
			return err
		}
		g.invariants[i.ID] = i
	}
	for _, raw := range doc.Hypotheses {
		var h storedHypothesis
		extra, err := readFields(raw, &h, "id rev status description falsifying_trace evidence_refs")
		if err != nil {
			return err
		}
		if strings.ContainsAny(h.Description, "\r\n") || strings.Contains(h.Description, " | trace=") {
			return fmt.Errorf("invalid hypothesis description %q", h.ID)
		}
		if err := register(h.ID, h.Rev, h.Status, extra); err != nil {
			return err
		}
		switch h.Status {
		case "FALSIFIED":
			if !validText(h.FalsifyingTrace) {
				return fmt.Errorf("missing falsifying trace for %q", h.ID)
			}
			g.ruledOut[h.ID] = h.RuledOut
		case "OPEN", "CONFIRMED":
			if g.pending == nil {
				g.pending = make(map[string]storedHypothesis)
			}
			g.pending[h.ID] = h
		default:
			return fmt.Errorf("invalid hypothesis status %q", h.Status)
		}
	}
	for _, raw := range doc.Claims {
		var c DerivedClaimNode
		extra, err := readFields(raw, &c, "id rev claim requires status")
		if err != nil {
			return err
		}
		if !validText(c.Claim) || strings.ContainsAny(c.Claim, "\r\n") || len(c.Requires) == 0 || (c.Status != ClaimValid && c.Status != ClaimStale) {
			return fmt.Errorf("invalid claim %q", c.ID)
		}
		if err := register(c.ID, c.Rev, c.Status, extra); err != nil {
			return err
		}
		g.claims[c.ID] = c
	}
	// Validate after collecting every ID. Snapshot order need not be
	// topological, and a stale parent can still have its original revision.
	claims := byID(g.claims)
	for _, c := range claims {
		seen := make(map[string]bool, len(c.Requires))
		for _, r := range c.Requires {
			current := g.revision(r.ID)
			stale := current != r.Rev || g.claims[r.ID].Status == ClaimStale || g.ruledOut[r.ID].Rev != 0
			if seen[r.ID] || r.Rev > current || c.Status == ClaimValid && stale {
				return fmt.Errorf("invalid dependency %q@r%d of %q", r.ID, r.Rev, c.ID)
			}
			seen[r.ID] = true
		}
	}
	dag, err := NewPackedDAG(claims)
	if err != nil {
		return err
	}
	g.dag = *dag
	return nil
}

func (doc *storedSnapshot) loadRuntime(s *Slab) error {
	var rt storedRuntime
	if _, err := readFields(doc.Runtime, &rt, "sdk"); err != nil {
		return err
	}
	if !validText(rt.SDK) {
		return errors.New("invalid runtime identifier")
	}
	if rt.SDK != "go" {
		// Other SDKs render different prompt layouts. Rebuild from graph
		// on first Pack and report no prior block matches.
		return nil
	}
	if _, err := readFields(doc.Runtime, &rt, "sdk snapshot delta live dead_bytes cumulative_dead_bytes last_hashes"); err != nil {
		return err
	}
	size := len(rt.Snapshot) + len(rt.Delta)
	if len(rt.Live) == 0 && size != 0 || rt.Dead < 0 || rt.Dead > size || rt.Cumulative < rt.Dead || len(rt.LastHashes) > doc.Budget/doc.PageSize {
		return errors.New("invalid prompt counters")
	}
	s.live = make(map[string]liveRecord, len(rt.Live))
	remaining := size - rt.Dead
	for id, v := range rt.Live {
		if v.Rev < 1 || v.Rev > s.facts[id].Rev || v.Size < 1 || v.Size > remaining {
			return fmt.Errorf("invalid live record %q", id)
		}
		s.live[id] = liveRecord{rev: v.Rev, size: v.Size}
		remaining -= v.Size
	}
	for _, hash := range rt.LastHashes {
		if _, err := hex.DecodeString(hash); err != nil || len(hash) != 64 || strings.ToLower(hash) != hash {
			return errors.New("invalid KV block hash")
		}
	}
	s.snapshot, s.delta = rt.Snapshot, rt.Delta
	s.deadBytes, s.cumulativeDeadBytes = rt.Dead, rt.Cumulative
	s.planner.previous = slices.Clone(rt.LastHashes)
	return nil
}
