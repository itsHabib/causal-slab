package ecs

import (
	"bytes"
	"crypto/hmac"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"unicode/utf8"
)

// ErrBudgetExceeded means a mandatory part of a prompt would be lost.
var ErrBudgetExceeded = errors.New("ecs: token budget exceeded")

// PackedFact is one selected level of detail in a handover.
type PackedFact struct {
	AtomID  string `json:"atom_id"`
	Level   int    `json:"level"`
	Content string `json:"content"`
}

// Probe describes the next action requested in a cloud capsule.
type Probe struct {
	ProbeID            string `json:"probe_id"`
	TargetHypothesisID string `json:"target_hypothesis_id,omitempty"`
	Action             string `json:"action"`
	ExpectedSignal     string `json:"expected_signal"`
	FalsifiesIf        string `json:"falsifies_if"`
}

// HandoverCapsule carries a bounded prompt and the revision pins used to
// build it. Unmarshal the service's nested "capsule" object into this type.
// For a Node prompt-only capsule set only RenderedPrompt before calling Sign.
type HandoverCapsule struct {
	CapsuleID           string             `json:"capsule_id"`
	BudgetTokens        int                `json:"budget_tokens"`
	TotalTokens         int                `json:"total_tokens"`
	Invariants          []InvariantNode    `json:"invariants"`
	RuledOut            []RuledOut         `json:"ruled_out"`
	LiveFacts           []PackedFact       `json:"live_facts"`
	FactRevisions       []Revision         `json:"fact_revisions"`
	ValidClaims         []DerivedClaimNode `json:"valid_claims"`
	StaleInvalidatedIDs []string           `json:"stale_invalidated_ids"`
	NextProbe           *Probe             `json:"next_probe"`
	RenderedPrompt      string             `json:"rendered_prompt"`
	CapsuleHash         string             `json:"capsule_hash"`
	IssuedAtUTC         string             `json:"issued_at_utc,omitempty"`
	CapsuleHMACSHA256   string             `json:"capsule_hmac_sha256,omitempty"`
}

func renderRefs(refs []Revision) string {
	if len(refs) == 0 {
		return "none"
	}
	fields := make([]string, len(refs))
	for i, r := range refs {
		fields[i] = fmt.Sprintf("%s@r%d", r.ID, r.Rev)
	}
	return strings.Join(fields, ",")
}

func (i InvariantNode) line() string {
	return fmt.Sprintf("INVARIANT %s@r%d [pin=%.12s]: %s\n", i.ID, i.Rev, i.PinHash, i.PredicateDesc)
}

func (r RuledOut) line() string {
	desc := r.Description
	if desc != "" {
		desc = " (" + desc + ")"
	}
	return fmt.Sprintf("RULED_OUT %s@r%d%s | trace=%s | refs=%s\n", r.ID, r.Rev, desc, r.FalsifyingTrace, renderRefs(r.EvidenceRefs))
}

func (c DerivedClaimNode) line() string {
	return fmt.Sprintf("CLAIM %s@r%d [requires=%s]: %s\n", c.ID, c.Rev, renderRefs(c.Requires), c.Claim)
}

func (f PackedFact) line(rev int) string {
	return fmt.Sprintf("FACT %s@r%d [LOD%d]: %s\n", f.AtomID, rev, f.Level, f.Content)
}

const (
	factsHeader  = "[LIVE_FACTS]\n"
	claimsHeader = "[VERIFIED_CLAIMS]\n"
)

func (c HandoverCapsule) render() string {
	var b strings.Builder
	fmt.Fprintf(&b, "[HANDOVER_CAPSULE %s]\n[INVARIANTS]\n", c.CapsuleID)
	if len(c.Invariants) == 0 {
		b.WriteString("NONE\n")
	}
	for _, i := range c.Invariants {
		b.WriteString(i.line())
	}
	b.WriteString("[RULED_OUT_LEDGER]\n")
	if len(c.RuledOut) == 0 {
		b.WriteString("NONE\n")
	}
	for _, r := range c.RuledOut {
		b.WriteString(r.line())
	}
	if len(c.LiveFacts) > 0 {
		b.WriteString(factsHeader)
		for i, f := range c.LiveFacts {
			b.WriteString(f.line(c.FactRevisions[i].Rev))
		}
	}
	if len(c.ValidClaims) > 0 {
		b.WriteString(claimsHeader)
		for _, claim := range c.ValidClaims {
			b.WriteString(claim.line())
		}
	}
	if len(c.StaleInvalidatedIDs) > 0 {
		fmt.Fprintf(&b, "[STALE_INVALIDATED] %s\n", strings.Join(c.StaleInvalidatedIDs, ","))
	}
	if p := c.NextProbe; p != nil {
		target := ""
		if p.TargetHypothesisID != "" {
			target = " target=" + p.TargetHypothesisID
		}
		fmt.Fprintf(&b, "[NEXT_FALSIFIABLE_PROBE]\nPROBE %s%s | action=%s | expect=%s | falsifies_if=%s\n",
			p.ProbeID, target, p.Action, p.ExpectedSignal, p.FalsifiesIf)
	}
	b.WriteString("[/HANDOVER_CAPSULE]\n")
	return b.String()
}

// Handover retains all invariants, falsifications and stale IDs or fails.
// Remaining space goes to whole facts in ID order, then valid claims in
// descending revision order. The budget includes headers and line breaks.
func (g *EpistemicGraph) Handover(capsuleID string, budgetTokens int) (HandoverCapsule, error) {
	if !validText(capsuleID) || strings.ContainsAny(capsuleID, "\r\n]") {
		return HandoverCapsule{}, errors.New("ecs: invalid capsule id")
	}
	g.mu.RLock()
	defer g.mu.RUnlock()
	c := HandoverCapsule{
		CapsuleID: capsuleID, BudgetTokens: budgetTokens,
		Invariants: byID(g.invariants), RuledOut: g.ledger(),
		StaleInvalidatedIDs: []string{}, LiveFacts: []PackedFact{},
		FactRevisions: []Revision{}, ValidClaims: []DerivedClaimNode{},
	}
	claims := byID(g.claims)
	for _, claim := range claims {
		if claim.Status == ClaimStale {
			c.StaleInvalidatedIDs = append(c.StaleInvalidatedIDs, claim.ID)
		}
	}
	base := len(c.render())
	if base > budgetTokens {
		return HandoverCapsule{}, fmt.Errorf("%w: mandatory handover needs %d bytes, have %d", ErrBudgetExceeded, base, budgetTokens)
	}
	left := budgetTokens - base
	for _, f := range byID(g.facts) {
		packed := PackedFact{AtomID: f.ID, Content: f.Content}
		cost := len(packed.line(f.Rev))
		if len(c.LiveFacts) == 0 {
			cost += len(factsHeader)
		}
		if cost <= left {
			left -= cost
			c.LiveFacts = append(c.LiveFacts, packed)
			c.FactRevisions = append(c.FactRevisions, f.Ref())
		}
	}
	slices.SortStableFunc(claims, func(a, b DerivedClaimNode) int { return b.Rev - a.Rev })
	for _, claim := range claims {
		if claim.Status != ClaimValid {
			continue
		}
		cost := len(claim.line())
		if len(c.ValidClaims) == 0 {
			cost += len(claimsHeader)
		}
		if cost <= left {
			left -= cost
			c.ValidClaims = append(c.ValidClaims, claim.clone())
		}
	}
	c.RenderedPrompt = c.render()
	c.TotalTokens = len(c.RenderedPrompt)
	hash, err := c.canonicalHash()
	if err != nil {
		return HandoverCapsule{}, err
	}
	c.CapsuleHash = hash
	return c, nil
}

// canonicalHash mirrors context_mmu.handover's json.dumps(sort_keys=True,
// ensure_ascii=False). The wire hash covers the prompt and selected pins,
// not diagnostic counters or the original JSON response bytes.
func (c HandoverCapsule) canonicalHash() (string, error) {
	inv := make([][3]any, len(c.Invariants))
	for i, v := range c.Invariants {
		inv[i] = [3]any{v.ID, v.Rev, v.PinHash}
	}
	ruled := make([][3]any, len(c.RuledOut))
	for i, v := range c.RuledOut {
		ruled[i] = [3]any{v.ID, v.Rev, v.FalsifyingTrace}
	}
	facts := make([][2]any, len(c.FactRevisions))
	for i, r := range c.FactRevisions {
		facts[i] = [2]any{r.ID, r.Rev}
	}
	claims := make([][2]any, len(c.ValidClaims))
	for i, v := range c.ValidClaims {
		claims[i] = [2]any{v.ID, v.Rev}
	}
	stale := make([]string, len(c.StaleInvalidatedIDs))
	copy(stale, c.StaleInvalidatedIDs)
	payload := map[string]any{
		"capsule_id": c.CapsuleID, "budget_tokens": c.BudgetTokens, "total_tokens": c.TotalTokens,
		"rendered_prompt": c.RenderedPrompt, "invariants": inv, "ruled_out": ruled,
		"fact_revisions": facts, "valid_claims": claims, "stale_invalidated_ids": stale,
	}
	var raw bytes.Buffer
	enc := json.NewEncoder(&raw)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(payload); err != nil {
		return "", err
	}
	// Go sorts map keys, but omits separator spaces and escapes two Unicode
	// line separators. Preserve quoted commas, colons and literal backslashes.
	data := bytes.TrimSuffix(raw.Bytes(), []byte{'\n'})
	var b strings.Builder
	quoted := false
	for i := 0; i < len(data); i++ {
		ch := data[i]
		if ch == '\\' {
			if bytes.HasPrefix(data[i:], []byte("\\u2028")) || bytes.HasPrefix(data[i:], []byte("\\u2029")) {
				b.WriteRune('\u2028' + rune(data[i+5]-'8'))
				i += 5
			} else {
				b.Write(data[i : i+2])
				i++
			}
			continue
		}
		if ch == '"' {
			quoted = !quoted
		}
		b.WriteByte(ch)
		if !quoted && (ch == ':' || ch == ',') {
			b.WriteByte(' ')
		}
	}
	return digest(b.String()), nil
}

// CapsuleHMAC computes the ECS Cloud HMAC-SHA256 envelope over an existing
// hash. Prefer Sign and Verify for authenticating an actual capsule.
func CapsuleHMAC(key []byte, slabID, issuedAtUTC, capsuleHash string, totalTokens int) string {
	mac := hmac.New(sha256.New, key)
	fmt.Fprintf(mac, "%s|%s|%s|%d", slabID, issuedAtUTC, capsuleHash, totalTokens)
	return hex.EncodeToString(mac.Sum(nil))
}

func hasReservedFactLine(content string) bool {
	lines := strings.Split(content, "\n")
	for _, line := range lines[1:] {
		line = strings.TrimSuffix(line, "\r")
		if line == "[VERIFIED_CLAIMS]" || line == "[NEXT_FALSIFIABLE_PROBE]" || line == "[/HANDOVER_CAPSULE]" ||
			strings.HasPrefix(line, "[STALE_INVALIDATED] ") ||
			(strings.HasPrefix(line, "FACT ") && strings.Contains(line, "@r") && strings.Contains(line, " [LOD")) {
			return true
		}
	}
	return false
}

func (c HandoverCapsule) checkedHash() (string, error) {
	invalid := errors.New("ecs: capsule metadata does not match the prompt")
	if c.TotalTokens != len(c.RenderedPrompt) || !validText(c.RenderedPrompt) {
		return "", invalid
	}
	if c.CapsuleID == "" {
		// Node hashes the raw prompt. In this mode there is no separately
		// authenticated metadata, so refuse any such fields.
		if c.BudgetTokens != 0 || c.NextProbe != nil || len(c.Invariants)+len(c.RuledOut)+len(c.ValidClaims)+
			len(c.StaleInvalidatedIDs)+len(c.LiveFacts)+len(c.FactRevisions) != 0 {
			return "", invalid
		}
		return digest(c.RenderedPrompt), nil
	}
	if !validText(c.CapsuleID) || strings.ContainsAny(c.CapsuleID, "\r\n]") ||
		c.TotalTokens > c.BudgetTokens || len(c.LiveFacts) != len(c.FactRevisions) {
		return "", invalid
	}
	for _, inv := range c.Invariants {
		if !validNodeID(inv.ID) || inv.Rev < 1 || !validText(inv.PredicateDesc) || inv.PinHash != digest(inv.PredicateDesc) {
			return "", invalid
		}
	}
	for _, r := range c.RuledOut {
		if !validNodeID(r.ID) || r.Rev < 1 || !validText(r.FalsifyingTrace) || !utf8.ValidString(r.Description) ||
			strings.ContainsAny(r.Description, "\r\n") || strings.Contains(r.Description, " | trace=") {
			return "", invalid
		}
		for _, ref := range r.EvidenceRefs {
			if !validNodeID(ref.ID) || ref.Rev < 1 {
				return "", invalid
			}
		}
	}
	for i, f := range c.LiveFacts {
		rev := c.FactRevisions[i]
		if !validNodeID(f.AtomID) || f.AtomID != rev.ID || rev.Rev < 1 || f.Level < 0 ||
			f.Content == "" || !utf8.ValidString(f.Content) || hasReservedFactLine(f.Content) {
			return "", invalid
		}
	}
	for _, v := range c.ValidClaims {
		// The Python service elides status for valid claims.
		if !validNodeID(v.ID) || v.Rev < 1 || !validText(v.Claim) || strings.ContainsAny(v.Claim, "\r\n") ||
			(v.Status != "" && v.Status != ClaimValid) || len(v.Requires) == 0 {
			return "", invalid
		}
		for _, pin := range v.Requires {
			if !validNodeID(pin.ID) || pin.Rev < 1 {
				return "", invalid
			}
		}
	}
	for _, id := range c.StaleInvalidatedIDs {
		if !validNodeID(id) {
			return "", invalid
		}
	}
	if p := c.NextProbe; p != nil {
		if !validNodeID(p.ProbeID) || strings.ContainsAny(p.ProbeID, " \t") ||
			(p.TargetHypothesisID != "" && (!validNodeID(p.TargetHypothesisID) || strings.ContainsAny(p.TargetHypothesisID, " \t"))) ||
			!validText(p.Action) || strings.ContainsAny(p.Action, "\r\n") || strings.Contains(p.Action, " | expect=") ||
			!validText(p.ExpectedSignal) || strings.ContainsAny(p.ExpectedSignal, "\r\n") || strings.Contains(p.ExpectedSignal, " | falsifies_if=") ||
			!validText(p.FalsifiesIf) || strings.ContainsAny(p.FalsifiesIf, "\r\n") {
			return "", invalid
		}
	}
	if c.render() != c.RenderedPrompt {
		return "", invalid
	}
	return c.canonicalHash()
}

func validEnvelope(key []byte, slabID, issued string) bool {
	return len(key) > 0 && validText(slabID) && validText(issued) &&
		!strings.Contains(slabID, "|") && !strings.Contains(issued, "|")
}

// Sign sets the hash, issue time and service-compatible signature.
func (c *HandoverCapsule) Sign(key []byte, slabID, issuedAtUTC string) error {
	if !validEnvelope(key, slabID, issuedAtUTC) {
		return errors.New("ecs: invalid signing envelope")
	}
	next := *c
	next.TotalTokens = len(next.RenderedPrompt)
	hash, err := next.checkedHash()
	if err != nil {
		return err
	}
	next.CapsuleHash = hash
	next.IssuedAtUTC = issuedAtUTC
	next.CapsuleHMACSHA256 = CapsuleHMAC(key, slabID, issuedAtUTC, hash, next.TotalTokens)
	*c = next
	return nil
}

// Verify checks the signed prompt and pins, including consistency with the
// rendered text. Freshness and trust in the issuer are the caller's policy.
func (c HandoverCapsule) Verify(key []byte, slabID string) bool {
	if !validEnvelope(key, slabID, c.IssuedAtUTC) {
		return false
	}
	hash, err := c.checkedHash()
	if err != nil || hash != c.CapsuleHash {
		return false
	}
	want := CapsuleHMAC(key, slabID, c.IssuedAtUTC, hash, c.TotalTokens)
	return hmac.Equal([]byte(want), []byte(c.CapsuleHMACSHA256))
}
