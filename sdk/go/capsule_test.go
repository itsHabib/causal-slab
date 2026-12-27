package ecs_test

import (
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"testing"

	ecs "github.com/itsHabib/causal-slab/sdk/go"
)

func TestCapsuleCanonicalJSON(t *testing.T) {
	// Escaped literal text and Unicode separators must remain distinct.
	const id = "a,b: <&> 🌍\u2028\u2029\\u2028"
	const encodedID = "a,b: <&> 🌍\u2028\u2029\\\\u2028"
	c, err := ecs.NewEpistemicGraph().Handover(id, 2048)
	coreOK(t, err)
	const canonical = `{"budget_tokens": 2048, "capsule_id": "%s", "fact_revisions": [], "invariants": [], "rendered_prompt": "[HANDOVER_CAPSULE %s]\n[INVARIANTS]\nNONE\n[RULED_OUT_LEDGER]\nNONE\n[/HANDOVER_CAPSULE]\n", "ruled_out": [], "stale_invalidated_ids": [], "total_tokens": %d, "valid_claims": []}`
	wire := fmt.Sprintf(canonical, encodedID, encodedID, len(c.RenderedPrompt))
	if want := fmt.Sprintf("%x", sha256.Sum256([]byte(wire))); c.CapsuleHash != want {
		t.Fatalf("canonical hash %s, want %s", c.CapsuleHash, want)
	}
}

func TestCapsuleBudgetAndNegativeMemory(t *testing.T) {
	g := ecs.NewEpistemicGraph()
	coreOK(t, g.PinInvariant("access", "require approval"))
	coreOK(t, g.RuleOut("latency", "slow pool", "pool idle at 18%"))
	f := graphFact(t, g, "file", "before")
	graphClaim(t, g, "old", f.Ref())
	graphFact(t, g, "file", strings.Repeat("é", 512))
	c, err := g.Handover("next", 400)
	coreOK(t, err)
	if len(c.Invariants) != 1 || len(c.RuledOut) != 1 || len(c.LiveFacts) != 0 || len(c.ValidClaims) != 0 ||
		!slices.Equal(c.StaleInvalidatedIDs, []string{"old"}) || strings.Contains(c.RenderedPrompt, "statement old") ||
		!strings.Contains(c.RenderedPrompt, "pool idle at 18%") || c.TotalTokens != len(c.RenderedPrompt) || c.TotalTokens > c.BudgetTokens {
		t.Fatalf("bad capsule %+v", c)
	}
	_, err = g.Handover("next", c.TotalTokens)
	coreOK(t, err)
	if _, err = g.Handover("next", c.TotalTokens-1); !errors.Is(err, ecs.ErrBudgetExceeded) {
		t.Fatalf("shrinking mandatory content should fail: %v", err)
	}
}

func TestSignedCapsuleChecksRenderedContentAndMetadata(t *testing.T) {
	g := ecs.NewEpistemicGraph()
	f := graphFact(t, g, "f", "文字")
	graphClaim(t, g, "answer", f.Ref())
	coreOK(t, g.RuleOut("negative", "a,b", "x: \"evidence\""))
	cap, err := g.Handover("carry", 2048)
	coreOK(t, err)
	key := []byte("test-vector")
	const issued = "2026-01-01T00:00:00Z"
	coreOK(t, cap.Sign(key, "slab", issued))
	if !cap.Verify(key, "slab") || cap.Verify(key, "other") || cap.Verify([]byte("other"), "slab") {
		t.Fatal("valid signature or slab binding failed")
	}
	wire, err := json.Marshal(cap)
	coreOK(t, err)
	for i, tamper := range []func(*ecs.HandoverCapsule){
		func(c *ecs.HandoverCapsule) { c.IssuedAtUTC += "x" },
		func(c *ecs.HandoverCapsule) {
			c.RenderedPrompt = strings.Replace(c.RenderedPrompt, "answer", "edited", 1)
		},
		func(c *ecs.HandoverCapsule) { c.CapsuleHash = "changed" },
		func(c *ecs.HandoverCapsule) { c.CapsuleHMACSHA256 = "changed" },
		func(c *ecs.HandoverCapsule) { c.TotalTokens++ },
		func(c *ecs.HandoverCapsule) { c.BudgetTokens++ },
		func(c *ecs.HandoverCapsule) { c.FactRevisions = nil },
		func(c *ecs.HandoverCapsule) { c.LiveFacts[0].Content = "edited" },
		func(c *ecs.HandoverCapsule) { c.ValidClaims[0].Requires[0].Rev++ },
		func(c *ecs.HandoverCapsule) { c.ValidClaims[0].Claim = "edited" },
		func(c *ecs.HandoverCapsule) { c.ValidClaims[0].Status = ecs.ClaimStale },
		func(c *ecs.HandoverCapsule) { c.RuledOut[0].FalsifyingTrace = "edited" },
	} {
		var copy ecs.HandoverCapsule
		coreOK(t, json.Unmarshal(wire, &copy))
		if !copy.Verify(key, "slab") {
			t.Fatal("JSON round trip lost signature")
		}
		tamper(&copy)
		if copy.Verify(key, "slab") {
			t.Fatalf("accepted mutation %d", i)
		}
	}
	raw := ecs.HandoverCapsule{RenderedPrompt: "[HANDOVER_CAPSULE plain]\n"}
	coreOK(t, raw.Sign(key, "slab", issued))
	if !raw.Verify(key, "slab") || raw.CapsuleHash != fmt.Sprintf("%x", sha256.Sum256([]byte(raw.RenderedPrompt))) {
		t.Fatal("Node prompt hash mismatch")
	}
	raw.ValidClaims = cap.ValidClaims
	if raw.Verify(key, "slab") {
		t.Fatal("accepted unsigned metadata on prompt-only capsule")
	}
	if cap.Sign(nil, "slab", issued) == nil || cap.Sign(key, "slab|other", issued) == nil {
		t.Fatal("accepted empty key or ambiguous envelope")
	}
}
