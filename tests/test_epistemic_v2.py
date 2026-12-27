"""Comprehensive unit tests for Context MMU v2: EpistemicGraph, PrefixStableSlab, HandoverCapsule, and 5 Frontier Use Cases."""

import unittest

from bench import frontier_use_cases
from context_mmu import (
    CLAIM_STALE,
    CLAIM_VALID,
    HYPOTHESIS_CONFIRMED,
    HYPOTHESIS_FALSIFIED,
    HYPOTHESIS_OPEN,
    ByteTokenizer,
    CachePhysicsProfile,
    DerivedClaimNode,
    EpistemicGraph,
    FactNode,
    HypothesisNode,
    InvariantNode,
    LODSlice,
    NextFalsifiableProbe,
    PrefixStableSlab,
    SharedContext,
    compare_slab_vs_naive_repack,
    compile_handover_capsule,
    content_hash,
)


def _fact(fid: str, rev: int, text: str, *, prior: float = 1.0) -> FactNode:
    lod0 = text[:40]
    lod1 = text if len(text) > len(lod0) else text + " [detail]"
    return FactNode(
        id=fid,
        rev=rev,
        lod_slices=(
            LODSlice(0, max(1, len(lod0.encode("utf-8"))), 0.5, lod0),
            LODSlice(1, max(len(lod0.encode("utf-8")) + 1, len(lod1.encode("utf-8"))), 1.0, lod1),
        ),
        source_hash=content_hash(lod1),
        base_prior=prior,
    )


class EpistemicGraphTests(unittest.TestCase):
    def test_transitive_stale_invalidation_across_multiple_hops(self):
        g = EpistemicGraph()
        g.upsert_fact(_fact("fact:price", 1, "Widget price is $100"))
        g.upsert_fact(_fact("fact:tax", 1, "Sales tax rate is 8%"))
        g.upsert_fact(_fact("fact:other", 1, "Warehouse is in Austin"))

        g.add_claim(
            DerivedClaimNode(
                id="claim:subtotal",
                rev=1,
                claim="Unit total with tax is $108.",
                requires=(("fact:price", 1), ("fact:tax", 1)),
            )
        )
        g.add_claim(
            DerivedClaimNode(
                id="claim:quote",
                rev=1,
                claim="10-unit quote is $1,080.",
                requires=(("claim:subtotal", 1),),
            )
        )
        g.add_claim(
            DerivedClaimNode(
                id="claim:board_forecast",
                rev=1,
                claim="Q4 forecast assumes $1,080 per 10-pack.",
                requires=(("claim:quote", 1),),
            )
        )
        g.add_claim(
            DerivedClaimNode(
                id="claim:shipping_hub",
                rev=1,
                claim="Ship from Austin hub.",
                requires=(("fact:other", 1),),
            )
        )

        # Updating fact:price rev 1 -> 2 must transitively mark subtotal, quote, and board_forecast STALE!
        receipt = g.upsert_fact(_fact("fact:price", 2, "Widget price updated to $120"))
        self.assertEqual(receipt.old_rev, 1)
        self.assertEqual(receipt.new_rev, 2)
        self.assertEqual(
            set(receipt.invalidated_claim_ids),
            {"claim:subtotal", "claim:quote", "claim:board_forecast"},
        )
        for cid in ("claim:subtotal", "claim:quote", "claim:board_forecast"):
            c = g.get_claim(cid)
            self.assertIsNotNone(c)
            self.assertEqual(c.status, CLAIM_STALE)
            self.assertTrue(c.is_stale)
            self.assertTrue(len(c.stale_causes) >= 1)

        # Unaffected claim remains VALID.
        self.assertEqual(g.get_claim("claim:shipping_hub").status, CLAIM_VALID)

        # Adding a new claim pointing to a stale revision or STALE upstream claim must fail.
        with self.assertRaises(ValueError):
            g.add_claim(
                DerivedClaimNode(
                    id="claim:bad_old_rev",
                    rev=1,
                    claim="Still $100",
                    requires=(("fact:price", 1),),
                )
            )
        with self.assertRaises(ValueError):
            g.add_claim(
                DerivedClaimNode(
                    id="claim:on_stale",
                    rev=1,
                    claim="Depends on stale quote",
                    requires=(("claim:quote", 1),),
                )
            )

        # Reverting text at rev=3 must NOT auto-revive stale claims pinned to rev=1.
        g.upsert_fact(_fact("fact:price", 3, "Widget price is $100"))
        self.assertEqual(g.get_claim("claim:subtotal").status, CLAIM_STALE)

        # Re-verifying explicitly transitions claim back to VALID.
        revived = g.reverify_claim("claim:subtotal", "Unit total verified at $108.", (("fact:price", 3), ("fact:tax", 1)))
        self.assertEqual(revived.status, CLAIM_VALID)
        self.assertEqual(revived.rev, 2)

    def test_negative_memory_ruled_out_ledger_cannot_be_reopened(self):
        g = EpistemicGraph()
        g.record_hypothesis(HypothesisNode(id="H_dns", status=HYPOTHESIS_OPEN, description="DNS timeout"))
        falsified = g.falsify_hypothesis("H_dns", "dig completed in 1.2ms locally")
        self.assertEqual(falsified.status, HYPOTHESIS_FALSIFIED)
        self.assertTrue(g.is_ruled_out("H_dns"))
        self.assertEqual(len(g.ruled_out_ledger()), 1)

        # Attempting to re-open or confirm a FALSIFIED hypothesis must be refused.
        with self.assertRaises(ValueError):
            g.record_hypothesis(HypothesisNode(id="H_dns", status=HYPOTHESIS_OPEN, rev=falsified.rev + 1))
        with self.assertRaises(ValueError):
            g.confirm_hypothesis("H_dns")

        # Falsified node requires a non-empty falsifying_trace.
        with self.assertRaises(ValueError):
            HypothesisNode(id="H_empty", status=HYPOTHESIS_FALSIFIED, falsifying_trace="")

        # Confirming an OPEN hypothesis succeeds.
        g.upsert_fact(_fact("f1", 1, "Confirmed root cause"))
        g.record_hypothesis(HypothesisNode(id="H_real", status=HYPOTHESIS_OPEN, description="Real cause"))
        confirmed = g.confirm_hypothesis("H_real", evidence_refs=(("f1", 1),))
        self.assertEqual(confirmed.status, HYPOTHESIS_CONFIRMED)

    def test_shared_context_sync_preserves_revision_lineage(self):
        g = EpistemicGraph()
        g.pin_invariant(InvariantNode("inv1", 1, "Must hold", content_hash("inv1")))
        g.upsert_fact(_fact("f1", 1, "Live fact 1"))
        g.add_claim(DerivedClaimNode("c1", 1, "Derived from f1", requires=(("f1", 1),)))
        shared = SharedContext()
        rev = g.sync_to_shared_context(shared, default_readers=frozenset({"agent_a"}))
        self.assertGreaterEqual(rev, 2)
        pkt = shared.read("agent_a", ["claims", "invariants"], 2048)
        self.assertIn("Derived from f1", pkt.prompt)
        self.assertIn("Must hold", pkt.prompt)


class PrefixStableSlabTests(unittest.TestCase):
    def test_100_turn_kv_reuse_dominates_naive_repacking(self):
        report = compare_slab_vs_naive_repack(
            turns=100,
            profile=CachePhysicsProfile("vllm_paged", page_size=128),
            tokenizer=ByteTokenizer(),
        )
        self.assertGreaterEqual(report["slab_reuse_pct"], 65.0)
        self.assertLessEqual(report["naive_reuse_pct"], 30.0)
        self.assertGreater(report["slab_reuse_pct"], report["naive_reuse_pct"] + 45.0)
        self.assertGreaterEqual(report["compaction_count"], 1)
        self.assertGreater(report["prefill_reduction_pct"], 40.0)

    def test_cold_wake_triggers_free_compaction_and_session_fork_reuses_prefix(self):
        profile = CachePhysicsProfile("vllm_paged", page_size=64, cache_ttl_sec=60)
        slab = PrefixStableSlab(
            profile=profile,
            frozen_blocks=[("rules", "Pinned tenant rulebook " * 12)],
            page_align_frozen=True,
        )
        slab.put("a", "alpha v1 payload " * 6)
        r0 = slab.commit_turn("init", turn_timestamp=0)
        self.assertEqual(r0.frozen_prefix_tokens % 64, 0)

        # Fork two tenant sessions from the frozen slab
        s1 = slab.fork_session("tenant_1")
        s2 = slab.fork_session("tenant_2")
        s1.put("doc", "tenant 1 private delta")
        s2.put("doc", "tenant 2 private delta")
        r1 = s1.commit_turn("check tenant 1", turn_timestamp=10)
        r2 = s2.commit_turn("check tenant 2", turn_timestamp=12)
        self.assertGreater(r1.cached_tokens, 0)
        self.assertGreater(r2.cached_tokens, 0)
        self.assertNotIn("tenant 2", r1.rendered_prompt)
        self.assertNotIn("tenant 1", r2.rendered_prompt)

        # Advance past TTL with dead tokens -> free ttl_cold_wake compaction
        s1.put("a", "alpha v2 payload " * 6)
        r_cold = s1.commit_turn("after ttl idle", turn_timestamp=500)
        self.assertTrue(r_cold.compacted)
        self.assertEqual(r_cold.compaction_reason, "ttl_cold_wake")
        self.assertEqual(r_cold.dead_tokens, 0)


class HandoverCapsuleTests(unittest.TestCase):
    def test_capsule_preserves_invariants_and_ruled_out_and_excludes_stale_claims(self):
        g = EpistemicGraph()
        g.pin_invariant(InvariantNode("inv:safety", 1, "Never bypass auth guard", content_hash("auth")))
        g.pin_invariant(InvariantNode("inv:budget", 1, "Strict <= budget_tokens", content_hash("budget")))
        g.falsify_hypothesis("H1_cache", "cache hit ratio was 99.8% in profiler")
        g.upsert_fact(_fact("f_hot", 1, "Hot module auth.py line 42 checks bearer token", prior=5.0))
        g.upsert_fact(_fact("f_cold", 1, "Cold helper utils.py formats ISO timestamps", prior=0.2))
        g.add_claim(DerivedClaimNode("c_stale", 1, "Bearer token uses SHA1", requires=(("f_hot", 1),)))
        g.add_claim(DerivedClaimNode("c_valid", 1, "Timestamps are UTC ISO-8601", requires=(("f_cold", 1),)))

        # Mutate f_hot -> c_stale becomes STALE
        g.upsert_fact(_fact("f_hot", 2, "Hot module auth.py line 42 upgraded to Ed25519", prior=6.0))
        self.assertTrue(g.get_claim("c_stale").is_stale)

        probe = NextFalsifiableProbe(
            probe_id="P1",
            action="Verify Ed25519 signature check in auth.py",
            expected_signal="All unit tests pass",
            falsifies_if="Signature test fails",
        )
        cap = compile_handover_capsule(g, budget_tokens=700, focus_scores={"f_hot": 10.0}, next_probe=probe)
        self.assertLessEqual(cap.total_tokens, 700)
        self.assertTrue(cap.verify_against(g))
        self.assertEqual(len(cap.invariants), 2)
        self.assertEqual(len(cap.ruled_out), 1)
        self.assertIn("c_stale", cap.stale_invalidated_ids)
        self.assertNotIn("Bearer token uses SHA1", cap.rendered_prompt)
        self.assertIn("H1_cache", cap.rendered_prompt)
        self.assertIn("Never bypass auth guard", cap.rendered_prompt)

        # Too-small budget must raise ValueError rather than evicting an invariant!
        with self.assertRaises(ValueError):
            compile_handover_capsule(g, budget_tokens=32, next_probe=probe)

        # Hydrating a sibling graph preserves invariants + ruled-out dead ends.
        sibling = cap.hydrate_graph()
        self.assertTrue(sibling.is_ruled_out("H1_cache"))
        self.assertEqual(len(sibling.invariants()), 2)

    def test_reverify_and_add_claim_propagate_stale_to_downstream_claims(self):
        # Defect 1 regression: updating or reverifying C1 (r1 -> r2) MUST invalidate C2 pinned to (C1, 1).
        g = EpistemicGraph()
        g.upsert_fact(_fact("f1", 1, "Fact v1"))
        g.add_claim(DerivedClaimNode("c1", 1, "C1 v1", requires=(("f1", 1),)))
        g.add_claim(DerivedClaimNode("c2", 1, "C2 depends on C1@r1", requires=(("c1", 1),)))
        g.add_claim(DerivedClaimNode("c3", 1, "C3 depends on C2@r1", requires=(("c2", 1),)))

        # Direct add_claim bump on c1 (r1 -> r2) invalidates c2 and transitively c3.
        g.add_claim(DerivedClaimNode("c1", 2, "C1 v2 refined", requires=(("f1", 1),)))
        self.assertEqual(g.get_claim("c1").status, CLAIM_VALID)
        self.assertEqual(g.get_claim("c2").status, CLAIM_STALE)
        self.assertEqual(g.get_claim("c3").status, CLAIM_STALE)

        # Reverify c2 -> rev 2, then reverify c1 -> rev 3: c2 must become STALE again!
        g.reverify_claim("c2", "C2 pinned to C1@r2", (("c1", 2),))
        self.assertEqual(g.get_claim("c2").status, CLAIM_VALID)
        g.reverify_claim("c1", "C1 v3", (("f1", 1),))
        self.assertEqual(g.get_claim("c2").status, CLAIM_STALE)
        self.assertEqual(g.get_claim("c3").status, CLAIM_STALE)

        # HandoverCapsule excludes stale c2/c3 and verify_against independently checks requires.
        cap = compile_handover_capsule(g, budget_tokens=900)
        self.assertTrue(cap.verify_against(g))
        self.assertEqual({c.id for c in cap.valid_claims}, {"c1"})
        self.assertEqual(set(cap.stale_invalidated_ids), {"c2", "c3"})

    def test_hypothesis_falsification_and_updates_invalidate_downstream_claims(self):
        # Defect 2 regression: falsifying/confirming/updating a HypothesisNode invalidates claims depending on it,
        # and adding/reverifying a VALID claim against a FALSIFIED hypothesis is rejected.
        g = EpistemicGraph()
        g.upsert_fact(_fact("f1", 1, "Observed signal"))
        g.record_hypothesis(HypothesisNode("H_mem", HYPOTHESIS_OPEN, description="Memory leak"))
        g.add_claim(DerivedClaimNode("c_on_h", 1, "Action assuming H_mem", requires=(("H_mem", 1),)))
        g.add_claim(DerivedClaimNode("c_child", 1, "Child action", requires=(("c_on_h", 1),)))

        # Falsifying H_mem must transitively mark c_on_h and c_child STALE!
        h_false = g.falsify_hypothesis("H_mem", "RSS stayed flat at 48MB for 4h")
        self.assertEqual(g.get_claim("c_on_h").status, CLAIM_STALE)
        self.assertEqual(g.get_claim("c_child").status, CLAIM_STALE)

        # Cannot add or reverify a VALID claim pinned to a FALSIFIED hypothesis even at its current rev!
        with self.assertRaises(ValueError):
            g.add_claim(DerivedClaimNode("c_bad", 1, "Still assuming H_mem", requires=(("H_mem", h_false.rev),)))
        with self.assertRaises(ValueError):
            g.reverify_claim("c_on_h", "Retry on falsified H_mem", (("H_mem", h_false.rev),))

        # Confirming or updating an OPEN hypothesis (rev 1 -> 2) also invalidates claims pinned to rev 1.
        g.record_hypothesis(HypothesisNode("H_net", HYPOTHESIS_OPEN, description="Packet drop"))
        g.add_claim(DerivedClaimNode("c_net", 1, "Tentative net mitigation", requires=(("H_net", 1),)))
        g.confirm_hypothesis("H_net", evidence_refs=(("f1", 1),))
        self.assertEqual(g.get_claim("c_net").status, CLAIM_STALE)

        # record_hypothesis rev bump also invalidates downstream claims.
        g.record_hypothesis(HypothesisNode("H_io", HYPOTHESIS_OPEN, description="Disk IO v1", rev=1))
        g.add_claim(DerivedClaimNode("c_io", 1, "IO claim", requires=(("H_io", 1),)))
        g.record_hypothesis(HypothesisNode("H_io", HYPOTHESIS_OPEN, description="Disk IO v2", rev=2))
        self.assertEqual(g.get_claim("c_io").status, CLAIM_STALE)

        cap = compile_handover_capsule(g, budget_tokens=1200)
        self.assertTrue(cap.verify_against(g))
        self.assertEqual(cap.valid_claims, ())
        self.assertEqual(set(cap.stale_invalidated_ids), {"c_on_h", "c_child", "c_net", "c_io"})

    def test_prefix_slab_edge_cases_small_page_unaligned_compaction_and_double_put(self):
        # Defect 4 regression A: page_size=16 where empty_frame_overhead (22 bytes) > page_size!
        slab16 = PrefixStableSlab(
            profile=CachePhysicsProfile("vllm_paged", page_size=16),
            frozen_blocks=[("boot", "short")],
            page_align_frozen=True,
        )
        r16 = slab16.commit_turn("hi", turn_timestamp=0)
        self.assertEqual(slab16.frozen_l0_tokens % 16, 0)
        self.assertEqual(r16.frozen_pages, sum(1 for p in r16.page_map if p.zone == "FROZEN_PREFIX"))

        # Defect 4 regression B: double put() in same uncommitted turn returns monotonic revisions matching commit.
        v1 = slab16.put("k", "first")
        v2 = slab16.put("k", "second")
        v3 = slab16.delete("k")
        self.assertEqual((v1, v2, v3), (1, 2, 3))
        slab16.commit_turn("committed", turn_timestamp=5)
        self.assertEqual(slab16.put("k", "third"), 4)

        # Defect 4 regression C: page_align_frozen=False compaction overlapping Page 0 labels Page 0 COMPACTED_WRITE
        # and keeps frozen_pages consistent with page_map FROZEN_PREFIX count.
        slab_unaligned = PrefixStableSlab(
            profile=CachePhysicsProfile("vllm_paged", page_size=128),
            frozen_blocks=[("boot", "tiny")],
            page_align_frozen=False,
        )
        slab_unaligned.put("a", "alpha v1")
        slab_unaligned.commit_turn("t0", turn_timestamp=0)
        slab_unaligned.put("a", "alpha v2")
        rc = slab_unaligned.commit_turn("t1", turn_timestamp=5, force_compact=True)
        self.assertTrue(rc.compacted)
        self.assertEqual(rc.page_map[0].state, "COMPACTED_WRITE")
        self.assertEqual(rc.frozen_pages, sum(1 for p in rc.page_map if p.zone == "FROZEN_PREFIX"))


class FrontierUseCasesBenchmarkTests(unittest.TestCase):
    def test_all_five_frontier_use_cases_meet_targets(self):
        report = frontier_use_cases.run_all()
        self.assertEqual(len(report["use_cases"]), 5)
        uc1, uc2, uc3, uc4, uc5 = report["use_cases"]

        # UC1: 0 repeated dead ends & strong token reduction
        self.assertEqual(uc1["repeated_dead_ends_mmu"], 0)
        self.assertGreater(uc1["token_reduction_pct"], 70.0)
        self.assertEqual(uc1["invariants_retained_pct"], 100.0)
        self.assertEqual(uc1["stale_claims_leaked"], 0)

        # UC2: 65-95% KV reuse vs low naive repack + 0 cross-tenant leaks
        self.assertGreaterEqual(uc2["slab_kv_reuse_pct"], 65.0)
        self.assertLessEqual(uc2["naive_repack_kv_reuse_pct"], 30.0)
        self.assertEqual(uc2["cross_tenant_leaks"], 0)

        # UC3: 100% transitive stale-claim invalidation
        self.assertEqual(uc3["transitive_invalidation_rate_pct"], 100.0)
        self.assertEqual(uc3["false_kept_promises_mmu"], 0)

        # UC4: < 512 tokens boundary capsule & 100% Tier-0 invariant retention
        self.assertLessEqual(uc4["capsule_tokens"], 512)
        self.assertEqual(uc4["tier0_invariants_retained_pct"], 100.0)

        # UC5: < 50 us reflex routing & 100% anomaly recall
        self.assertLess(uc5["reflex_p95_us"], 50.0)
        self.assertEqual(uc5["anomaly_recall_pct"], 100.0)
        self.assertLessEqual(uc5["max_diagnostic_capsule_tokens"], 512)


if __name__ == "__main__":
    unittest.main()
