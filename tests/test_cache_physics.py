import unittest
from dataclasses import asdict

from context_mmu import (
    ByteTokenizer, CachePhysicsProfile, ContextAtom, ContextMMU, DemoBPE, LODSlice,
    MipmapDAG, PatternRule, PromptArena, ReflexRouter, fenced, token_lcp,
)


def arena(provider="vllm_paged", **settings):
    return PromptArena([("boot", 1, "work")], profile=CachePhysicsProfile(provider, **settings))


class CacheTests(unittest.TestCase):
    def test_lcp_tracks_partial_block_instead_of_block_tags(self):
        a = arena()
        r1 = a.commit_turn(ephemeral_blocks=[("old", 1, "x"*80+"a")])
        r2 = a.commit_turn(ephemeral_blocks=[("new", 300, "x"*80+"b")])
        n = len(fenced("work")) + len("[context]\n") + 80
        self.assertEqual(token_lcp(r1.cache.token_ids, r2.cache.token_ids), n)
        self.assertEqual(r2.cache.token_lcp, n)
        self.assertEqual(r2.cached_tokens, n // 16 * 16)
        self.assertEqual(r2.prompt_tokens, len(r2.cache.token_ids))
        self.assertEqual(r2.cache.uncached_tokens, r2.prompt_tokens % 16)
        self.assertEqual(r2.cache.write_tokens % 16, 0)
        self.assertEqual(r2.cache.rendered_prompt, fenced("work")+fenced("x"*80+"b"))

    def test_seam_prevention_and_repricing(self):
        tokenizer = DemoBPE()
        a = PromptArena([("b", 1, "work")], profile={"provider":"openai"}, tokenizer=tokenizer)
        r = a.commit_turn(turn_content="bench")
        self.assertNotEqual(tokenizer.encode("workbench"), tokenizer.encode("work")+tokenizer.encode("bench"))
        self.assertEqual(r.cache.raw_seam_merges, (1,))
        self.assertTrue(r.cache.fence_verified)
        self.assertEqual(list(r.cache.token_ids), tokenizer.encode(r.cache.rendered_prompt))
        self.assertEqual(r.cached_tokens, 0)
        self.assertEqual(r.cache.uncached_tokens, r.prompt_tokens)

    def test_lying_delimiter_refuses_transactionally(self):
        class UnsafeFence(ByteTokenizer):
            def encode(self, text):
                return super().encode(text.replace("[/context]\n[context]", "one"))

        a = PromptArena([("b", 1, "b")], profile={"provider":"openai"}, tokenizer=UnsafeFence())
        a.stage_upsert("key", 1, "val", lod=0)
        with self.assertRaisesRegex(ValueError, "delimiter"):
            a.commit_turn(turn_timestamp=40)
        self.assertEqual(a.effective_state(), {})
        self.assertEqual(a.active_persistent_lods(), {"key": 0})
        a.clear_pending_upserts()
        self.assertEqual(a.commit_turn(turn_timestamp=1).turn_index, 0)

    def test_cap_after_encoding_is_transactional_and_slices_are_physical(self):
        a = PromptArena([("b", 1, "B")], hard_token_cap=60, profile={"provider":"gemini"})
        a.stage_upsert("x", 1, "😃"*20)
        with self.assertRaisesRegex(ValueError, "hard_token_cap"):
            a.commit_turn(turn_timestamp=500)
        a.clear_pending_upserts()
        mmu = ContextMMU(arena=a, mipmap=MipmapDAG([
            ContextAtom("guard", (LODSlice(0, 1, 1.0, "guard(x)"),))
        ]), reflex=ReflexRouter([PatternRule("fail", "guard")]))
        step = mmu.step(event_text="fail", turn_tokens=1, turn_timestamp=4)
        self.assertEqual(step.packing.slices, ())
        self.assertEqual(step.receipt.turn_index, 0)
        self.assertLessEqual(step.receipt.prompt_tokens, 60)

    def test_prices_shift_threshold_and_expired_turns_pay_no_invalidation(self):
        a = arena("anthropic", min_prefix_tokens=1)
        a.stage_upsert("v", 1, "one")
        first = a.commit_turn(turn_timestamp=0)
        self.assertEqual(first.cache.billed_token_pct, first.prompt_tokens * 125)
        a.stage_upsert("v", 1, "two")
        for t in range(1, 13):
            r = a.commit_turn(turn_timestamp=t)
            self.assertFalse(r.compacted)
            self.assertEqual(r.rewrite_cost_pct, r.live_state_tokens * 125)
            self.assertEqual(r.cumulative_waste_pct, t * r.dead_tokens * 10)
        r = a.commit_turn(turn_timestamp=13)
        self.assertEqual(r.compaction_reason, "ski_rental_threshold")
        self.assertEqual(r.cumulative_waste_pct, 0)
        a.stage_upsert("v", 1, "new")
        warm = a.commit_turn(turn_timestamp=313)
        self.assertFalse(warm.cache.cold_wake)
        self.assertGreater(warm.cached_tokens, 0)
        with self.assertRaisesRegex(ValueError, "backwards"):
            a.commit_turn(turn_timestamp=10)
        cold = a.commit_turn(turn_timestamp=614)
        self.assertTrue(cold.cache.cold_wake)
        self.assertEqual(cold.compaction_reason, "ttl_cold_wake")
        self.assertEqual((cold.dead_tokens, cold.cached_tokens, cold.rewrite_cost_pct), (0, 0, 0))
        self.assertGreater(cold.cache.billed_token_pct, 0)
        self.assertEqual([b.tier for b in cold.blocks], ["L0", "L1"])
        self.assertEqual(cold.blocks[1].content, "new")

    def test_anthropic_uses_only_prior_persistent_writes(self):
        a = arena("anthropic", min_prefix_tokens=1)
        for t in range(9):
            r = a.commit_turn(turn_content=f"history {t}", ephemeral_blocks=[("tmp", 2, "volatile")])
            self.assertLessEqual(len(r.cache.breakpoints), 4)
            self.assertLess(max(r.cache.breakpoints), len(r.blocks) - 1)
            self.assertEqual(r.cache.uncached_tokens, r.ephemeral_l3_tokens)
            self.assertEqual(r.cache.billed_token_pct, r.cached_tokens*10 + r.cache.write_tokens*125
                             + r.ephemeral_l3_tokens*100)
            if t:
                self.assertEqual(r.cached_tokens, old_end)
            old_end = r.prompt_tokens - r.ephemeral_l3_tokens

    def test_page_floors_and_ttl(self):
        for provider, size in (("openai", 128), ("gemini", 64), ("vllm_paged", 16)):
            p = CachePhysicsProfile(provider, min_prefix_tokens=1024)
            self.assertEqual(CachePhysicsProfile(**asdict(p)), p)
            self.assertEqual(p.page_hit(1023, 3000), 0)
            self.assertEqual(p.page_hit(1024+size-1, 3000), 1024)
        self.assertEqual(CachePhysicsProfile("vllm_paged").page_hit(32, 32), 16)
        with self.assertRaises(ValueError):
            CachePhysicsProfile("openai", page_size=0)
        with self.assertRaises(ValueError):
            CachePhysicsProfile("anthropic", write_pct=99)
        with self.assertRaises(ValueError):
            PromptArena([("b", 1, "")], tokenizer=ByteTokenizer())

    def test_wire_lods_use_measured_cost_before_order_validation(self):
        from context_mmu.reference import ReferenceEngine

        config = {"arena":{"boot_blocks":[["b", 1, "z"]], "profile":{"provider":"openai"}},
                  "atoms":[{"atom_id":"x", "base_prior":1.0, "lods":[
                      {"level":0,"tokens":1,"scale":0.5,"content":"a"},
                      {"level":1,"tokens":1,"scale":1.0,"content":"aa"}]}]}
        result = ReferenceEngine(config).step({})
        self.assertEqual(result["packing"]["slices"][0]["level"], 1)
        self.assertEqual(result["packing"]["total_tokens"], len(fenced("aa")))
        del config["arena"]["profile"]
        with self.assertRaisesRegex(ValueError, "strictly increase"):
            ReferenceEngine(config)
