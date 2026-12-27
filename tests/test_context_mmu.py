"""Unit, property, and red-team regression tests for ContextMMU."""

from __future__ import annotations

from decimal import Decimal
import itertools
import random
import unittest

from context_mmu import (
    AhoCorasickAutomaton,
    ContextAtom,
    ContextMMU,
    DGIMWindow,
    IntervalRule,
    LODSlice,
    MipmapDAG,
    NumericIntervalIndex,
    PatternRule,
    PromptArena,
    ReflexRouter,
    SurpriseStreamGate,
)


class ReflexAutomatonTests(unittest.TestCase):
    def test_overlapping_and_nested_patterns_match_bruteforce(self) -> None:
        rules = [
            PatternRule("he", "a_he", 1.0, whole_token=False),
            PatternRule("she", "a_she", 2.0, whole_token=False),
            PatternRule("his", "a_his", 1.5, whole_token=False),
            PatternRule("hers", "a_hers", 3.0, whole_token=False),
            PatternRule("ERR_TIMEOUT", "a_timeout", 4.0, whole_token=True),
        ]
        ac = AhoCorasickAutomaton(rules)
        text = "ushers saw HIS ERR_TIMEOUT, not ERR_TIMEOUT_2!"
        hits = ac.scan(text)
        got_ids = sorted(h.atom_id for h in hits)
        self.assertEqual(got_ids, ["a_he", "a_hers", "a_his", "a_she", "a_timeout"])

    def test_unicode_turkish_i_preserves_index_boundaries(self) -> None:
        # Regression: 'İ'.lower() expands to 2 codepoints; ASCII fold must not shift indices!
        ac = AhoCorasickAutomaton([PatternRule("x", "atom_x", 1.0, whole_token=True)])
        self.assertEqual(ac.scan("İx"), [])
        self.assertEqual([h.atom_id for h in ac.scan("İ x")], ["atom_x"])

    def test_large_int_precision_and_decimal_metrics_and_case_dedupe(self) -> None:
        # Regressions: 2**53 vs 2**53+1, Decimal metrics, case-variant dedupe
        big = 1 << 53
        router = ReflexRouter(
            patterns=[
                PatternRule("Timeout", "a_to", 1.0),
                PatternRule("timeout", "a_to", 1.0),
            ],
            intervals=[
                IntervalRule("seq_id", big, big, "a_exact", 2.0),
                IntervalRule("err_dec", 0.05, 0.25, "a_dec", 1.5),
            ],
        )
        scores_miss, _ = router.route("saw timeout", {"seq_id": big + 1, "err_dec": Decimal("0.10")})
        self.assertNotIn("a_exact", scores_miss)
        self.assertAlmostEqual(scores_miss["a_to"], 1.0)
        self.assertAlmostEqual(scores_miss["a_dec"], 1.5)

        scores_hit, _ = router.route("timeout", {"seq_id": big})
        self.assertAlmostEqual(scores_hit["a_exact"], 2.0)

    def test_interval_tree_matches_bruteforce_across_random_stabs(self) -> None:
        rng = random.Random(42)
        rules: list[IntervalRule] = []
        for idx in range(60):
            a = rng.uniform(-50.0, 50.0)
            b = a + rng.uniform(0.0, 35.0)
            metric = "lat_ms" if idx % 2 == 0 else "err_rate"
            rules.append(IntervalRule(metric, round(a, 3), round(b, 3), f"atom_{idx}", 1.25))
        tree = NumericIntervalIndex(rules)

        for _ in range(100):
            probe = {"lat_ms": rng.uniform(-60.0, 90.0), "err_rate": rng.uniform(-60.0, 90.0)}
            got = sorted((h.atom_id, h.reason) for h in tree.query(probe))
            expected = sorted(
                (r.atom_id, f"metric:{r.metric}[{r.lo},{r.hi}]")
                for r in rules
                if r.lo <= probe[r.metric] <= r.hi
            )
            self.assertEqual(got, expected)


class MipmapCELFTests(unittest.TestCase):
    def _sample_dag(self) -> MipmapDAG:
        atoms = [
            ContextAtom(
                "sig_verdict",
                (
                    LODSlice(0, 12, 0.5, "struct Verdict { ok: bool, code: str }"),
                    LODSlice(1, 36, 1.0, "struct Verdict full contract..."),
                ),
                tags=frozenset({"types"}),
            ),
            ContextAtom(
                "sig_guard",
                (
                    LODSlice(0, 15, 0.45, "fn verify(state, act) -> Verdict"),
                    LODSlice(1, 48, 1.0, "fn verify preconditions + invariants..."),
                ),
                tags=frozenset({"guard", "types"}),
                requires=(("sig_verdict", 0),),
            ),
            ContextAtom(
                "impl_guard_a",
                (
                    LODSlice(0, 20, 0.35, "impl_guard_a stub"),
                    LODSlice(1, 60, 0.75, "impl_guard_a summary"),
                    LODSlice(2, 130, 1.0, "impl_guard_a full source"),
                ),
                tags=frozenset({"guard", "redundancy_cluster"}),
                requires=(("sig_guard", 0),),
            ),
            ContextAtom(
                "impl_guard_b_clone",
                (
                    LODSlice(0, 20, 0.35, "impl_guard_b stub"),
                    LODSlice(1, 60, 0.75, "impl_guard_b summary"),
                    LODSlice(2, 130, 1.0, "impl_guard_b full source"),
                ),
                tags=frozenset({"guard", "redundancy_cluster"}),
                requires=(("sig_guard", 0),),
            ),
            ContextAtom(
                "repair_playbook",
                (
                    LODSlice(0, 18, 0.4, "repair header"),
                    LODSlice(1, 55, 1.0, "repair step-by-step protocol"),
                ),
                tags=frozenset({"repair"}),
                requires=(("sig_verdict", 0),),
            ),
        ]
        return MipmapDAG(atoms, tag_weights={"redundancy_cluster": 4.0, "guard": 2.5, "repair": 3.5, "types": 1.5})

    def test_higher_lod_self_refresh_when_pulled_as_prerequisite(self) -> None:
        # Regression: D0=(4,1), D1=(5,10), A=(1,20) req D0, X=(1,3), budget=6 -> optimum 30.0
        atoms = [
            ContextAtom("D", (LODSlice(0, 4, 0.1, "d0"), LODSlice(1, 5, 1.0, "d1")), base_prior=10.0),
            ContextAtom("A", (LODSlice(0, 1, 1.0, "a0"),), base_prior=20.0, requires=(("D", 0),)),
            ContextAtom("X", (LODSlice(0, 1, 1.0, "x0"),), base_prior=3.0),
        ]
        plan = MipmapDAG(atoms).pack(budget_tokens=6)
        self.assertAlmostEqual(plan.objective_value, 30.0)
        self.assertEqual([(s.atom_id, s.level) for s in plan.slices], [("D", 1), ("A", 0)])

    def test_shared_hub_star_bundle_defeats_decoy_trap(self) -> None:
        # Regressions: shared prerequisite hub P with 10 high-value dependents vs decoys
        atoms = [ContextAtom("P", (LODSlice(0, 50, 1.0, "hub"),), base_prior=0.0)]
        for i in range(10):
            atoms.append(ContextAtom(f"D{i}", (LODSlice(0, 5, 1.0, f"d{i}"),), base_prior=10.0, requires=(("P", 0),)))
        for j in range(20):
            atoms.append(ContextAtom(f"E{j}", (LODSlice(0, 5, 1.0, f"e{j}"),), base_prior=1.0))
        plan = MipmapDAG(atoms).pack(budget_tokens=100)
        self.assertAlmostEqual(plan.objective_value, 100.0)
        self.assertEqual(plan.total_tokens, 100)

    def test_physical_l3_token_accounting_on_satisfied_lod_upgrade(self) -> None:
        # Regression: upgrading pre-satisfied L0 (10 tok) to L1 (100 tok) emits 100 tok in L3!
        atoms = [ContextAtom("A", (LODSlice(0, 10, 0.1, "a0"), LODSlice(1, 100, 1.0, "a1")), base_prior=10.0)]
        dag = MipmapDAG(atoms)
        # With budget=95, full 100-tok L1 replacement slice cannot fit physically in L3!
        plan_95 = dag.pack(budget_tokens=95, satisfied_lods={"A": 0})
        self.assertEqual(plan_95.slices, ())
        plan_100 = dag.pack(budget_tokens=100, satisfied_lods={"A": 0})
        self.assertEqual(plan_100.total_tokens, 100)
        self.assertEqual(sum(s.tokens for s in plan_100.slices), 100)

    def test_deep_chain_no_recursion_error_and_transitive_topo_order(self) -> None:
        # Regressions: 1,500-deep chain + A -> B -> C with B already satisfied
        chain = [ContextAtom("n_0000", (LODSlice(0, 1, 1.0, "0"),), base_prior=1.0)]
        for i in range(1, 1500):
            chain.append(
                ContextAtom(f"n_{i:04d}", (LODSlice(0, 1, 1.0, str(i)),), base_prior=1.0, requires=((f"n_{i-1:04d}", 0),))
            )
        deep_dag = MipmapDAG(chain)
        self.assertEqual(len(deep_dag.atoms), 1500)

        # A -> B -> C where B is pre-satisfied: C must still render BEFORE A!
        abc = MipmapDAG([
            ContextAtom("A", (LODSlice(0, 5, 1.0, "A"),), base_prior=5.0, requires=(("B", 0),)),
            ContextAtom("B", (LODSlice(0, 5, 1.0, "B"),), base_prior=1.0, requires=(("C", 0),)),
            ContextAtom("C", (LODSlice(0, 5, 1.0, "C"),), base_prior=1.0),
        ])
        plan = abc.pack(budget_tokens=20, satisfied_lods={"B": 0})
        self.assertEqual([s.atom_id for s in plan.slices], ["C", "A"])

    def test_celf_near_optimal_against_exact_bruteforce_oracle(self) -> None:
        dag = self._sample_dag()
        scores = {"impl_guard_a": 2.2, "repair_playbook": 2.0}
        budget = 140
        plan = dag.pack(budget, scores)

        atom_ids = list(dag.atoms.keys())
        domains = [range(-1, len(dag.atoms[aid].lods)) for aid in atom_ids]
        best_exact = 0.0
        for combo in itertools.product(*domains):
            assign = {aid: lvl for aid, lvl in zip(atom_ids, combo) if lvl >= 0}
            tok = sum(dag.atoms[aid].lods[lvl].tokens for aid, lvl in assign.items())
            if tok > budget:
                continue
            closed = all(
                assign.get(dep, -1) >= min_lod
                for aid in assign
                for dep, min_lod in dag.atoms[aid].requires
            )
            if not closed:
                continue
            val = dag.evaluate_objective(assign, scores)
            if val > best_exact:
                best_exact = val

        self.assertGreater(best_exact, 0.0)
        self.assertGreaterEqual(plan.objective_value / best_exact, 0.92)


class ArenaAndHardCapTests(unittest.TestCase):
    def test_hard_token_cap_enforced_strictly_and_transactionally(self) -> None:
        # Regressions: boot=cap=1 + hist=1 refuses; history & L3 evict cleanly under cap
        tight = PromptArena([("boot", 1, "B")], hard_token_cap=1)
        with self.assertRaises(ValueError):
            tight.commit_turn(turn_tokens=1, turn_content="x")

        capped = PromptArena([("boot", 50, "B")], hard_token_cap=150)
        capped.stage_upsert("a", 40, "a1")
        r0 = capped.commit_turn(turn_tokens=25, turn_content="t0", ephemeral_blocks=[("e1", 30, "E1"), ("e2", 30, "E2")])
        self.assertLessEqual(r0.prompt_tokens, 150)
        self.assertEqual(r0.dropped_l3_tokens, 30)

        for i in range(1, 6):
            capped.stage_upsert("a", 40, f"a{i+1}")
            ri = capped.commit_turn(turn_tokens=30, turn_content=f"t{i}", ephemeral_blocks=[("e", 25, "E")])
            self.assertLessEqual(ri.prompt_tokens, 150)

    def test_lod_none_overwrite_clears_persistent_prerequisite(self) -> None:
        # Regression: stage P@0 then overwrite P with lod=None -> A (requires P@0) must NOT assume P@0 live!
        atoms = [
            ContextAtom("P", (LODSlice(0, 20, 0.5, "p0"),), base_prior=0.1),
            ContextAtom("A", (LODSlice(0, 15, 1.0, "a0"),), base_prior=10.0, requires=(("P", 0),)),
        ]
        mmu = ContextMMU(
            arena=PromptArena([("boot", 10, "B")], hard_token_cap=45),
            mipmap=MipmapDAG(atoms),
            reflex=ReflexRouter([PatternRule("NEED_A", "A", 5.0)]),
            l3_budget_tokens=18,  # Enough for A (15) alone, NOT enough for P (20) + A (15) = 35!
        )
        mmu.stage_state_delta("P", 10, "p0_live", lod=0)
        s1 = mmu.step(event_text="NEED_A", turn_tokens=2)
        self.assertEqual([s.atom_id for s in s1.packing.slices], ["A"])

        # Overwrite P without an LOD (`lod=None`): A can no longer pack in an 18-tok L3 budget without P!
        mmu.stage_state_delta("P", 10, "p_unstructured", lod=None)
        s2 = mmu.step(event_text="NEED_A", turn_tokens=2)
        self.assertNotIn("A", [s.atom_id for s in s2.packing.slices])


class DGIMAndStreamTests(unittest.TestCase):
    def test_dgim_respects_theoretical_error_bound(self) -> None:
        rng = random.Random(1234)
        W = 128
        dgim = DGIMWindow(W, max_per_level=2)
        raw: list[int] = []
        for _ in range(500):
            bit = 1 if rng.random() < 0.28 else 0
            raw.append(bit)
            dgim.record(bool(bit))
            exact = sum(raw[-W:])
            est = dgim.estimate()
            if exact == 0:
                self.assertEqual(est, 0)
            else:
                self.assertLessEqual(abs(est - exact) / exact, 0.5 + 1e-9)

    def test_surprise_gate_warmup_and_outlier_winsorization(self) -> None:
        # Regressions: warmup detection, micro-jitter suppression, and outlier winsorization
        # 1. [0,0,0,0,0,1] -> exactly 1 window anomaly (tick 0 anchor is NOT an anomaly bit)
        g1 = SurpriseStreamGate(min_abs_delta=0.05)
        verdicts1 = [g1.observe(v) for v in [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]
        self.assertTrue(verdicts1[-1].admit_to_context)
        self.assertEqual(verdicts1[-1].window_anomalies, 1)

        # 2. Early warmup incident [0, 0, 0, 0, 1000] is caught immediately, never hidden!
        g2 = SurpriseStreamGate(min_abs_delta=0.05)
        verdicts2 = [g2.observe(v) for v in [0.0, 0.0, 0.0, 0.0, 1000.0]]
        self.assertTrue(verdicts2[-1].admit_to_context)

        # 3. Micro-jitter [100]*5 + [100.001] below min_abs_delta=0.05 is suppressed!
        g3 = SurpriseStreamGate(min_abs_delta=0.05)
        for _ in range(5):
            g3.observe(100.0)
        self.assertFalse(g3.observe(100.001).admit_to_context)

        # 4. Giant spike [50] does not blind detector to subsequent medium spike [5]
        g4 = SurpriseStreamGate(min_abs_delta=0.25, z_threshold=2.5)
        for v in [0.0, 1.0] * 4:
            g4.observe(v)
        self.assertTrue(g4.observe(50.0).admit_to_context)
        for v in [0.0, 1.0] * 15:
            g4.observe(v)
        self.assertTrue(g4.observe(5.0).admit_to_context)


if __name__ == "__main__":
    unittest.main()
