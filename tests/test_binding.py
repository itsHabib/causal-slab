from decimal import Decimal
from fractions import Fraction
import math
import unittest
from unittest.mock import patch

from context_mmu import Engine


CONFIG = {"arena": {"boot_blocks": [["rules", 4, "boot"]]}}


def single(name, tokens, value, requires=()):
    return dict(
        atom_id=name,
        lods=[dict(level=0, tokens=tokens, content=name, scale=1.0)],
        base_prior=value,
        requires=list(requires),
    )


class FallbackTests(unittest.TestCase):
    def test_missing_extension_selects_python(self):
        with patch("context_mmu.binding.find_spec", return_value=None):
            engine = Engine(CONFIG)
        self.assertEqual(engine.backend, "python")
        self.assertEqual(engine.step({})["receipt"]["prompt_tokens"], 4)
        with self.assertRaises(ValueError):
            Engine(CONFIG, backend="unavailable")

    def test_exact_real_gap_and_closure(self):
        # Density prefers A, but B and C together win.
        engine = Engine(
            dict(CONFIG, atoms=[single("a", 6, 8), single("b", 5, 6), single("c", 5, 6)]),
            backend="python",
        )
        result = engine.pack(10)
        self.assertEqual([x["atom_id"] for x in result["slices"]], ["b", "c"])
        self.assertAlmostEqual(result["diagnostics"]["optimality_gap"], 1 / 3)
        self.assertEqual(engine.pack(10, solver="celf")["objective_value"], 8)
        dep = Engine(
            dict(CONFIG, atoms=[single("d", 1, 0), single("a", 2, 7, [["d", 0]])]), backend="python"
        )
        self.assertEqual(dep.pack(2)["slices"], [])
        self.assertEqual([x["atom_id"] for x in dep.pack(3)["slices"]], ["d", "a"])

    def test_active_atom_cutoff(self):
        atoms = [single(str(k), 1, 1) for k in range(65)]
        too_many = Engine(dict(CONFIG, atoms=atoms), backend="python").pack(20)
        self.assertEqual(too_many["diagnostics"]["fallback"], "active_atom_limit")
        self.assertIsNone(too_many["diagnostics"]["optimality_gap"])
        solved = Engine(dict(CONFIG, atoms=atoms[:64]), backend="python").pack(20)
        self.assertEqual(solved["diagnostics"]["solver"], "exact")
        self.assertEqual(solved["diagnostics"]["optimality_gap"], 0)

    def test_shared_foundations_do_not_exhaust_the_search(self):
        from bench.replay_bakeoff import build_realistic_workload

        dag, router, events = build_realistic_workload()
        event = events[1]
        scores, _ = router.route(event["text"], event["metrics"])
        plan = dag.pack(240, scores, solver="auto")
        self.assertEqual(plan.diagnostics["solver"], "exact")
        self.assertAlmostEqual(plan.objective_value, 22.92)
        self.assertLessEqual(plan.total_tokens, 240)

    def test_inputs_and_retry_are_transactional(self):
        settings = dict(arena=dict(CONFIG["arena"], hard_token_cap=10))
        engine = Engine(settings, backend="python")
        for bad in (
            {"event": "typo"},
            {"turn_tokens": False},
            {"metrics": {"x": math.inf}},
            {"observations": [math.nan]},
            {"upserts": [dict(key="x", tokens=100, content="x")], "observations": [5]},
        ):
            with self.assertRaises(ValueError):
                engine.step(bad)
        self.assertEqual(
            engine.step({"observations": [1]}),
            Engine(settings, backend="python").step({"observations": [1]}),
        )

    def test_no_binary64_rounding_of_exact_inputs(self):
        x = 2**100 + 1
        intervals = [
            dict(metric=key, lo=v, hi=v, atom_id=key)
            for key, v in (("id", x), ("p", Fraction(1, 3)), ("q", Decimal("0.15")))
        ]
        engine = Engine(dict(CONFIG, intervals=intervals), backend="python")
        scores = engine.step(dict(metrics=dict(id=x, p=Fraction(1, 3), q=Decimal("0.15"))))[
            "reflex_scores"
        ]
        self.assertEqual(set(scores), {"id", "p", "q"})
        self.assertFalse(engine.step(dict(metrics=dict(id=x + 1, p=1 / 3, q=0.15)))["reflex_scores"])
