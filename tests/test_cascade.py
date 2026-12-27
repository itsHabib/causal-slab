"""Observe the exact contexts and budgets sent across the Tier 3 boundary."""
from concurrent.futures import ThreadPoolExecutor
import json
from unittest import TestCase

from context_mmu import ContextAtom, LODSlice, MipmapDAG, PatternRule, ReflexRouter, fenced
from context_mmu.cascade import CascadeDecision, CascadeEscalationMMU

VIOLATION = CascadeDecision(0, violated_constraints=("ERR_MISSING",))
TOP2 = CascadeDecision(1, conformal_top2=("send", "repair"))
TWINS = CascadeDecision(2, twin_repairs=("split", "wait"))


def bridge(teacher, *, rules=None, **limits):
    def atom(key, content, requires=()):
        return ContextAtom(key, (LODSlice(0, 1, 1, content),), requires=requires,
                           base_prior=100, tags=frozenset({key}))

    graph = MipmapDAG([
        atom("types", "Quota type"),
        ContextAtom("policy", (LODSlice(0, 1, 0.5, "sig"), LODSlice(1, 2, 1, "policy details")),
                    requires=(("types", 0),)),
        atom("validator", "validation guidance", (("policy", 1),)),
        atom("rank", "ranking guidance"),
        atom("repair", "repair guidance"),
        atom("unrelated", "UNRELATED BODY"),
    ])
    reflex = ReflexRouter(rules if rules is not None else [
        PatternRule("ERR_MISSING", "validator"),
        PatternRule('missing "name"', "validator"),
        PatternRule("conformal_top2", "rank"),
        PatternRule("twin_repairs", "repair"),
        PatternRule("unrelated", "unrelated"),
    ])
    return CascadeEscalationMMU(mipmap=graph, reflex=reflex, teacher=teacher, **limits)


class EscalationTests(TestCase):
    def test_direct_answer_never_renders_or_records_a_teacher_label(self):
        adapter = bridge(self.fail, max_calls=0, max_input_tokens=1)
        for tier in range(3):
            result = adapter.resolve(CascadeDecision(tier, answer="defer"), task="small")
            self.assertEqual(result.answer, "defer")
            self.assertEqual(result.tier, tier)
            self.assertEqual(result.used_atoms, ())
            self.assertEqual(result.lods, {})
            self.assertEqual(result.input_tokens, 0)
            with self.assertRaisesRegex(ValueError, "no teacher label"):
                result.teacher_row()
        self.assertEqual(adapter.calls_used, 0)

    def test_prompt_contains_every_prerequisite_once_and_only_attributed_atoms(self):
        sent = []
        adapter = bridge(lambda r: sent.append(r) or "yes", max_calls=3)
        a = adapter.resolve(VIOLATION, task="first unrelated")
        b = adapter.resolve(TOP2, task="second")
        c = adapter.resolve(TWINS, task="third")
        self.assertEqual(a.used_atoms, ("types", "policy", "validator"))
        self.assertEqual(a.lods, {"types": 0, "policy": 1, "validator": 0})
        self.assertEqual(b.used_atoms, ("rank",))
        self.assertEqual(c.used_atoms, ("repair",))
        self.assertEqual(sent[0].prompt.count(fenced("Quota type")), 1)
        self.assertTrue(sent[0].prompt.endswith("".join(map(
            fenced, ["Quota type", "policy details", "validation guidance"]
        ))))
        self.assertNotIn("first", sent[1].prompt)
        self.assertNotIn("validation guidance", sent[1].prompt)
        self.assertNotIn("ranking guidance", sent[2].prompt)
        for item, request in zip((a, b, c), sent, strict=True):
            self.assertNotIn("UNRELATED BODY", request.prompt)
            self.assertEqual(item.tier, 3)
            self.assertEqual(item.input_tokens, len(request.prompt.encode()))
            self.assertEqual(item.output_tokens, 3)
            row = json.loads(json.dumps(item.teacher_row()))
            self.assertEqual(row["teacher_output"], "yes")
            self.assertIn(item.decision.reason, row["input"])
            self.assertEqual(row["lods"], item.lods)
            self.assertEqual(row["used_atoms"], list(item.used_atoms))
            self.assertNotIn("prompt", row)

    def test_formatting_cannot_trigger_a_teacher_call(self):
        for pattern in ("- ERR_MISSING", "violated_constraints\n- ERR_MISSING", "ERR_MISSING\n- next"):
            with self.subTest(pattern=pattern):
                adapter = bridge(self.fail, rules=[PatternRule(pattern,"unrelated")])
                case = CascadeDecision(0, violated_constraints=("ERR_MISSING","next"))
                with self.assertRaisesRegex(ValueError,"no indexed evidence"):
                    adapter.resolve(case,task="fix")
                self.assertEqual(adapter.calls_used,0)

    def test_independent_matches_share_a_prompt_without_bullet_rules(self):
        rules = [PatternRule("- ERR_MISSING","unrelated",weight=200),
                 PatternRule("ERR_MISSING","validator"), PatternRule("second","rank")]
        sent = []
        adapter = bridge(lambda r: sent.append(r.prompt) or "ok", rules=rules)
        case = CascadeDecision(0, violated_constraints=("ERR_MISSING","second"))
        result = adapter.resolve(case,task="fix")
        self.assertEqual(set(result.used_atoms), {"validator","types","policy","rank"})
        self.assertNotIn("UNRELATED BODY",sent[0])

    def test_quoted_evidence_is_routed_literally(self):
        signal = CascadeDecision(0, violated_constraints=('missing "name"',))
        self.assertEqual(bridge(lambda r: "ok").resolve(signal, task="fix").used_atoms[-1], "validator")

    def test_exact_budget_and_one_token_short(self):
        first = bridge(lambda r: "ok").resolve(VIOLATION, task="é")
        adapter = bridge(self.fail, max_input_tokens=first.input_tokens-1)
        with self.assertRaisesRegex(ValueError, "prerequisites"):
            adapter.resolve(VIOLATION, task="é")
        self.assertEqual(adapter.calls_used, 0)
        exact = bridge(lambda r: "ok", max_input_tokens=first.input_tokens)
        self.assertEqual(exact.resolve(VIOLATION, task="é"), first)

    def test_empty_and_oversized_inputs_do_not_spend_calls(self):
        adapter = bridge(self.fail, max_input_tokens=512)
        with self.assertRaisesRegex(ValueError, "no indexed evidence"):
            adapter.resolve(CascadeDecision(0, violated_constraints=("unknown",)), task="fix")
        with self.assertRaisesRegex(ValueError, "hard_token_cap"):
            adapter.resolve(VIOLATION, task="a"*512)
        self.assertEqual(adapter.calls_used, 0)

    def test_callback_failure_is_visible_and_spends_its_attempt(self):
        def broken(request):
            raise TimeoutError("teacher unavailable")

        adapter = bridge(broken)
        with self.assertRaisesRegex(TimeoutError, "unavailable"):
            adapter.resolve(VIOLATION, task="test")
        with self.assertRaisesRegex(RuntimeError, "budget exhausted"):
            adapter.resolve(VIOLATION, task="retry")
        self.assertEqual(adapter.calls_used, 1)

    def test_callback_output_is_capped_and_counted_in_token_ids(self):
        def oversize(req):
            self.assertEqual(req.max_output_tokens, 1)
            return "é"

        adapter = bridge(oversize, max_output_tokens=1)
        with self.assertRaisesRegex(ValueError, "output token budget"):
            adapter.resolve(VIOLATION, task="test")
        self.assertEqual(adapter.calls_used, 1)
        with self.assertRaisesRegex(ValueError, "teacher response"):
            bridge(lambda req: "").resolve(TWINS, task="test")

    def test_concurrent_requests_cannot_overdraw_the_cap(self):
        adapter = bridge(lambda req: "ok", max_calls=2)
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = [pool.submit(adapter.resolve, TWINS, task="test") for _ in range(8)]
        self.assertEqual(adapter.calls_used, 2)
        self.assertEqual(sum(f.exception() is None for f in results), 2)
        for failed in (f for f in results if f.exception() is not None):
            with self.assertRaisesRegex(RuntimeError, "budget exhausted"):
                failed.result()

    def test_bad_decisions_and_limits_are_refused(self):
        for kwargs in (dict(tier=3, answer="x"), dict(tier=0), dict(tier=1, conformal_top2=("a",)),
                       dict(tier=2, twin_repairs=("a", "a")), dict(tier=2, twin_repairs="ab"),
                       dict(tier=0, answer="local", violated_constraints=["err"])):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                CascadeDecision(**kwargs)
        for kwargs in (dict(max_calls=-1), dict(max_calls=True), dict(max_input_tokens=0),
                       dict(max_output_tokens=0), dict(max_output_tokens=float("inf"))):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                bridge(self.fail, **kwargs)
