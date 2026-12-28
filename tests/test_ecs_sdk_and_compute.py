"""Tests for the ``ecs`` SDK and compute primitives."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
from pathlib import Path
import re
import struct
import time
import unittest

import context_mmu
import ecs
from ecs.__main__ import main as cli_main
from context_mmu.epistemic import CLAIM_STALE, CLAIM_VALID

ROOT = Path(__file__).resolve().parents[1]
PARITY_VECTOR = "a73a3823d1df40de8f94087087da56d04f60c5d47a429294bcb8378ffa0a0693"


def _mem(n: int = 28) -> ecs.ECS:
    mem = ecs.ECS(session_id="t", budget_tokens=8192, page_size=64)
    mem.pin_invariant("inv:a", "Requests carry signed tokens")
    for i in range(4):
        mem.observe_fact(f"fact:{i}", f"def h{i}(req):\n    return route(req, 1)\n" * 3)
    half = n // 2
    for i in range(half):
        mem.derive_claim(f"c:{i}", f"h{i % 4} routes v1", depends_on=[f"fact:{i % 4}"])
    for i in range(half, n):
        mem.derive_claim(f"c:{i}", f"c:{i - half} holds", depends_on=[f"c:{i - half}", "inv:a"])
    return mem


ALL_TRUE = staticmethod(lambda prefix, suffixes: [True] * len(suffixes))


class ECSSdkTests(unittest.TestCase):
    def test_both_packages_import(self):
        self.assertTrue(hasattr(context_mmu, "EpistemicGraph"))
        self.assertEqual(ecs.DEFAULT_MODEL, "ibm-granite/granite-4.2-3b")

    def test_observe_fact_auto_increments_revision(self):
        mem = ecs.ECS()
        self.assertEqual(mem.observe_fact("a.py", "one").rev, 1)
        self.assertEqual(mem.observe_fact("a.py", "two").rev, 2)

    def test_unchanged_fact_is_noop(self):
        mem = ecs.ECS()
        mem.observe_fact("a.py", "same")
        r = mem.observe_fact("a.py", "same")
        self.assertFalse(r.changed)
        self.assertEqual(r.rev, 1)

    def test_short_strings_build_valid_lod(self):
        mem = ecs.ECS()
        f = mem.observe_fact("x", "x", summary="a much longer summary than the content").fact
        self.assertEqual([s.level for s in f.lod_slices], [0])

    def test_lod_slices_strictly_increase(self):
        slices = ecs.build_lod_slices("line one\n" + "body\n" * 40, contract_slice="line one\nbody")
        toks = [s.tokens for s in slices]
        self.assertEqual([s.level for s in slices], list(range(len(slices))))
        self.assertEqual(toks, sorted(set(toks)))
        self.assertEqual(slices[-1].scale, 1.0)

    def test_derive_claim_resolves_string_and_tuple_refs(self):
        mem = ecs.ECS()
        mem.observe_fact("a", "alpha")
        mem.observe_fact("a", "alpha2")
        c = mem.derive_claim("c", "x", depends_on=["a"])
        self.assertEqual(c.requires, (("a", 2),))
        c2 = mem.derive_claim("c2", "y", depends_on=[("a", 2)])
        self.assertEqual(c2.requires, (("a", 2),))

    def test_derive_claim_unknown_dependency(self):
        with self.assertRaises(ValueError):
            ecs.ECS().derive_claim("c", "x", depends_on=["missing"])

    def test_mutation_marks_two_hop_cone(self):
        mem = _mem()
        r = mem.observe_fact("fact:0", "def h0(req):\n    return route(req, 2)\n")
        self.assertEqual(set(r.receipt.invalidated_claim_ids), {"c:0", "c:4", "c:8", "c:12", "c:14", "c:18", "c:22", "c:26"})
        self.assertEqual(len(mem.stale_cone()), 8)

    def test_stale_cone_topological(self):
        mem = _mem()
        mem.observe_fact("fact:0", "changed")
        order = mem.stale_cone()
        for cid in order:
            for dep, _ in mem.graph.get_claim(cid).requires:
                if dep in order:
                    self.assertLess(order.index(dep), order.index(cid))

    def test_step_prompt_never_lists_stale_as_valid(self):
        mem = _mem()
        mem.observe_fact("fact:0", "changed")
        b = mem.step_prompt()
        self.assertTrue(set(b.stale_claim_ids).isdisjoint(b.valid_claim_ids))
        valid_section = b.epistemic_footer.split("[STALE")[0]
        self.assertNotIn("c:0@", valid_section)
        self.assertIn("[STALE", b.epistemic_footer)

    def test_rule_out_blocks_reopen_and_shows_in_footer(self):
        mem = ecs.ECS()
        mem.observe_fact("a", "alpha")
        mem.propose_hypothesis("h", "cache bug", evidence=["a"])
        mem.rule_out("h", falsifying_trace="cleared cache, still fails")
        with self.assertRaises(ValueError):
            mem.propose_hypothesis("h", "cache bug again")
        self.assertIn("RULED_OUT", mem.step_prompt().epistemic_footer)

    def test_confirm_hypothesis(self):
        mem = ecs.ECS()
        mem.observe_fact("a", "alpha")
        mem.propose_hypothesis("h", "d", evidence=["a"])
        self.assertEqual(mem.confirm_hypothesis("h").status, "CONFIRMED")

    def test_pin_invariant_same_text_is_idempotent(self):
        mem = ecs.ECS()
        a = mem.pin_invariant("i", "p")
        self.assertIs(mem.pin_invariant("i", "p"), a)
        self.assertEqual(mem.pin_invariant("i", "q").rev, 2)

    def test_tool_decorator_ingests_output(self):
        mem = ecs.ECS()

        @ecs.tool(mem, fact_id="tool:ls")
        def ls():
            return {"files": ["a.py"]}

        self.assertEqual(ls(), {"files": ["a.py"]})
        self.assertIn("a.py", mem.graph.get_fact("tool:ls").full_content)

    def test_tool_decorator_callable_fact_id(self):
        mem = ecs.ECS()

        @ecs.tool(mem, fact_id=lambda path: f"file:{path}")
        def read(path):
            return f"contents of {path}"

        read("b.py")
        self.assertIsNotNone(mem.graph.get_fact("file:b.py"))

    def test_handover_excludes_stale(self):
        mem = _mem(8)
        mem.observe_fact("fact:1", "changed")
        cap = mem.handover(next_action="run tests")
        self.assertTrue({c.id for c in cap.valid_claims}.isdisjoint(cap.stale_invalidated_ids))
        self.assertIn("c:1", cap.stale_invalidated_ids)
        self.assertLessEqual(cap.total_tokens, cap.budget_tokens)

    def test_auto_verify_stale(self):
        engine = ecs.ECSComputeEngine(backend=lambda p, s: [True] * len(s))
        mem = ecs.ECS(compute=engine)
        mem.observe_fact("a", "alpha")
        mem.derive_claim("c", "x", depends_on=["a"])
        r = mem.observe_fact("a", "beta", auto_verify_stale=True)
        self.assertEqual(r.verification.verified, ("c",))
        self.assertEqual(mem.graph.get_claim("c").status, CLAIM_VALID)


class KVPlannerTests(unittest.TestCase):
    def test_hashes_are_chained_sha256(self):
        p = ecs.KVBlockTablePlanner(block_size=4)
        hashes, tail = p.hash_blocks([1, 2, 3, 4, 5, 6, 7, 8, 9])
        self.assertEqual(tail, 1)
        h0 = hashlib.sha256(p.root_hash().encode() + struct.pack("<4I", 1, 2, 3, 4)).hexdigest()
        self.assertEqual(hashes[0], h0)
        self.assertEqual(hashes[1], hashlib.sha256(h0.encode() + struct.pack("<4I", 5, 6, 7, 8)).hexdigest())

    def test_cross_sdk_parity_vector(self):
        # The same vector is asserted in bindings/node/test_ecs.mjs.
        hashes, _ = ecs.KVBlockTablePlanner(block_size=4, cache_salt="s").hash_blocks(list(b"abcdefgh"))
        self.assertEqual(hashes[-1], PARITY_VECTOR)

    def test_change_in_first_block_changes_every_later_hash(self):
        p = ecs.KVBlockTablePlanner(block_size=4)
        a, _ = p.hash_blocks(list(range(16)))
        b, _ = p.hash_blocks([99] + list(range(1, 16)))
        self.assertTrue(all(x != y for x, y in zip(a, b)))

    def test_salt_changes_root(self):
        self.assertNotEqual(ecs.KVBlockTablePlanner(cache_salt="a").root_hash(), ecs.KVBlockTablePlanner(cache_salt="b").root_hash())

    def test_reuse_counts_append_only(self):
        p = ecs.KVBlockTablePlanner(block_size=4)
        p.plan(list(range(10)))
        plan = p.plan(list(range(16)), frozen_prefix_tokens=4)
        self.assertEqual(plan.reused_vram_blocks, 2)
        self.assertEqual(plan.pinned_vram_blocks, 1)
        self.assertEqual(plan.newly_allocated_blocks, 2)

    def test_partial_block_never_reused(self):
        p = ecs.KVBlockTablePlanner(block_size=4)
        p.plan([1, 2, 3])
        plan = p.plan([1, 2, 3])
        self.assertEqual(plan.reused_vram_blocks, 0)
        self.assertEqual(plan.newly_allocated_blocks, 1)

    def test_vram_estimate_formula(self):
        plan = ecs.KVBlockTablePlanner(block_size=64).plan(list(range(128)))
        self.assertEqual(plan.kv_vram_bytes_estimate(), 2 * 32 * 8 * 128 * 2 * 64 * 2)
        with self.assertRaises(ValueError):
            plan.kv_vram_bytes_estimate(num_layers=0)

    def test_slab_turn_reuses_blocks(self):
        mem = _mem()
        mem.step_prompt()
        mem.observe_fact("fact:0", "changed body\n" * 4)
        b = mem.step_prompt()
        self.assertGreater(b.kv.reused_vram_blocks, 0)
        self.assertGreater(b.kv.newly_allocated_blocks, 0)


class VerifierTests(unittest.TestCase):
    def test_two_hop_reverification_in_waves(self):
        mem = _mem()
        mem.observe_fact("fact:0", "changed")
        v = mem.reverify_stale(verifier_fn=lambda p, s: [True] * len(s))
        self.assertEqual(len(v.waves), 2)
        self.assertEqual(v.batch_calls, 2)
        self.assertEqual(v.pruned_valid_claims, 20)
        self.assertEqual(len(v.verified), 8)
        self.assertFalse(mem.graph.stale_claims())
        self.assertTrue(all(mem.graph.is_claim_fresh(c) for c in mem.graph.claims()))
        self.assertEqual(mem.graph.get_claim("c:14").requires[0], ("c:0", 2))

    def test_shared_prefix_is_identical_across_suffixes(self):
        mem = _mem()
        mem.observe_fact("fact:0", "changed")
        seen = []
        mem.reverify_stale(verifier_fn=lambda p, s: seen.append(p) or [True] * len(s))
        self.assertEqual(len(set(seen)), 1)
        self.assertIn("FACT fact:0@r2", seen[0])

    def test_falsified_first_hop_quarantines_second_hop(self):
        mem = _mem()
        mem.observe_fact("fact:0", "changed")
        v = mem.reverify_stale(verifier_fn=lambda p, s: [(not x.startswith("c:0:"), "contradicted") for x in s])
        self.assertIn("c:0", v.falsified)
        self.assertIn("c:14", v.falsified)
        self.assertIn("upstream falsified", v.reasons["c:14"])
        self.assertEqual(mem.graph.get_claim("c:0").status, CLAIM_STALE)
        self.assertEqual(mem.graph.get_claim("c:4").status, CLAIM_VALID)

    def test_bad_verdict_shape_raises(self):
        mem = _mem(4)
        mem.observe_fact("fact:0", "changed")
        with self.assertRaises(ValueError):
            mem.reverify_stale(verifier_fn=lambda p, s: ["yes"] * len(s))

    def test_wrong_verdict_count_raises(self):
        mem = _mem(4)
        mem.observe_fact("fact:0", "changed")
        with self.assertRaises(ValueError):
            mem.reverify_stale(verifier_fn=lambda p, s: [])

    def test_ruled_out_dependency_is_quarantined_without_model_call(self):
        mem = ecs.ECS()
        mem.observe_fact("a", "alpha")
        mem.propose_hypothesis("h", "theory", evidence=["a"])
        mem.derive_claim("c", "follows from h", depends_on=["h", "a"])
        mem.rule_out("h", falsifying_trace="repro still fails")
        calls = []
        v = mem.reverify_stale(verifier_fn=lambda p, s: calls.append(s) or [True] * len(s))
        self.assertEqual(calls, [])
        self.assertEqual(v.falsified, ("c",))
        self.assertIn("ruled out", v.reasons["c"])

    def test_auto_verify_without_backend_raises(self):
        mem = ecs.ECS()
        mem.observe_fact("a", "alpha")
        mem.derive_claim("c", "x", depends_on=["a"])
        with self.assertRaises(ValueError):
            mem.observe_fact("a", "beta", auto_verify_stale=True)

    def test_no_backend_raises(self):
        with self.assertRaises(ValueError):
            ecs.ECS().reverify_stale()

    def test_local_parallel_backend(self):
        backend = ecs.LocalParallelBackend(lambda prefix, prompt: True)
        mem = _mem()
        mem.observe_fact("fact:2", "changed")
        v = mem.reverify_stale(verifier_fn=backend)
        self.assertEqual(backend.calls, v.batch_calls)
        self.assertEqual(v.backend, "local-parallel")

    def test_vllm_payload_shares_prefix(self):
        b = ecs.VLLMOpenAIBatchBackend()
        payload = b.build_payload("PREFIX\n", ["a", "b"])
        self.assertEqual(payload["model"], "ibm-granite/granite-4.2-3b")
        self.assertTrue(all(p.startswith("PREFIX\n") for p in payload["prompt"]))


class MipmapPipelineTests(unittest.TestCase):
    def test_submit_and_drain(self):
        pipe = ecs.AsyncMipmapPipeline()
        pipe.submit_blob("a.py", "import x\n\ndef f(a):\n    return a\n" * 10)
        ready = pipe.drain(timeout=10)
        pipe.close()
        toks = [s.tokens for s in ready["a.py"]]
        self.assertEqual(toks, sorted(set(toks)))

    def test_errors_are_recorded(self):
        pipe = ecs.AsyncMipmapPipeline(distiller=lambda raw: (_ for _ in ()).throw(RuntimeError("boom")))
        pipe.submit_blob("bad", "text")
        pipe.drain(timeout=10)
        pipe.close()
        self.assertIn("bad", pipe.errors)

    def test_get_ready_nonblocking(self):
        pipe = ecs.AsyncMipmapPipeline(distiller=lambda raw: (time.sleep(0.2), (raw[:1], raw[:2]))[1])
        pipe.submit_blob("slow", "abcdef")
        self.assertNotIn("slow", pipe.get_ready())
        self.assertIn("slow", pipe.drain(timeout=10))
        pipe.close()


class AdapterTests(unittest.TestCase):
    def setUp(self):
        mem = _mem(4)
        mem.step_prompt()
        mem.observe_fact("fact:0", "changed")
        self.bundle = mem.step_prompt(query="why?")

    def test_anthropic_cache_breakpoints(self):
        out = ecs.to_anthropic_messages(self.bundle)
        self.assertEqual(out["system"][0]["text"], self.bundle.l0_text)
        self.assertTrue(all(b["cache_control"] == {"type": "ephemeral"} for b in out["system"]))

    def test_openai_prefix_first(self):
        out = ecs.to_openai_messages(self.bundle)
        self.assertEqual(out[0]["content"], self.bundle.frozen_prefix)
        self.assertIn("why?", out[1]["content"])

    def test_gemini_split(self):
        out = ecs.to_gemini_contents(self.bundle)
        self.assertEqual(out["cached_content_prefix"], self.bundle.frozen_prefix)

    def test_vllm_request(self):
        out = ecs.to_vllm_granite_request(self.bundle)
        self.assertEqual(out["model"], "ibm-granite/granite-4.2-3b")
        self.assertEqual(out["metadata"]["kv_block_hashes"], list(self.bundle.kv.block_hashes))
        self.assertTrue(out["prompt"].startswith(self.bundle.frozen_prefix))


class CliAndHygieneTests(unittest.TestCase):
    def _run(self, *argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(cli_main(list(argv)), 0)
        return buf.getvalue()

    def test_cli_demo(self):
        out = self._run("demo")
        self.assertIn("8 of 28 claims STALE", out)

    def test_cli_inspect_and_handover(self):
        self.assertIn("kv", self._run("inspect"))
        self.assertIn("RULED_OUT", self._run("handover-demo"))

    def test_no_forbidden_model_names(self):
        pattern = re.compile(r"qwen|deepseek|\bglm\b|kimi|baichuan|minimax|\byi-", re.I)
        paths = list((ROOT / "ecs").glob("[!.]*.py")) + [ROOT / "README.md", ROOT / "scripts" / "hydrate_ecs_t4.py"]
        paths += [ROOT / "bindings" / "node" / "ecs.mjs", ROOT / "bindings" / "node" / "ecs.d.ts"]
        for path in paths:
            if path.exists():
                self.assertIsNone(pattern.search(path.read_text(encoding="utf-8")), path)

    def test_no_silent_except_pass(self):
        for path in (ROOT / "ecs").glob("[!.]*.py"):
            text = path.read_text(encoding="utf-8")
            self.assertIsNone(re.search(r"except[^\n]*:\s*\n\s*pass\b", text), path)

    def test_step_prompt_kv_covers_footer_and_query(self):
        from context_mmu.tokenizer import ByteTokenizer
        m = ecs.ECS(session_id="qtest", page_size=64, tokenizer=ByteTokenizer())
        m.observe_fact("f", "body " * 40)
        b0 = m.step_prompt(query="short")
        self.assertEqual(b0.kv.total_tokens, len(b0.prompt.encode("utf-8")))
        b1 = m.step_prompt(query="Q" * 1000)
        total_bytes = len(b1.prompt.encode("utf-8"))
        self.assertEqual(b1.kv.total_tokens, total_bytes)
        self.assertEqual(b1.kv.total_blocks, (total_bytes + 63) // 64)
        req = ecs.to_vllm_granite_request(b1)
        self.assertEqual(len(req["metadata"]["kv_block_hashes"]), total_bytes // 64)

    def test_anthropic_profile_and_custom_profile_block_size_sync(self):
        from context_mmu import CachePhysicsProfile

        m_anth = ecs.ECS(profile="anthropic")
        self.assertEqual(m_anth.profile.page_size, 1)
        m_custom = ecs.ECS(profile=CachePhysicsProfile("vllm_paged", page_size=16))
        self.assertEqual(m_custom.profile.page_size, 16)
        self.assertEqual(m_custom.compute.planner.block_size, 16)

    def test_no_local_machine_paths_in_tracked_sources(self):
        import subprocess

        tracked = subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True).splitlines()
        forbidden = re.compile(r"/" + r"Users/[A-Za-z0-9._-]+|/" + r"Volumes/[A-Za-z0-9._ -]+")
        for rel in tracked:
            p = ROOT / rel
            if not p.is_file() or p.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".ico"}:
                continue
            raw = p.read_bytes()
            if b"\x00" in raw:
                continue
            self.assertIsNone(forbidden.search(raw.decode("utf-8", errors="replace")), rel)

    def test_pep517_wheel_and_sdist_build_with_and_without_c_compiler(self):
        import os
        import subprocess
        import sys
        import tempfile
        import zipfile
        import _pep517_backend

        with tempfile.TemporaryDirectory() as tmp:
            sdist_name = _pep517_backend.build_sdist(tmp)
            self.assertTrue((Path(tmp) / sdist_name).is_file())

            # 1. Pure-Python fallback wheel (simulating missing Xcode / C compiler)
            old_env = os.environ.get("ECS_SKIP_NATIVE_BUILD")
            os.environ["ECS_SKIP_NATIVE_BUILD"] = "1"
            try:
                pure_whl = _pep517_backend.build_wheel(tmp)
            finally:
                if old_env is None:
                    os.environ.pop("ECS_SKIP_NATIVE_BUILD", None)
                else:
                    os.environ["ECS_SKIP_NATIVE_BUILD"] = old_env
            self.assertIn("py3-none-any.whl", pure_whl)
            with zipfile.ZipFile(Path(tmp) / pure_whl) as zf:
                names = set(zf.namelist())
                self.assertTrue({"ecs/__init__.py", "ecs/__main__.py", "ecs/cluster.py", "ecs/_native_ecs.c",
                                 "context_mmu/__init__.py", "causal_slab/__init__.py",
                                 "ecs/_studio/recorder.html", "ecs/_studio/recorder.css", "ecs/_studio/recorder.js",
                                 "ecs/_autograph_source.py", "ecs/_go/go.mod",
                                 "ecs/_go/autograph/internal/goparse/parse.go",
                                 "ecs/_go/autograph/internal/goparse/bridge/main.go"} <= names)
                self.assertIn(b"def parse_python", zf.read("ecs/_autograph_source.py"))
                self.assertFalse(any(n.endswith((".dylib", ".so")) for n in names))
                info = "causal_slab-1.0.0.dist-info/"
                self.assertIn(b"Version: 1.0.0\n", zf.read(info + "METADATA"))
                self.assertIn(b"ecs = ecs.__main__:main", zf.read(info + "entry_points.txt"))
            # Import from the wheel itself, isolated from the checkout and site packages.
            smoke = subprocess.run(
                [sys.executable, "-I", "-S", "-B", "-c",
                 "import sys; sys.path.insert(0, sys.argv[1]); import causal_slab, ecs; "
                 "assert ecs.__version__ == causal_slab.__version__ == '1.0.0'; "
                 "from ecs.__main__ import main; sys.exit(main(['mcp','--self-test']))",
                 str(Path(tmp) / pure_whl)],
                cwd=tmp, capture_output=True, check=True, timeout=15,
            )
            self.assertTrue(json.loads(smoke.stdout)["ok"])

            # 2. Default build (includes compiled libecs_native when C compiler works)
            nat_whl = _pep517_backend.build_wheel(tmp)
            self.assertTrue((Path(tmp) / nat_whl).is_file())


if __name__ == "__main__":
    unittest.main()
