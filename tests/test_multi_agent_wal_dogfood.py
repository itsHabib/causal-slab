"""Integration and accounting checks for the offline, three-process handoff."""
import inspect
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from causal_slab import CodeTokenizer, KVBlockTablePlanner
from examples import multi_agent_wal_dogfood as demo


class WalDogfood(unittest.TestCase):
    def test_replay_real_selector_edit_and_repair(self):
        cli = demo.ROOT / demo.CLI
        original = cli.read_bytes()
        run = subprocess.run([sys.executable, "-B", demo.__file__, "--explain"], cwd=demo.ROOT,
                             capture_output=True, text=True, timeout=90)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(cli.read_bytes(), original)
        report = json.loads(run.stdout)
        self.assertIn("test_incomplete_output_is_a_failure", report["command"])
        self.assertEqual(report["test_results"], [
            {"passed": True, "revision": 1},
            {"passed": False, "revision": 2},
            {"passed": True, "revision": 3},
        ])
        self.assertEqual(report["source_revisions"], [1, 2, 2, 3])
        self.assertEqual(report["stale_assumptions_caught"], 2)
        self.assertIn("written=5", report["failure_trace"])
        self.assertIn("OSError not raised", report["failure_trace"])
        self.assertEqual(report["stale_before_retest"], ["detect-short", "safe-output"])
        self.assertEqual(report["still_valid"], ["coverage"])
        self.assertEqual(report["valid_after_repair"], ["coverage", "detect-short", "safe-output"])
        self.assertEqual(report["skipped"], ["truthy-write"])
        self.assertEqual(report["tried"], ["exact-count"])
        self.assertEqual(report["retries_prevented"], 1)

        counts = report["adapter_lines"]
        for adapter in (demo.manual, demo.bridge):
            source = inspect.getsource(adapter).splitlines()
            self.assertEqual(counts[adapter.__name__], len([s for s in source if s.strip().split("#")[0]]))
        self.assertEqual(counts["eliminated"], counts["manual"] - counts["bridge"])
        self.assertGreater(counts["eliminated"], 0)
        kv = report["bridge_kv_plan"]
        proof = kv["verifier_input"]
        self.assertEqual(proof["valid_claims"], ["coverage"])
        self.assertEqual(proof["stale_invalidated_ids"], report["stale_before_retest"])
        self.assertEqual(proof["ruled_out"][0]["id"], report["skipped"][0])
        self.assertEqual(proof["ruled_out"][0]["evidence_refs"], [["test:" + demo.CHECK, 2]])
        self.assertEqual(proof["ruled_out"][0]["falsifying_trace"], report["failure_trace"])
        planner = KVBlockTablePlanner(block_size=kv["block_size"])
        for i, column in enumerate(["before_edit", "after_edit"]):
            turn = kv[column]
            hashes, tail = planner.hash_blocks(CodeTokenizer().encode(turn["prompt"]))
            self.assertEqual(turn["full_blocks"], list(hashes))
            self.assertEqual(tail, kv["calls"][i]["tail_tokens"])
        self.assertIn("CLAIM detect-short@r1", kv["before_edit"]["prompt"])
        self.assertNotIn("CLAIM detect-short@r1", kv["after_edit"]["prompt"])
        self.assertIn("SUPERSEDES repo:file:" + demo.CLI + "@r1 -> r2", kv["after_edit"]["prompt"])
        rows = kv["calls"]
        self.assertEqual([r["role"] for r in rows], ["Lead Architect", "Builder", "Builder", "Verifier"])
        self.assertEqual(rows[0]["reusable"], 0)
        self.assertGreater(rows[-1]["reusable"], 0)
        for key in ("reusable", "complete", "total_blocks", "tail_tokens"):
            self.assertEqual(kv[key], sum(row[key] for row in rows))
        for row in rows:
            self.assertLessEqual(row["reusable"], row["complete"])
            self.assertLess(row["tail_tokens"], kv["block_size"])
            self.assertEqual(row["total_blocks"], row["complete"] + bool(row["tail_tokens"]))

    def test_only_a_contiguous_complete_prefix_can_be_reused(self):
        def turn(hashes, hits):
            return "worker", {"kv": dict(block_hashes=hashes, reused_vram_blocks=hits, block_size=64,
                                       total_tokens=195, partial_tail_tokens=3, total_blocks=4)}

        first = turn(["a", "b", "c"], 0)
        second = turn(["a", "x", "c"], 1)
        self.assertEqual(demo.kv_report([first, second])["reusable"], 1)
        with self.assertRaisesRegex(RuntimeError, "Inconsistent KV"):
            demo.kv_report([first, turn(["a", "x", "c"], 2)])
        with self.assertRaisesRegex(RuntimeError, "Inconsistent KV"):
            demo.kv_report([first, turn(["a", "b", "c"], 4)])

    def test_skips_and_broken_runs_cannot_certify_or_rule_out_a_patch(self):
        for status, stderr in [(0, "Ran 1 test in 0s\nOK (skipped=1)"), (1, "ImportError: missing command")]:
            run = subprocess.CompletedProcess([], status, stderr=stderr)
            with patch.object(subprocess, "run", return_value=run):
                with self.assertRaises(RuntimeError):
                    demo.check(Path.cwd())


if __name__ == "__main__":
    unittest.main()
