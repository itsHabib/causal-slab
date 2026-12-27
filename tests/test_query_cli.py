"""Run the first-visit commands in separate, standard-library-only interpreters."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from context_mmu import __main__ as query_cli


ROOT = Path(__file__).resolve().parents[1]
SAMPLE = "examples/dispatch/pkg"
EVENT = "ERR_EMPTY_BATCH"


def run_cli(*args, expected=0, env=None):
    result = subprocess.run(
        [sys.executable, "-B", "-S", "-m", "context_mmu", *args],
        cwd=ROOT, capture_output=True, env=env,
    )
    if result.returncode != expected:
        raise AssertionError((result.returncode, result.stdout, result.stderr))
    return result


class AgentTrial(unittest.TestCase):
    def test_sample_has_the_right_cause_and_sized_evidence(self):
        baseline = run_cli(SAMPLE, EVENT).stdout.decode()
        self.assertIn("491 / 512", baseline)
        self.assertIn("dispatch.py::send_batch", baseline)
        self.assertNotIn("raise ValueError", baseline)
        for budget, used, level in [(512, 491, 2), (384, 378, 1), (300, 269, 0)]:
            with self.subTest(budget=budget):
                args = (SAMPLE, EVENT, "--budget", str(budget))
                summary = json.loads(run_cli(*args, "--json").stdout)
                self.assertEqual(summary["status"], "ok")
                self.assertEqual(summary["total_tokens"], used)
                self.assertEqual(summary["matches"], ["dispatch.py::send_batch"])
                parts = summary["slices"]
                self.assertEqual([s["level"] for s in parts], [0, 0, level])
                self.assertEqual([s["atom_id"] for s in parts],
                                 ["types.py::Quota", "policy.py::check_quota", "dispatch.py::send_batch"])
                self.assertEqual(set(parts[2]["requires"]), {s["atom_id"] for s in parts[:2]})
                self.assertNotIn("content", parts[0])
                prompt = run_cli(*args, "--prompt").stdout
                self.assertEqual(len(prompt), used)
                self.assertEqual(prompt.count(b"[context]\n"), 3)
                self.assertEqual(b"left = authorize" in prompt, level == 2)

    def test_empty_selection_is_not_a_success(self):
        for event, status in [(EVENT, "over_budget"), ("ERR_NONEXISTENT", "no_match")]:
            args = (SAMPLE, event, "--budget", "268")
            result = run_cli(*args, "--json", expected=2)
            summary = json.loads(result.stdout)
            self.assertEqual(summary["status"], status)
            self.assertEqual(summary["slices"], [])
            self.assertEqual(summary["total_tokens"], 0)
            failed = run_cli(*args, "--prompt", expected=2)
            self.assertFalse(failed.stdout)
            self.assertTrue(failed.stderr)

    def test_scoped_external_tree_is_never_imported(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp, "handlers.py")
            source.write_text('raise RuntimeError("must not execute")\n\ndef café():\n    """Local only."""\n    raise ValueError("ERR_TEST")\n', encoding="utf-8")
            Path(tmp, "ignored.py").write_text("bad syntax(", encoding="utf-8")
            before = set(Path(tmp).iterdir())  # Include filesystem metadata, if any.
            args = (tmp, "ERR_TEST", "--path", source.name)
            result = json.loads(run_cli(*args, "--json").stdout)
            self.assertEqual(result["matches"], ["handlers.py::café"])
            self.assertEqual(result["total_tokens"], len(run_cli(*args, "--prompt").stdout))
            self.assertEqual(set(Path(tmp).iterdir()), before)
            ascii_env = {**os.environ, "PYTHONIOENCODING": "ascii:strict"}
            table = run_cli(*args, env=ascii_env).stdout.decode("utf-8")
            self.assertIn("handlers.py::café", table)

    def test_incomplete_output_is_a_failure(self):
        for flag, written in [("--prompt", None), ("--json", 5), ("--prompt", 0)]:
            with self.subTest(flag=flag, written=written), patch("sys.stdout") as out:
                out.buffer.write.return_value = written
                with patch.object(sys, "argv", ["context_mmu", SAMPLE, EVENT, flag]):
                    with self.assertRaisesRegex(OSError, "incomplete"):
                        query_cli.main()

    def test_invalid_inputs_show_usage_without_a_traceback(self):
        for args in [("--promp",), ("--budget", "0"), ("--budget", "-1"), ("--budget", str(2**64)), ("--prompt", "--json"),
                     ("--encoding", "cl100k_base"), ("--path", "../")]:
            result = run_cli(SAMPLE, EVENT, *args, expected=2)
            self.assertFalse(result.stdout)
            self.assertIn(b"error:", result.stderr)
            self.assertNotIn(b"Traceback", result.stderr)
