"""Exercise the public selector through the same command used by readers."""
import json
import subprocess
import sys
import unittest

from causal_slab import CodeTokenizer


class SlabSelect(unittest.TestCase):
    def select(self, *args, exit_code=0):
        run = subprocess.run([sys.executable, "-B", "-m", "causal_slab", "select",
                              "examples/dispatch/pkg", "ERR_EMPTY_BATCH", *args],
                             capture_output=True, timeout=20)
        self.assertEqual(run.returncode, exit_code, run.stderr)
        self.assertNotIn(b"Traceback", run.stderr)
        return run.stdout.decode()

    def test_prompt_matches_receipt_at_two_budgets(self):
        for budget, level in [(512, 2), (140, 0)]:
            args = ("--budget", str(budget))
            receipt = json.loads(self.select(*args, "--json"))
            prompt = self.select(*args, "--prompt")
            self.assertIn(receipt["backend"], ("rust", "python"))
            self.assertEqual(receipt["encoding"], "code-v1")
            self.assertEqual(receipt["total_tokens"], len(CodeTokenizer().encode(prompt)))
            self.assertLessEqual(receipt["total_tokens"], budget)
            self.assertEqual(receipt["slices"][-1]["level"], level)
            self.assertEqual("ERR_EMPTY_BATCH" in prompt, level == 2)
            seen = set()
            for part in receipt["slices"]:
                self.assertLessEqual(set(part["requires"]), seen)
                seen.add(part["atom_id"])

    def test_byte_count_and_failure_modes(self):
        receipt = json.loads(self.select("--encoding", "byte", "--json"))
        self.assertEqual(receipt["total_tokens"], len(self.select("--encoding", "byte", "--prompt").encode()))
        self.assertIn("code-v1 tokens", self.select())
        tiny = json.loads(self.select("--budget", "1", "--json", exit_code=2))
        self.assertEqual(tiny["status"], "over_budget")
        self.assertEqual(tiny["slices"], [])
        self.select("--path", "../", exit_code=2)
        self.select("--encoding", "cl100k_base", exit_code=2)
        self.select("--ranks-path", "dummy", exit_code=2)
