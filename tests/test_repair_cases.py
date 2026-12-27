"""Only the fixed, repository-authored regressions run in subprocesses."""

from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from bench.repair_cases import CASES

ROOT = Path(__file__).resolve().parents[1]


def python_module(cwd, *args):
    return subprocess.run(
        [sys.executable, "-BES", "-m", *args], cwd=cwd,
        capture_output=True, text=True, encoding="utf-8", timeout=15,
    )


class RepairTests(unittest.TestCase):
    def test_exactly_one_marked_statement_and_restoration(self):
        self.assertEqual(len(CASES), 12)
        for attr in ("name", "query", "test"):
            self.assertEqual(len({getattr(case, attr) for case in CASES}), len(CASES))
        for case in CASES:
            with self.subTest(case=case.name):
                source = (ROOT / case.path).read_text(encoding="utf-8")
                mutated = case.mutate(source)
                rows = zip(source.splitlines(True), mutated.splitlines(True), strict=True)
                changes = [(x, y) for x, y in rows if x != y]
                self.assertEqual(len(changes), 1)
                before, after = changes[0]
                self.assertTrue(after.endswith("  # BUG\n"))
                self.assertEqual(mutated.count("# BUG"), 1)
                self.assertTrue(case.grade(source, before.strip()))
                self.assertTrue(case.grade(source, before.strip().replace(" ", "  ")))
                self.assertFalse(case.grade(source, after.split("#")[0].strip()))
                with self.assertRaises(ValueError):
                    case.mutate(mutated)
                with self.assertRaises(ValueError):
                    case.mutate(source + before)

    def test_answers_are_only_one_unindented_statement(self):
        case = CASES[0]
        source = (ROOT / case.path).read_text(encoding="utf-8")
        line = case._statement
        for answer in (
            "", None, 1, b"", "pass", "if", "x = (", "+" * 511 + "x", "x" * 513,
            " " + line, "\t" + line, line + " ", line + "\n", line + "\r",
            line + "\npass", line + "\n# comment", line + " # BUG", line + ";",
            line + "; pass", line + "\\", line + "\0", "Here is the fix: " + line,
            "```python\n" + line + "\n```", line.replace("upper", "ｕｐｐｅｒ"),
        ):
            with self.subTest(answer=answer):
                self.assertFalse(case.grade(source, answer))
        self.assertTrue(case.grade(source, line.replace('"', "'")))
        self.assertFalse(case.grade(source, line.replace("prompt - 1", "prompt - 2")))

    def test_cli_retrieves_each_marked_line(self):
        for case in CASES:
            with self.subTest(case=case.name), TemporaryDirectory() as directory:
                path = Path(directory) / case.path
                path.parent.mkdir()
                original = (ROOT / case.path).read_text(encoding="utf-8")
                path.write_text(case.mutate(original), encoding="utf-8")
                result = python_module(ROOT, "context_mmu", directory, case.query,
                                       "--budget", "4096", "--prompt")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertLessEqual(len(result.stdout.encode("utf-8")), 4096)
                self.assertEqual(result.stdout.count("# BUG"), 1)
                self.assertIn(case._regression + "  # BUG", result.stdout)

    def test_existing_regressions_detect_each_trusted_mutant(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for package in ("context_mmu", "tests"):
                (root / package).mkdir()
                for source in (ROOT / package).glob("*.py"):
                    shutil.copyfile(source, root / package / source.name)

            clean = python_module(root, "unittest", *(case.test for case in CASES))
            self.assertEqual(clean.returncode, 0, clean.stderr)
            for case in CASES:
                with self.subTest(case=case.name):
                    path = root / case.path
                    original = (ROOT / case.path).read_text(encoding="utf-8")
                    path.write_text(case.mutate(original), encoding="utf-8")
                    try:
                        result = python_module(root, "unittest", case.test)
                    finally:
                        shutil.copyfile(ROOT / case.path, path)
                    self.assertEqual(result.returncode, 1, result.stderr)
                    self.assertIn("FAIL: " + case.test.split(".")[-1], result.stderr)
                    self.assertIn("AssertionError:", result.stderr)
                    self.assertIn("FAILED (failures=1)", result.stderr)
