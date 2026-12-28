"""Open a replay of the edit that let an incomplete save report success.

Run python3 -B examples/flight_recorder.py from a checkout. Two tests run
against a disposable copy. Only the requested HTML survives by default.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ecs import ECS, export_studio  # noqa: E402


def check(source: Path, *, broken: bool) -> str:
    # Run only this repository's small example, never an arbitrary scan target.
    proc = subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-c",
         "import sys, unittest; sys.path.insert(0, '.'); "
         "suite = unittest.defaultTestLoader.discover('tests'); "
         "result = unittest.TextTestRunner(verbosity=2).run(suite); "
         "sys.exit(int(not result.wasSuccessful()))"],
        cwd=source, capture_output=True, text=True, timeout=20,
    )
    report = proc.stderr
    if (proc.returncode != int(broken) or "Ran 2 tests" not in report or
            broken and ("FAIL: test_short_reply" not in report or "failures=1)" not in report
                        or "AssertionError: True is not false" not in report)):
        raise RuntimeError(f"Unexpected fixture result\n{report}")
    if broken:
        return "TestGate.test_short_reply\naccept(5, 20) returned True\nAssertionError: True is not false"
    return ""


def run(db: Path, source: Path, output: Path) -> None:
    if db.exists():
        raise FileExistsError("Choose a new demo database to keep other sessions intact")
    shutil.copytree(ROOT / "sdk/go/autograph/testdata/python", source,
                    ignore=shutil.ignore_patterns("._*", "__pycache__"))
    rule = source / "limits/rules.py"
    original = rule.read_text(encoding="utf-8")
    check(source, broken=False)
    with ECS.open(db) as mem:
        with mem.transaction():
            mem.autograph_sync(source)
            mem.record_test("TestGate.test_short_reply", passed=True)
            mem.record_test("TestGate.test_retry", passed=True)
            mem.step_prompt(query="Which check protects the save?")
        with mem.transaction():
            mem.derive_claim("save-complete", "The save rejects partial writes in `TestGate.test_short_reply`.")
            mem.derive_claim("retry-bound", "Retries stop after three attempts in `TestGate.test_retry`.")
            mem.step_prompt(query="Review the save and retry checks.")

        rule.write_text(original.replace("== expected", "> 0"), encoding="utf-8")
        trace = check(source, broken=True)
        with mem.transaction():
            changed = mem.autograph_sync(source)
            mem.record_test("TestGate.test_short_reply", passed=False, trace=trace,
                            hypothesis_id="accept-positive-count",
                            description="Accept any positive byte count as a complete write")
            mem.record_test("TestGate.test_retry", passed=True)
            mem.step_prompt(query="Which conclusion needs another check?")
        print("Recheck", ", ".join(changed["stale_cone"]))
        if "save-complete" not in changed["stale_cone"] or "retry-bound" in changed["stale_cone"]:
            raise RuntimeError("Unexpected invalidation")

        rule.write_text(original, encoding="utf-8")
        check(source, broken=False)
        with mem.transaction():
            mem.autograph_sync(source, rebuild=True)
            mem.record_test("TestGate.test_short_reply", passed=True)
            mem.record_test("TestGate.test_retry", passed=True)
            if list(mem.stale_cone()) != ["save-complete"]:
                raise RuntimeError("Rebuilding static links should leave the conclusion stale")
            mem.step_prompt(query="Is the repaired rule ready for review?")
        with mem.transaction():
            mem.derive_claim("save-complete", "The repaired rule passes `TestGate.test_short_reply`.")
            mem.step_prompt(query="Record the verified repair.")
    print(export_studio(db, output))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, help="Keep the demo journal at a new file path")
    parser.add_argument("--out", type=Path, default=Path("flight-recorder.html"))
    args = parser.parse_args()
    with TemporaryDirectory() as directory:
        root = Path(directory)
        run(args.db or root / "example.db", root / "example", args.out)


if __name__ == "__main__":
    main()
