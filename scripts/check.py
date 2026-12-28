#!/usr/bin/env python3
"""Reproduce the local release checks from the repository root."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PIN = "01ce0631e2408205935fcec9d37256d45dadcdf107292c93b7cb5056858ec4be"


def run(*args, source=None):
    print("+", *args, flush=True)
    subprocess.run(args, cwd=ROOT, check=True, text=True, input=source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--breaker", type=Path, help="location of an optional diff escape-hatch scanner script")
    parser.add_argument("--base", default="HEAD")
    parser.add_argument("--differential", action="store_true")
    parser.add_argument("--compiler", action="store_true", help="requires requirements-compiler.txt")
    parser.add_argument("--mcp", action="store_true", help="requires the MCP SDK and compiler extras")
    parser.add_argument("--native", action="store_true", help="requires maturin develop")
    parser.add_argument("--ranks-dir", type=Path, help="also verify both local tiktoken rank files")
    parser.add_argument("--granite-tokenizer", type=Path, help="run the notebook CPU cells with a pinned IBM Granite tokenizer")
    args = parser.parse_args()
    py = sys.executable
    files = [p.relative_to(ROOT) for p in sorted((ROOT / "context_mmu").glob("*.py"))
             if not p.name.startswith("._") and p.name not in {"__init__.py", "arena.py"}]
    run(py, "contracts/lock.py", "verify", "contracts/contract.py", "context_mmu/arena.py",
        *files, "--pin", PIN)
    run("cargo", "fmt", "--all", "--check")
    run("cargo", "test", "--workspace", "--locked", "-j", "1")
    run("cargo", "clippy", "--workspace", "--all-targets", "--locked", "-j", "1", "--", "-D", "warnings")
    run("cargo", "build", "--locked", "-j", "1", "-p", "context-mmu-cli")
    run(py, "-B", "-m", "unittest", "discover", "-s", "tests", "-v")
    if args.compiler:
        run(py, "-B", "-m", "unittest", "discover", "-s", "integration", "-v")
    if args.mcp:
        run(py, "-B", "-m", "unittest", "discover", "-s", "bindings/mcp", "-v")
    if args.native:
        run(py, "-B", "-m", "unittest", "discover", "-s", "bindings/python", "-v")
    run("node", "--check", "sdk/go/studio/recorder.js")
    for folder in ("bench", "lab", "bindings"):
        for path in sorted((ROOT / folder).rglob("*")):
            if not path.name.startswith("._") and path.suffix in {".js", ".mjs", ".cjs"}:
                run("node", "--check", path.relative_to(ROOT))
    for code in re.findall(r"<script(?:\s[^>]*)?>(.*?)</script>", (ROOT / "lab/index.html").read_text(), re.S):
        if code.strip():
            run("node", "--check", "--input-type=module", source=code)
    target = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target")).resolve()
    binary = target / "debug" / ("context-mmu.exe" if os.name == "nt" else "context-mmu")
    os.environ["CONTEXT_MMU_BIN"] = str(binary)
    run("node", "--test", "bindings/node/test_ecs.mjs", "bindings/node/session.test.mjs", "lab/lab.test.mjs", "lab/recorder.test.mjs")
    run("node", "lab/generate.mjs", "--check")
    run(py, "scripts/build_notebook.py", "--check")
    if args.granite_tokenizer:
        run(py, "scripts/check_notebook.py", "--tokenizer", args.granite_tokenizer.resolve())
    ranks = ["--ranks-dir", args.ranks_dir.resolve()] if args.ranks_dir else []
    if ranks:
        run(py, "scripts/verify_bpe.py", *ranks)
    run(py, "scripts/physics_parity.py", "--binary", binary, *ranks)
    if args.differential:
        run(py, "scripts/differential.py", "--binary", binary)
        run(py, "scripts/differential.py", "--binary", binary, "--solver", "auto")
    if args.breaker:
        run(py, args.breaker, "scan", "--base", args.base, "--include-untracked")


if __name__ == "__main__":
    main()
