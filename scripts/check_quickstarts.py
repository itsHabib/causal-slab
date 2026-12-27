#!/usr/bin/env python3
"""Run the README columns in order in an empty, disposable checkout."""
import argparse
from contextlib import closing
import html
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tsc", help="Optional path to a local TypeScript compiler")
    args = parser.parse_args()
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    blocks = re.findall(r'<pre lang="(\w+)">(.*?)</pre>', readme, re.S)
    if [name for name, _ in blocks] != ["go", "python", "typescript"]:
        raise ValueError("Missing SDK column")
    with TemporaryDirectory(prefix="slab-quickstarts-") as tmp:
        root = Path(tmp)
        for package in ("sdk/go", "bindings/node"):
            shutil.copytree(ROOT / package, root / package,
                            ignore=shutil.ignore_patterns("._*", "*.db*", "node_modules"))
        for (name, body), filename in zip(blocks, ("observe.go", "derive.py", "edit.mts")):
            if len(body.splitlines()) != 12:
                raise ValueError(f"Expected 12 lines of {name}")
            (root / filename).write_text(html.unescape(body) + "\n", encoding="utf-8")
        env = dict(os.environ, GOPROXY="off", GOTOOLCHAIN="local", PYTHONPATH=str(ROOT))
        if args.tsc:
            subprocess.run([args.tsc, "--noEmit", "--strict", "--target", "ES2022", "--module", "nodenext",
                            "edit.mts"], cwd=root, check=True)
        commands = [("go", "run", "../../observe.go"), (sys.executable, "-B", "derive.py"), ("node", "edit.mts")]
        for i, cmd in enumerate(commands):
            subprocess.run(cmd, cwd=root / "sdk/go" if i == 0 else root, env=env, check=True, timeout=120)
        with closing(sqlite3.connect(root / "writer.db")) as db:
            docs = [json.loads(raw) for raw, in db.execute("SELECT snapshot FROM slab_journal ORDER BY revision")]
        if [d["runtime"]["sdk"] for d in docs] != ["go", "python", "node", "node"]:
            raise ValueError("Unexpected write count or SDK order")
        if {f["id"]: f["rev"] for f in docs[-1]["facts"]} != {"repo:file:rule": 2, "test:short-write": 1}:
            raise ValueError("Unexpected revisions")
        if {c["id"]: c["status"] for c in docs[-1]["claims"]} != {"detect": "STALE", "safe": "STALE"}:
            raise ValueError("Missing stale claims")
        if docs[-1]["hypotheses"][0]["status"] != "FALSIFIED":
            raise ValueError("Counterexample was not recorded")
        print("Go → Python → TypeScript · 4 commits · 2 stale claims · 1 failed hypothesis")


if __name__ == "__main__":
    main()
