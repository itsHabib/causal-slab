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


def check_epochs(root, blocks, env):
    for (_, body), filename in zip(blocks, ("guard.py", "guard.go")):
        (root / filename).write_text(html.unescape(body) + "\n", encoding="utf-8")
    go = root / "sdk/go"
    env = dict(env, CGO_ENABLED="0")
    subprocess.run(["go", "build", "-o", "../../slabd", "./cmd/slabd"], cwd=go,
                   env=env, check=True, timeout=120)
    for cwd, cmd in [(root, [sys.executable, "-B", "guard.py"]), (go, ["go", "run", "../../guard.go"])]:
        output = subprocess.check_output(cmd, cwd=cwd, env=env, text=True, timeout=120)
        if output.splitlines() != ["Blocked stale PASS", "FAIL"]:
            raise ValueError(f"Unexpected result from {cmd}: {output}")
    print("Python and Go both preserved the failure when the stale pass arrived")
    guide = (ROOT / "docs/epoch-wal.md").read_text(encoding="utf-8")
    restart, = re.findall(r"```python\n(.*?)```", guide, re.S)
    output = subprocess.check_output([sys.executable, "-B", "-c", restart], cwd=root, env=env,
                                     text=True, timeout=30)
    if output.splitlines() != ["Blocked a write from the previous process",
                               "The restored edges still invalidate the test"]:
        raise ValueError(f"Unexpected recovery result: {output}")
    print("The saved verdict and edges survived a restart and the old observation expired")
    guide = (ROOT / "docs/replication-failover.md").read_text(encoding="utf-8")
    promotion, = re.findall(r"```python\n(.*?)```", guide, re.S)
    output = subprocess.check_output([sys.executable, "-B", "-c", promotion], cwd=root, env=env,
                                     text=True, timeout=60)
    if output.splitlines() != ["Old observation rejected", "1 2 FAIL"]:
        raise ValueError(f"Unexpected promotion result: {output}")
    print("The standby preserved FAIL and fenced the old worker after promotion")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tsc", help="Optional path to a local TypeScript compiler")
    parser.add_argument("--epochs-only", action="store_true", help="Run the slabd guard, restart and failover examples")
    args = parser.parse_args()
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    blocks = re.findall(r'<pre lang="(\w+)">(.*?)</pre>', readme, re.S)
    if [name for name, _ in blocks] != ["python", "go", "go", "python", "typescript"]:
        raise ValueError("Missing SDK column")
    with TemporaryDirectory(prefix="slab-quickstarts-") as tmp:
        root = Path(tmp)
        for package in ("sdk/go", "bindings/node"):
            shutil.copytree(ROOT / package, root / package,
                            ignore=shutil.ignore_patterns("._*", "*.db*", "node_modules"))
        env = dict(os.environ, GOPROXY="off", GOTOOLCHAIN="local", PYTHONPATH=str(ROOT))
        check_epochs(root, blocks[:2], env)
        if args.epochs_only:
            return
        for (name, body), filename in zip(blocks[2:], ("observe.go", "derive.py", "edit.mts")):
            if len(body.splitlines()) != 12:
                raise ValueError(f"Expected 12 lines of {name}")
            (root / filename).write_text(html.unescape(body) + "\n", encoding="utf-8")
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
