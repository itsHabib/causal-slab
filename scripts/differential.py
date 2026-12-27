#!/usr/bin/env python3
"""Compare independent Python and Rust executions of seeded, stateful traces."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from context_mmu.reference import ReferenceEngine
from contracts.lock import Rng


def trace(seed, index):
    r = Rng(seed, index)
    n = 3 + r.below(6)
    atoms = []
    for i in range(n):
        width = 1 + r.below(3)
        tokens = 0
        lods = []
        for level in range(width):
            tokens += 1 + r.below(8)
            lods.append(dict(level=level, tokens=tokens, scale=(0.25, 0.75, 1.0)[3-width+level],
                             content=f"snippet {i}/{level}"))
        requires = []
        for dep in sorted({r.below(i) for _ in range(r.below(3))} if i else set()):
            requires.append([str(dep), r.below(len(atoms[dep]["lods"]))])
        atoms.append(dict(atom_id=str(i), lods=lods, base_prior=r.below(8)*0.25,
                          tags=[f"g{i%3}"] if r.below(3) else [], requires=requires))
    boot = 1 + r.below(64)
    config = dict(
        arena=dict(boot_blocks=[["boot", boot, "B"]], cached_ratio_pct=1+r.below(100),
                   coalesce_turn_upserts=bool(r.below(2)),
                   hard_token_cap=boot+100+r.below(50) if r.below(2) else None),
        atoms=atoms,
        patterns=[dict(pattern=f"E{i}", atom_id=str(i), weight=0.5+i) for i in range(n)] + [
            dict(pattern="e0", atom_id="0", weight=3.5),
            dict(pattern="é", atom_id="1", whole_token=False),
            dict(pattern="x", atom_id="2"),
        ],
        intervals=[dict(metric="lat", lo=-1, hi=4, atom_id="2"),
                   dict(metric="seq", lo=2**53+1, hi=2**53+1, atom_id="1"),
                   dict(metric="r", lo="1/10", hi="1/3", atom_id="2")],
        l3_budget_tokens=1+r.below(60), tag_weights={"g0": 3.5}, solver="celf",
        stream=dict(window_ticks=3+r.below(18)), case_sensitive=bool(r.below(2)),
    )
    turns = []
    for t in range(2+r.below(10)):
        upserts = []
        for j in range(r.below(5)):
            i = r.below(n)
            lod = r.below(len(atoms[i]["lods"])) if r.below(2) else None
            upserts.append(dict(key=str(i), tokens=1+r.below(10), content=f"v{t}.{j}", lod=lod))
        text = f"İx x café E{r.below(n)} e0 E0_ E{r.below(n)}"
        turns.append(dict(upserts=upserts, event_text=text, turn_tokens=r.below(20),
                          metrics=dict(lat=r.below(12)-3, seq=2**53+r.below(3),
                                       r=["0.1", "1/3", 0.5][r.below(3)]),
                          observations=[[0, 0.001, -2, 0.25, 100][r.below(5)] for _ in range(1+r.below(5))],
                          extra_ephemeral=[["tmp", r.below(20), "tail"]],
                          l3_budget_override=r.below(50) if r.below(2) else None))
    return config, turns


def compare(config, turns, actual, label):
    if len(actual) != len(turns):
        raise AssertionError(f"{label}: expected {len(turns)} turns, got {len(actual)}")
    oracle = ReferenceEngine(config)
    for i, (turn, got) in enumerate(zip(turns, actual, strict=True)):
        want = json.loads(json.dumps(oracle.step(turn), allow_nan=False))
        diagnostics = got["packing"]["diagnostics"]
        if config["solver"] == "celf" and diagnostics["solver"] != "celf":
            raise AssertionError(f"{label} turn {i}: unexpected solver {diagnostics}")
        if got != want:
            for field in want:
                if got.get(field) != want[field]:
                    raise AssertionError(f"{label} turn {i} {field}\nRust {got.get(field)}\nPython {want[field]}")
            raise AssertionError(f"{label} turn {i}: extra fields {got.keys() - want.keys()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261221)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--cases", type=int, default=5000)
    parser.add_argument("--solver", choices=("celf", "auto", "exact"), default="celf")
    parser.add_argument("--binary", default=ROOT / "target/debug/context-mmu")
    args = parser.parse_args()
    if args.cases < 1:
        parser.error("cases must be positive")
    total = 0
    with subprocess.Popen([args.binary], text=True, encoding="utf-8", stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as proc:
        for index in range(args.start, args.start + args.cases):
            config, turns = trace(args.seed, index)
            config["solver"] = args.solver
            request = dict(jsonrpc="2.0", id=index, method="replay", params=dict(config=config, turns=turns))
            print(json.dumps(request, allow_nan=False), file=proc.stdin, flush=True)
            answer = json.loads(proc.stdout.readline())
            if answer.get("id") != index or "error" in answer:
                raise RuntimeError(f"trace {index} RPC failure: {answer}")
            compare(config, turns, answer["result"], f"seed {args.seed} trace {index}")
            total += len(turns)
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError(f"Rust CLI exited with {proc.returncode}")
    print(json.dumps(dict(generator="mulberry32", seed=args.seed, start=args.start,
                          traces=args.cases, turns=total, solver=args.solver, mismatches=0)))


if __name__ == "__main__":
    main()
