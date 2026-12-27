#!/usr/bin/env python3
"""Exercise cross-language token layouts, L3 pricing and cache state transitions."""
import argparse
import json
from pathlib import Path
import subprocess
from differential import ROOT, compare


def workloads(tokenizer):
    for provider, page in [("vllm_paged", 16), ("vllm_paged", 64), ("vllm_paged", 128),
                           ("openai", 128), ("gemini", 64), ("anthropic", 1)]:
        config = dict(arena=dict(boot_blocks=[["policy", 1, "x y " * 560 + "work"]],
                                 tokenizer=tokenizer, profile=dict(provider=provider, page_size=page),
                                 hard_token_cap=3400, coalesce_turn_upserts=True),
                      patterns=[dict(pattern="incident", atom_id="diagnose")],
                      atoms=[dict(atom_id="guard", lods=[dict(level=0,tokens=1,scale=1.0,content="fn guard()")]),
                             dict(atom_id="diagnose", requires=[["guard", 0]], lods=[
                                dict(level=0,tokens=1,scale=0.5,content="fn diagnose()"),
                                dict(level=1,tokens=1,scale=1.0,content="fn diagnose(x) { assert(x); }")])],
                      l3_budget_tokens=100, solver="celf")
        turns = []
        for t in range(15):
            changes = [dict(key="a", tokens=1, content=f"state {t}: {i} λ🌱") for i in range(t%3)]
            turns.append(dict(event_text="bench" if t==0 else f"incident {t} {'🔥'*(3*t)}",
                              turn_timestamp=t+(300 if t>=9 else 0), turn_tokens=1,
                              upserts=changes, extra_ephemeral=[["tmp", 1, f"tail {t}"]]))
        yield config, turns


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT/"target/debug/context-mmu")
    parser.add_argument("--ranks-dir", type=Path)
    args = parser.parse_args()
    encodings = [{"kind": "byte"}, {"kind": "demo"}]
    if args.ranks_dir:
        for kind in ("cl100k_base", "o200k_base"):
            encodings.append(dict(kind=kind, ranks_path=str(args.ranks_dir / (kind+".tiktoken"))))
    count = 0
    for tokenizer in encodings:
        for config, turns in workloads(tokenizer):
            label = f"{tokenizer['kind']} {config['arena']['profile']}"
            request = dict(jsonrpc="2.0", id=count, method="replay", params=dict(config=config, turns=turns))
            proc = subprocess.run([args.binary], input=json.dumps(request) + "\n", text=True,
                                  stdout=subprocess.PIPE, check=True)
            reply = json.loads(proc.stdout)
            if "error" in reply or reply["id"] != count:
                raise RuntimeError(f"{label} failed: {reply}")
            rows = reply["result"]
            if not any(r["receipt"]["cached_tokens"] > 0 for r in rows):
                raise AssertionError(f"{label}: no hit exercised")
            if not rows[9]["receipt"]["cache"]["cold_wake"] or rows[9]["receipt"]["cached_tokens"]:
                raise AssertionError(f"{label}: expiry failed")
            compare(config, turns, rows, label)
            count += len(turns)
    print(json.dumps(dict(tokenizers=[t["kind"] for t in encodings], turns=count, mismatches=0)))


if __name__ == "__main__":
    main()
