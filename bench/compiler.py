#!/usr/bin/env python3
"""Audit every resolved prerequisite and measure live Rust retrieval against full bodies."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from context_mmu import build_tokenizer, fenced
from context_mmu.auto_mipmap import compile_repository


def replay(index, queries, budget, binary):
    config = {"arena": {"boot_blocks":[["system",1,"B"]]}, "l3_budget_tokens":budget,
              **index.engine_fields()}
    turns = [{"event_text":q, "turn_tokens":0} for q in queries]
    request = dict(jsonrpc="2.0", id=1, method="replay", params=dict(config=config, turns=turns))
    output = subprocess.run([binary], input=json.dumps(request, allow_nan=False)+"\n", text=True,
                            capture_output=True, check=True)
    response = json.loads(output.stdout)
    if response.get("error"):
        raise RuntimeError(response["error"])
    return response["result"]


def measure(root, paths, queries, budget, binary, tokenizer):
    idx = compile_repository(root, paths=paths, tokenizer=tokenizer)
    dag = idx.dag()
    checked = idx.check_all()
    if checked == 0 or not any(idx.references.values()):
        raise ValueError("empty closure audit")
    fingerprint = sha256(json.dumps(idx.manifest(), sort_keys=True).encode()).hexdigest()
    rows = []
    for query, result in zip(queries, replay(idx, queries, budget, binary), strict=True):
        packing = result["packing"]
        chosen = {s["atom_id"]:s["level"] for s in packing["slices"]}
        matched = set(result["reflex_scores"])
        if not chosen or not matched.intersection(chosen):
            raise ValueError(f"{query}: no triggered atom selected")
        idx.require_closed(chosen)
        rendered = "".join(fenced(s["content"]) for s in packing["slices"])
        tokens = len(tokenizer.encode(rendered))
        if tokens != packing["total_tokens"] or tokens > budget:
            raise ValueError(f"{query}: physical cost mismatch")
        full = "".join(fenced(dag.atoms[k].lods[-1].content) for k in chosen)
        rows.append(dict(query=query, matched=len(matched), selected=len(chosen),
                         triggered_selected=len(matched.intersection(chosen)),
                         tokens=tokens, same_atoms_full=len(tokenizer.encode(full)),
                         solver=packing["diagnostics"]["solver"]))
    tokens = sum(r["tokens"] for r in rows)
    full = sum(r["same_atoms_full"] for r in rows)
    return dict(manifest_sha256=fingerprint, files=len(idx.files), symbols=len(idx.references),
                atoms=len(idx.atoms), references=sum(map(len, idx.references.values())),
                cycles_grouped=sum(len(v)>1 for v in idx.members.values()), budget=budget,
                closures_checked=checked, closed=checked, live_queries=rows,
                selected_tokens=tokens, same_atoms_full_tokens=full,
                savings_pct=round(100*(1-tokens/full), 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT/"target/debug/context-mmu")
    parser.add_argument("--ranks", type=Path, default=ROOT/"target/ranks/cl100k_base.tiktoken")
    args = parser.parse_args()
    tokenizer = build_tokenizer(dict(kind="cl100k_base", ranks_path=args.ranks))
    sample = measure(ROOT/"examples/dispatch", [],
                     ["ERR_EMPTY_BATCH","ERR_QUOTA","ERR_DEBIT","ERR_PREVIEW_QUOTA","ERR_RESERVE"],
                     112, args.binary, tokenizer)
    engine = measure(ROOT, ["context_mmu", "crates", "docs", "README.md"],
                     ["ContextMMU.step","PromptArena.commit_turn","MipmapDAG.pack",
                      "optimal_breakpoints","turn_timestamp moved backwards"],
                     2048,args.binary, tokenizer)
    print(json.dumps(dict(encoding="cl100k_base", sample=sample, engine=engine), indent=2))
