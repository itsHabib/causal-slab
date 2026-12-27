"""Write T4 benchmark results into README.md and the lab's data_t4.js.

    python3 scripts/hydrate_ecs_t4.py --json ecs_t4_gpu_benchmarks.json
    python3 scripts/hydrate_ecs_t4.py --rehearse          # local CPU counts, labelled as such

Numbers are copied from the JSON as given; nothing is invented. Rehearsal mode runs the
SDK on this machine and reports block/call counts plus SDK overhead, never GPU latency.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
START, END = "<!-- ECS_T4_BENCH_START -->", "<!-- ECS_T4_BENCH_END -->"
BENCHES = ("bench1_kv_prefix_slab", "bench2_speculative_stale_subgraph_gpu", "bench3_handover_negative_memory")


def rehearse() -> dict[str, object]:
    import ecs
    from ecs.__main__ import _build

    mem = _build(28)
    first = mem.step_prompt()
    mem.observe_fact("fact:0", "def handler_0(req):\n    return route(req, version=2)\n" * 3)
    second = mem.step_prompt()
    v = mem.reverify_stale(verifier_fn=lambda p, s: [True] * len(s))
    return {
        "status": "rehearsal",
        "source": "local CPU rehearsal via scripts/hydrate_ecs_t4.py --rehearse (no GPU, no model)",
        "bench1_kv_prefix_slab": {
            "turn0_blocks": first.kv.total_blocks,
            "turn1_blocks": second.kv.total_blocks,
            "turn1_reused_blocks": second.kv.reused_vram_blocks,
            "turn1_reuse_pct": second.kv.reuse_pct,
        },
        "bench2_speculative_stale_subgraph_gpu": {
            "total_claims": v.total_claims,
            "stale_cone": len(v.stale_cone),
            "pruned_valid_claims": v.pruned_valid_claims,
            "batched_calls": v.batch_calls,
            "naive_calls": v.total_claims,
        },
        "bench3_handover_negative_memory": None,
        "model": ecs.DEFAULT_MODEL,
    }


def render_markdown(data: dict[str, object]) -> str:
    status = data.get("status", "measured")
    lines = [START]
    if status == "rehearsal":
        lines.append("> **Local rehearsal, not GPU measurements.** Exact block and call counts from the SDK on CPU.")
    else:
        model_id = (data.get("model_meta") or {}).get("model") if isinstance(data.get("model_meta"), dict) else None
        model_id = model_id or data.get("model", "ibm-granite/granite-4.2-3b")
        gpu_id = data.get("gpu") or data.get("device") or "NVIDIA Tesla T4"
        lines.append(f"> Measured on `{gpu_id}` with `{model_id}`. Source: `{data.get('source')}`.")
    for name in BENCHES:
        bench = data.get(name)
        lines += ["", f"**{name}**", ""]
        if not isinstance(bench, dict):
            lines.append("_not available_")
            continue
        lines += ["| metric | value |", "|---|---|"]
        lines += [f"| `{k}` | {json.dumps(v) if isinstance(v, (dict, list)) else v} |" for k, v in bench.items()]
    lines.append(END)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--json", type=Path)
    group.add_argument("--rehearse", action="store_true")
    ap.add_argument("--readme", type=Path, action="append", default=None)
    ap.add_argument("--data-js", type=Path, action="append", default=None,
                    help="data_t4.js to write (repeatable); default lab/ecs/data_t4.js")
    args = ap.parse_args(argv)
    if args.json:
        data = json.loads(args.json.read_text(encoding="utf-8"))
        data.setdefault("status", "measured")
        data.setdefault("source", str(args.json))
    else:
        data = rehearse()
    readmes = args.readme or [p for p in (ROOT / "README.md", ROOT / "docs" / "ecs.md") if p.exists()]
    for rpath in readmes:
        readme = rpath.read_text(encoding="utf-8")
        if START not in readme or END not in readme:
            if args.readme:
                raise SystemExit(f"{rpath} lacks {START} / {END} markers")
            continue
        head, rest = readme.split(START, 1)
        _, tail = rest.split(END, 1)
        rpath.write_text(head + render_markdown(data) + tail, encoding="utf-8")
        print(f"updated {rpath} ({data['status']})")
    for target in args.data_js or [ROOT / "lab" / "ecs" / "data_t4.js"]:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("window.ECS_T4 = " + json.dumps(data, indent=2) + ";\n", encoding="utf-8")
        print(f"wrote {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
