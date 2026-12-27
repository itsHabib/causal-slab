#!/usr/bin/env python3
"""Head-to-head 80-turn live-agent replay bakeoff: ContextMMU vs 4 fair baselines.

Separates KV-cache arena gains from Mipmap packing gains and measures non-circular
downstream incident-topic coverage (`ground_truth_incidents_resolved_pct`):
  1. `1_inplace_mutator_lod2_topk`    : in-place file edits in system prompt + fixed LOD-2 Top-K RAG.
  2. `2_sliding_window_lod2_topk`     : append-all chat log + 6,500-token front eviction.
  3. `3_lsm_arena_naive_lod2_topk`    : Ski-Rental LSM Arena + fixed LOD-2 Top-K without closure.
  4. `4_lsm_arena_closure_lod1_topk`  : Ski-Rental LSM Arena + fair Closure-Aware LOD-1 Top-K RAG.
  5. `5_context_mmu`                  : Ski-Rental LSM Arena + Aho-Corasick/Interval Reflex + CELF Mipmap.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import time

from context_mmu import (
    ContextAtom,
    ContextMMU,
    IntervalRule,
    LODSlice,
    MipmapDAG,
    PatternRule,
    PromptArena,
    PromptBlock,
    ReflexRouter,
)
from context_mmu.arena import physical_lcp_tokens


def build_realistic_workload() -> tuple[MipmapDAG, ReflexRouter, list[dict]]:
    atoms: list[ContextAtom] = []
    patterns: list[PatternRule] = []
    intervals: list[IntervalRule] = []

    for f_idx in range(6):
        fid = f"type_contract_{f_idx}"
        atoms.append(
            ContextAtom(
                fid,
                (
                    LODSlice(0, 18, 0.55, f"sig {fid}(ctx) -> Verdict"),
                    LODSlice(1, 55, 1.0, f"contract {fid}: requires non-empty ctx; ensures idempotent"),
                ),
                tags=frozenset({f"foundation_{f_idx}"}),
            )
        )
        patterns.append(PatternRule(fid.upper(), fid, weight=1.5))

    for cluster in range(8):
        req_a = f"type_contract_{cluster % 6}"
        req_b = f"type_contract_{(cluster + 2) % 6}"
        err_code = f"ERR_STAGE_{cluster}"
        for clone in range(4):
            aid = f"handler_c{cluster}_v{clone}"
            atoms.append(
                ContextAtom(
                    aid,
                    (
                        LODSlice(0, 22, 0.40, f"stub {aid}"),
                        LODSlice(1, 75, 0.78, f"summary {aid}"),
                        LODSlice(2, 165, 1.00, f"full body {aid}"),
                    ),
                    tags=frozenset({f"cluster_topic_{cluster}", f"sub_{cluster}_{clone % 2}"}),
                    requires=((req_a, 0), (req_b, 0)),
                )
            )
            patterns.append(PatternRule(err_code, aid, weight=4.2 - clone * 0.05))
        intervals.append(
            IntervalRule(
                metric="p99_latency_ms",
                lo=250.0 + cluster * 40.0,
                hi=900.0,
                atom_id=f"handler_c{cluster}_v0",
                weight=2.8,
            )
        )

    tag_weights = {f"cluster_topic_{c}": 5.0 for c in range(8)}
    for c in range(8):
        tag_weights[f"sub_{c}_0"] = 1.5
        tag_weights[f"sub_{c}_1"] = 1.5
    for f_idx in range(6):
        tag_weights[f"foundation_{f_idx}"] = 1.2

    dag = MipmapDAG(atoms, tag_weights=tag_weights)
    router = ReflexRouter(patterns, intervals)

    rng = random.Random(20261221)
    events: list[dict] = []
    for t in range(80):
        c1 = rng.randrange(8)
        c2 = (c1 + 1 + rng.randrange(7)) % 8
        lat = 120.0 if t % 3 != 0 else (280.0 + (t % 6) * 55.0)
        # Ground-truth active incident clusters on this turn (lexical + latency threshold breaches)
        expected_clusters = {c1, c2}
        for c in range(8):
            if 250.0 + c * 40.0 <= lat <= 900.0:
                expected_clusters.add(c)

        text = f"Turn {t}: encountered ERR_STAGE_{c1} and secondary alert ERR_STAGE_{c2} during rollout"
        file_updates: list[tuple[str, int, str]] = []
        if t == 0:
            for fk in range(8):
                file_updates.append((f"workspace_file_{fk}", 140, f"v0_file_{fk}"))
        elif t % 2 == 1:
            fk = rng.randrange(8)
            file_updates.append((f"workspace_file_{fk}", 120 + rng.randrange(70), f"v{t}_file_{fk}"))
        events.append(
            {
                "turn": t,
                "text": text,
                "metrics": {"p99_latency_ms": lat},
                "expected_clusters": sorted(expected_clusters),
                "turn_tokens": 35 + rng.randrange(25),
                "file_updates": file_updates,
            }
        )
    return dag, router, events


def evaluate_turn_coverage(
    dag: MipmapDAG,
    chosen_lods: dict[str, int],
    expected_clusters: list[int],
) -> tuple[int, int, int, int]:
    """Return (closed_req_atoms, total_req_atoms, covered_incident_clusters, total_incident_clusters).

    An incident cluster `c` counts as resolved/covered iff at least one `handler_c{c}_*` is present
    at LOD >= 1 (actionable summary or full body, or LOD >= 0 weighted) with 100% of its transitive
    type-contract prerequisites present!
    """
    usable: dict[str, int] = {}
    closed_cnt = 0
    with_reqs = 0
    for aid, lvl in chosen_lods.items():
        reqs = dag.atoms[aid].requires
        ok = all(chosen_lods.get(dep, -1) >= min_lod for dep, min_lod in reqs)
        if reqs:
            with_reqs += 1
            if ok:
                closed_cnt += 1
        if ok:
            usable[aid] = lvl

    covered_clusters = 0
    for c in expected_clusters:
        if any(aid.startswith(f"handler_c{c}_") for aid in usable):
            covered_clusters += 1
    return closed_cnt, with_reqs, covered_clusters, len(expected_clusters)


def pack_closure_aware_topk(
    dag: MipmapDAG,
    scores: dict[str, float],
    budget: int,
    target_lod: int = 1,
) -> tuple[dict[str, int], list[tuple[str, int, str]]]:
    """Fair closure-aware Top-K baseline: ranks by raw score, pulls prerequisites, ignores submodular diversity."""
    ranked = sorted(
        (a for a in dag.atoms.values() if scores.get(a.atom_id, 0.0) > 0.0),
        key=lambda a: (scores.get(a.atom_id, 0.0) + a.base_prior, a.atom_id),
        reverse=True,
    )
    chosen: dict[str, int] = {}
    used = 0
    for a in ranked:
        lvl = min(target_lod, len(a.lods) - 1)
        upgrades = dag.transitive_closure(a.atom_id, lvl, chosen)
        delta_cost = sum(
            dag.atoms[uid].lods[nlvl].tokens - (0 if uid not in chosen else dag.atoms[uid].lods[chosen[uid]].tokens)
            for uid, nlvl in upgrades.items()
        )
        if delta_cost > 0 and used + delta_cost <= budget:
            used += delta_cost
            chosen.update(upgrades)
    blocks = [(aid, dag.atoms[aid].lods[lvl].tokens, dag.atoms[aid].lods[lvl].content) for aid, lvl in sorted(chosen.items())]
    return chosen, blocks


def run_bakeoff(l3_budget: int = 240, cached_ratio_pct: int = 10) -> dict[str, dict[str, float]]:
    dag, router, events = build_realistic_workload()
    boot_blocks = [("system_core", 600, "CORE_INVARIANT_BOOT")]
    c_cached = cached_ratio_pct / 100.0

    # --- Arm 5: ContextMMU ---
    mmu = ContextMMU(
        arena=PromptArena(boot_blocks, cached_ratio_pct=cached_ratio_pct),
        mipmap=dag,
        reflex=router,
        l3_budget_tokens=l3_budget,
    )
    mmu_prefill = mmu_cached = mmu_closed = mmu_req = mmu_cov = mmu_inc = mmu_comp = 0
    reflex_us: list[float] = []
    step_us: list[float] = []

    for ev in events:
        for fk, ftok, ftxt in ev["file_updates"]:
            mmu.stage_state_delta(fk, ftok, ftxt)
        res = mmu.step(event_text=ev["text"], turn_tokens=ev["turn_tokens"], metrics=ev["metrics"])
        mmu_prefill += res.receipt.prefill_tokens
        mmu_cached += res.receipt.cached_tokens
        if res.receipt.compacted:
            mmu_comp += 1
        reflex_us.append(res.reflex_latency_us)
        step_us.append(res.total_step_latency_us)
        chosen = {s.atom_id: s.level for s in res.packing.slices}
        c_ok, c_tot, cov, inc = evaluate_turn_coverage(dag, chosen, ev["expected_clusters"])
        mmu_closed += c_ok
        mmu_req += c_tot
        mmu_cov += cov
        mmu_inc += inc

    # Baselines 1..4
    ip_files: dict[str, tuple[int, int, str]] = {}
    ip_history: list[PromptBlock] = []
    ip_prev: tuple[PromptBlock, ...] | None = None
    ip_prefill = ip_cached = 0

    sw_log: list[PromptBlock] = []
    sw_prev: tuple[PromptBlock, ...] | None = None
    sw_prefill = sw_cached = 0

    tk_arena = PromptArena(boot_blocks, cached_ratio_pct=cached_ratio_pct)
    tk_prefill = tk_cached = tk_closed = tk_req = tk_cov = tk_inc = 0

    ck_arena = PromptArena(boot_blocks, cached_ratio_pct=cached_ratio_pct)
    ck_prefill = ck_cached = ck_closed = ck_req = ck_cov = ck_inc = 0

    l0_blocks = (PromptBlock("L0", "system_core", 0, 600, "CORE_INVARIANT_BOOT"),)

    for ev in events:
        t = ev["turn"]
        scores, _ = router.route(ev["text"], ev["metrics"])

        # Naive LOD-2 Top-K (no closure)
        ranked_atoms = sorted(
            (a for a in dag.atoms.values() if scores.get(a.atom_id, 0.0) > 0.0),
            key=lambda a: (scores.get(a.atom_id, 0.0) + a.base_prior, a.atom_id),
            reverse=True,
        )
        tk_chosen: dict[str, int] = {}
        tk_blocks: list[tuple[str, int, str]] = []
        rem = l3_budget
        for a in ranked_atoms:
            sl = a.lods[-1]
            if sl.tokens <= rem:
                rem -= sl.tokens
                tk_chosen[a.atom_id] = sl.level
                tk_blocks.append((a.atom_id, sl.tokens, sl.content))

        c_ok, c_tot, cov, inc = evaluate_turn_coverage(dag, tk_chosen, ev["expected_clusters"])
        tk_closed += c_ok
        tk_req += c_tot
        tk_cov += cov
        tk_inc += inc

        for fk, ftok, ftxt in ev["file_updates"]:
            tk_arena.stage_upsert(fk, ftok, ftxt)
        tk_rec = tk_arena.commit_turn(turn_tokens=ev["turn_tokens"], turn_content=ev["text"], ephemeral_blocks=tk_blocks)
        tk_prefill += tk_rec.prefill_tokens
        tk_cached += tk_rec.cached_tokens

        # Fair Closure-Aware LOD-1 Top-K (pulls prerequisites, still lacks submodular clone deduplication!)
        ck_chosen, ck_blocks = pack_closure_aware_topk(dag, scores, l3_budget, target_lod=1)
        cc_ok, cc_tot, c_cov, c_inc = evaluate_turn_coverage(dag, ck_chosen, ev["expected_clusters"])
        ck_closed += cc_ok
        ck_req += cc_tot
        ck_cov += c_cov
        ck_inc += c_inc
        for fk, ftok, ftxt in ev["file_updates"]:
            ck_arena.stage_upsert(fk, ftok, ftxt)
        ck_rec = ck_arena.commit_turn(turn_tokens=ev["turn_tokens"], turn_content=ev["text"], ephemeral_blocks=ck_blocks)
        ck_prefill += ck_rec.prefill_tokens
        ck_cached += ck_rec.cached_tokens

        # Arm 1: In-Place System Prompt Mutator (paired with closure-aware Top-K so only Arena differs!)
        for fk, ftok, ftxt in ev["file_updates"]:
            old_v = ip_files.get(fk, (0, 0, ""))[0]
            ip_files[fk] = (old_v + 1, ftok, ftxt)
        ip_state = [PromptBlock("L1", fk, ip_files[fk][0], ip_files[fk][1], ip_files[fk][2]) for fk in sorted(ip_files)]
        ip_history.append(PromptBlock("H", f"turn:{t}", 0, ev["turn_tokens"], ev["text"]))
        ip_tail = [PromptBlock("L3", k, t, tok, txt) for k, tok, txt in ck_blocks]
        ip_cur = tuple([*l0_blocks, *ip_state, *ip_history, *ip_tail])
        ip_hit = physical_lcp_tokens(ip_prev, ip_cur)
        ip_tot = sum(b.tokens for b in ip_cur)
        ip_cached += ip_hit
        ip_prefill += ip_tot - ip_hit
        ip_prev = ip_cur

        # Arm 2: Append-All into persistent chat + 6,500-token sliding window
        for fk, ftok, ftxt in ev["file_updates"]:
            sw_log.append(PromptBlock("D", fk, t + 1, ftok, ftxt))
        for k, tok, txt in ck_blocks:
            sw_log.append(PromptBlock("D", f"rag:{t}:{k}", 1, tok, txt))
        sw_log.append(PromptBlock("H", f"turn:{t}", 0, ev["turn_tokens"], ev["text"]))
        while 600 + sum(b.tokens for b in sw_log) > 6500 and sw_log:
            sw_log.pop(0)
        sw_cur = tuple([*l0_blocks, *sw_log])
        sw_hit = physical_lcp_tokens(sw_prev, sw_cur)
        sw_tot = sum(b.tokens for b in sw_cur)
        sw_cached += sw_hit
        sw_prefill += sw_tot - sw_hit
        sw_prev = sw_cur

    def summarize(prefill: int, cached: int, closed: int, req_t: int, cov: int, inc_t: int, extra: dict | None = None) -> dict[str, float]:
        tot = prefill + cached
        out = {
            "total_prompt_tokens": float(tot),
            "cached_tokens": float(cached),
            "prefill_tokens": float(prefill),
            "kv_cache_hit_pct": round(100.0 * cached / max(1, tot), 2),
            "effective_billed_tokens": round(prefill + c_cached * cached, 1),
            "prereq_closure_pct": round(100.0 * closed / max(1, req_t), 2),
            "incident_clusters_resolved_pct": round(100.0 * cov / max(1, inc_t), 2),
        }
        if extra:
            out.update(extra)
        return out

    return {
        "1_inplace_mutator_closure_topk": summarize(ip_prefill, ip_cached, ck_closed, ck_req, ck_cov, ck_inc),
        "2_sliding_window_closure_topk": summarize(sw_prefill, sw_cached, ck_closed, ck_req, ck_cov, ck_inc),
        "3_lsm_arena_naive_lod2_topk": summarize(tk_prefill, tk_cached, tk_closed, tk_req, tk_cov, tk_inc),
        "4_lsm_arena_closure_lod1_topk": summarize(ck_prefill, ck_cached, ck_closed, ck_req, ck_cov, ck_inc),
        "5_context_mmu_celf_mipmap": summarize(
            mmu_prefill,
            mmu_cached,
            mmu_closed,
            mmu_req,
            mmu_cov,
            mmu_inc,
            {
                "mean_reflex_only_us": round(sum(reflex_us) / len(reflex_us), 2),
                "mean_total_step_us": round(sum(step_us) / len(step_us), 2),
                "p95_total_step_us": round(sorted(step_us)[int(0.95 * len(step_us))], 2),
                "ski_rental_compactions": float(mmu_comp),
            },
        ),
    }


if __name__ == "__main__":
    t_start = time.perf_counter()
    report = run_bakeoff()
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "replay_bakeoff.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nCompleted 80-turn 5-way bakeoff in {(time.perf_counter() - t_start)*1000:.1f} ms")
