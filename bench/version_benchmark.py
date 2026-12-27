#!/usr/bin/env python3
"""Compare the pinned Python v0.1 engine with both public v1.0 Rust modes.

Run after a release-mode native build with python -B bench/version_benchmark.py.
Each trial starts a new session. Time public turns including writes and PyO3
conversion, excluding construction, input preparation, validation and scoring.
"""

import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
import platform
from statistics import mean, median
import subprocess
import sys
import tarfile
import tempfile
from time import perf_counter_ns
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench import replay_bakeoff as replay
from context_mmu import Engine
from bench.replay_optimum import check_proof

BASELINE = "bf9ffc4ef48ea183d47cd183751f87786bbb7376"
PYTHON, CELF, AUTO = "v0.1_python_celf", "v1.0_rust_celf", "v1.0_rust_auto"
ARMS = (PYTHON, CELF, AUTO)


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, env={**os.environ, "GIT_NO_LAZY_FETCH": "1"}
    )


def source_fingerprint():
    inputs = [
        *ROOT.glob("context_mmu/*.py"),
        *ROOT.glob("crates/*/src/**/*.rs"),
        *ROOT.glob("crates/*/Cargo.toml"),
        ROOT / "Cargo.toml",
        ROOT / "Cargo.lock",
        ROOT / ".cargo/config.toml",
        ROOT / "pyproject.toml",
        Path(__file__).resolve(),
        ROOT / "bench/replay_bakeoff.py",
        ROOT / "bench/replay_optimum.py",
    ]
    digest = sha256()
    for source in sorted(inputs):
        digest.update(source.relative_to(ROOT).as_posix().encode() + b"\0")
        digest.update(sha256(source.read_bytes()).digest())
    return digest.hexdigest()


def load_baseline():
    if (
        git("show", BASELINE + ":bench/replay_bakeoff.py")
        != (ROOT / "bench/replay_bakeoff.py").read_bytes()
    ):
        raise ValueError("workload differs from the pinned reference")
    # A separate package name keeps all relative imports in the historical tree.
    source = git("archive", "--prefix=mmu_v01/", BASELINE + ":context_mmu")
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(fileobj=io.BytesIO(source)) as archive:
            archive.extractall(tmp, filter="data")
        with patch.object(sys, "path", [tmp, *sys.path]):
            import mmu_v01
    return mmu_v01


def workload(old):
    # Capture the original rules and weights before their constructors compile
    # indexes. The wrapped calls build real v0.1 objects for the Python arm.
    with (
        patch.multiple(
            replay,
            ContextAtom=old.ContextAtom,
            LODSlice=old.LODSlice,
            IntervalRule=old.IntervalRule,
            PatternRule=old.PatternRule,
        ),
        patch.object(replay, "MipmapDAG", wraps=old.MipmapDAG) as graph,
        patch.object(replay, "ReflexRouter", wraps=old.ReflexRouter) as router,
    ):
        dag, reflex, events = replay.build_realistic_workload()
    if len(events) != 80:
        raise ValueError("expected the full 80-turn replay")
    patterns, intervals = router.call_args.args
    config = dict(
        arena=dict(boot_blocks=[("system_core", 600, "CORE_INVARIANT_BOOT")], cached_ratio_pct=10),
        l3_budget_tokens=240,
        atoms=[dict(asdict(a), tags=sorted(a.tags)) for a in dag.atoms.values()],
        tag_weights=graph.call_args.kwargs["tag_weights"],
        patterns=list(map(asdict, patterns)),
        intervals=list(map(asdict, intervals)),
    )
    turns = [
        dict(
            event_text=e["text"],
            turn_tokens=e["turn_tokens"],
            metrics=e["metrics"],
            upserts=[dict(key=k, tokens=n, content=s) for k, n, s in e["file_updates"]],
        )
        for e in events
    ]

    def session(arm):
        if arm != PYTHON:
            solver = "auto" if arm == AUTO else "celf"
            return Engine(dict(config, solver=solver), backend="rust").step, turns
        mmu = old.ContextMMU(
            arena=old.PromptArena(**config["arena"]),
            mipmap=dag,
            reflex=reflex,
            l3_budget_tokens=config["l3_budget_tokens"],
        )

        def step(event):
            for update in event["file_updates"]:
                mmu.stage_state_delta(*update)
            return mmu.step(
                event_text=event["text"], turn_tokens=event["turn_tokens"], metrics=event["metrics"]
            )

        return step, events

    return dag, events, session, config["tag_weights"]


def measure(step, turns):
    rows, samples = [], []
    start = perf_counter_ns()
    for turn in turns:
        before = perf_counter_ns()
        rows.append(step(turn))
        samples.append(perf_counter_ns() - before)
    return rows, samples, perf_counter_ns() - start


def legacy_result(row):
    # Drop only the two internal timers. v0.1 had neither stream nor cache profiles.
    receipt, packing = asdict(row.receipt), asdict(row.packing)
    receipt.update(blocks=list(receipt["blocks"]), cache=None)
    packing["slices"] = list(packing["slices"])
    return dict(
        receipt=receipt,
        packing=packing,
        stream=[],
        reflex_scores=row.reflex_scores,
        reflex_reasons=row.reflex_reasons,
    )


def check_celf(old, native):
    for i, (expected, actual) in enumerate(zip(old, native, strict=True)):
        plan = actual["packing"].copy()
        diagnostics = plan.pop("diagnostics")
        if diagnostics["solver"] != "celf" or diagnostics["fallback"] is not None:
            raise AssertionError(f"unexpected CELF diagnostics at turn {i}: {diagnostics}")
        comparable = dict(actual, packing=plan)
        for key in expected.keys() | comparable.keys():
            if expected[key] != comparable[key]:
                raise AssertionError(f"v0.1/v1.0 CELF mismatch at turn {i} in {key}")


def check_auto(rows):
    dag, _, _ = replay.build_realistic_workload()
    for i, row in enumerate(rows, 1):
        reference = asdict(dag.pack(240, row["reflex_scores"], solver="auto"))
        reference["slices"] = list(reference["slices"])
        if reference != row["packing"]:
            raise AssertionError(f"Python and native automatic packing differ at turn {i}")


def proofs(celf, auto):
    gaps, fallbacks, nodes = [], Counter(), []
    for i, (base, candidate) in enumerate(zip(celf, auto, strict=True)):
        plan = candidate["packing"]
        d = plan["diagnostics"]
        nodes.append(d["search_nodes"])
        value = base["packing"]["objective_value"]
        if d["celf_objective"] != value:
            raise AssertionError(f"different CELF starting value at turn {i}")
        if d["fallback"] is not None:
            if (
                d["solver"] != "celf"
                or d["exact_objective"] is not None
                or d["optimality_gap"] is not None
                or plan["objective_value"] != value
                or plan["slices"] != base["packing"]["slices"]
            ):
                raise AssertionError(f"invalid fallback at turn {i}: {d}")
            fallbacks[d["fallback"]] += 1
            continue
        optimum = plan["objective_value"]
        gap = (optimum - value) / optimum if optimum else 0.0
        if (
            d["solver"] != "exact"
            or d["exact_objective"] != optimum
            or optimum < value
            or not math.isclose(d["optimality_gap"], gap)
        ):
            raise AssertionError(f"invalid proof at turn {i}: {d}")
        gaps.append(100 * gap)
    summary = None
    if gaps:
        summary = dict(
            mean=round(mean(gaps), 6),
            max=round(max(gaps), 6),
            positive_turns_above_1e_10_pct=sum(g > 1e-10 for g in gaps),
        )
    return dict(
        proved_turns=len(gaps),
        independently_verified_with_integer_dp=len(gaps),
        fallback_turns=sum(fallbacks.values()),
        fallback_reasons=dict(fallbacks),
        celf_gap_pct_proved_only=summary,
        max_search_nodes=max(nodes),
        median_search_nodes=median(nodes),
    )


def quality(dag, events, rows):
    counts = []
    actionable = 0
    for event, row in zip(events, rows, strict=True):
        chosen = {s["atom_id"]: s["level"] for s in row["packing"]["slices"]}
        counts.append(replay.evaluate_turn_coverage(dag, chosen, event["expected_clusters"]))
        for cluster in event["expected_clusters"]:
            if any(
                key.startswith(f"handler_c{cluster}_")
                and level >= 1
                and all(chosen.get(dep, -1) >= minimum for dep, minimum in dag.atoms[key].requires)
                for key, level in chosen.items()
            ):
                actionable += 1
    closed, req, covered, incidents = map(sum, zip(*counts))
    hits = sum(r["receipt"]["cached_tokens"] for r in rows)
    prefill = sum(r["receipt"]["prefill_tokens"] for r in rows)
    return dict(
        prereq_closed=closed,
        prereq_total=req,
        prereq_closure_pct=round(100 * closed / req, 2),
        incidents_covered=covered,
        incidents_total=incidents,
        incident_coverage_pct=round(100 * covered / incidents, 2),
        mean_objective=round(mean(r["packing"]["objective_value"] for r in rows), 6),
        incidents_with_lod1_or_better=actionable,
        cached_tokens=hits,
        prefill_tokens=prefill,
        hit_pct=round(100 * hits / (hits + prefill), 3),
        effective_tokens=(100 * prefill + 10 * hits) / 100,
    )


def distribution(samples, unit):
    return dict(
        median=round(median(samples) / unit, 3),
        p95=round(sorted(samples)[math.ceil(0.95 * len(samples)) - 1] / unit, 3),
    )


def benchmark(trials):
    dag, events, session, weights = workload(load_baseline())
    reference = {}
    samples = {arm: [] for arm in ARMS}
    walls = {arm: [] for arm in ARMS}
    # Warm each implementation once, then rotate order to share first/last slots.
    for trial in range(trials + 1):
        offset = trial % len(ARMS)
        for arm in ARMS[offset:] + ARMS[:offset]:
            rows, times, wall = measure(*session(arm))
            if arm == PYTHON:
                rows = list(map(legacy_result, rows))
            if trial == 0:
                reference[arm] = rows
                continue
            if rows != reference[arm]:
                raise AssertionError(f"nonrepeatable {arm} output in trial {trial}")
            samples[arm].extend(times)
            walls[arm].append(wall)
    check_celf(reference[PYTHON], reference[CELF])
    check_auto(reference[AUTO])
    for row in reference[AUTO]:
        if row["packing"]["diagnostics"]["solver"] == "exact":
            check_proof(dag.atoms, row["reflex_scores"], weights, row["packing"])
    results = {}
    for arm in ARMS:
        results[arm] = dict(
            step_us=distribution(samples[arm], 1_000),
            replay_wall_ms=distribution(walls[arm], 1_000_000),
            trial_walls_ms=[round(ns / 1_000_000, 3) for ns in walls[arm]],
            median_wall_speedup_vs_v01=round(median(walls[PYTHON]) / median(walls[arm]), 3),
            quality=quality(dag, events, reference[arm]),
        )
    results[AUTO].update(proofs(reference[CELF], reference[AUTO]))
    return dict(
        baseline_commit=BASELINE,
        engine_and_workload_sha256=source_fingerprint(),
        python=platform.python_version(),
        machine=platform.machine(),
        os=platform.system(),
        cpu=(
            subprocess.check_output(
                ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
            if platform.system() == "Darwin"
            else platform.processor()
        ),
        rustc=subprocess.check_output(["rustc", "--version"], text=True).strip(),
        workload="bench/replay_bakeoff.py",
        seed=20261221,
        turns=len(events),
        l3_budget_tokens=240,
        cached_ratio_pct=10,
        trials=trials,
        warmup_replays_per_arm=1,
        timing=(
            "Fresh sessions, pooled turns including writes and native conversion. "
            "Setup and scoring excluded. Nearest-rank p95."
        ),
        parity="All shared CELF output fields per turn, excluding timers and v1 solver diagnostics.",
        coverage="One closed handler at any LOD covers an incident, as in evaluate_turn_coverage.",
        celf_matching_turns=len(events),
        auto_matching_python_plans=len(events),
        arms=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=9)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    print(json.dumps(benchmark(args.trials), indent=2, allow_nan=False))
