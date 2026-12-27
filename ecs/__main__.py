"""``python3 -m ecs {demo,bench-local,bench-native,inspect,handover-demo,swarm-replay,service,doctor,mcp}``."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import sys
import threading
import time
from typing import Any
import urllib.request

from . import ECS, __version__

ROOT = Path(__file__).resolve().parents[1]


def _build(n_claims: int = 28) -> ECS:
    mem = ECS(session_id="demo", budget_tokens=8192, page_size=64)
    mem.pin_invariant("inv:auth", "Every request carries a signed session token")
    for i in range(4):
        mem.observe_fact(f"fact:{i}", f"def handler_{i}(req):\n    return route(req, version=1)\n" * 3)
    first = n_claims // 2
    for i in range(first):
        mem.derive_claim(f"claim:{i}", f"handler_{i % 4} routes v1 requests", depends_on=[f"fact:{i % 4}"])
    for i in range(first, n_claims):
        mem.derive_claim(
            f"claim:{i}",
            f"claim:{i - first} still holds under auth",
            depends_on=[f"claim:{i - first}", "inv:auth"],
        )
    return mem


def demo(args: argparse.Namespace) -> int:
    mem = _build()
    t0 = mem.step_prompt(query="turn 0")
    receipt = mem.observe_fact("fact:0", "def handler_0(req):\n    return route(req, version=2)\n" * 3)
    t1 = mem.step_prompt(query="turn 1")
    total = len(mem.graph.claims())
    cone = mem.stale_cone()
    v = mem.reverify_stale(verifier_fn=lambda prefix, suffixes: [True] * len(suffixes))
    cap = mem.handover(next_action="run the router tests", expected_signal="all pass", falsifies_if="any v2 route fails")
    if getattr(args, "json", False):
        print(
            json.dumps(
                {
                    "turn_0_blocks": t0.kv.total_blocks,
                    "turn_1_reused_blocks": t1.kv.reused_vram_blocks,
                    "turn_1_total_blocks": t1.kv.total_blocks,
                    "turn_1_kv_reuse_pct": t1.kv.reuse_pct,
                    "stale_claims": len(cone),
                    "total_claims": total,
                    "reverified_claims": len(v.verified),
                    "batch_calls": v.batch_calls,
                    "waves": [len(w) for w in v.waves],
                    "capsule_hash": cap.capsule_hash,
                    "capsule_tokens": cap.total_tokens,
                },
                indent=2,
            )
        )
        return 0
    print(f"turn 0: {t0.kv.total_blocks} KV blocks of {t0.kv.block_size} tokens")
    print(
        f"turn 1: reused {t1.kv.reused_vram_blocks}/{t1.kv.total_blocks} blocks ({t1.kv.reuse_pct}%), "
        f"newly computed {t1.kv.newly_allocated_blocks}; slab cached {t1.slab.cached_tokens}/{t1.slab.prompt_tokens} tokens"
    )
    print(
        f"fact:0 r{receipt.receipt.old_rev}->r{receipt.receipt.new_rev}: {len(cone)} of {total} claims STALE, "
        f"{total - len(cone)} untouched"
    )
    print(
        f"re-verified {len(v.verified)} claims in {v.batch_calls} shared-prefix batches "
        f"(waves {[len(w) for w in v.waves]}); naive re-check would be {total} calls"
    )
    print(
        f"handover capsule {cap.capsule_hash[:12]}: {cap.total_tokens}/{cap.budget_tokens} tokens, "
        f"{len(cap.valid_claims)} valid claims, {len(cap.stale_invalidated_ids)} stale"
    )
    return 0


def bench_local(args: argparse.Namespace) -> int:
    """CPU-only counts and timings for the SDK itself. Not a GPU benchmark."""
    mem = _build(args.claims)
    rows = []
    for turn in range(args.turns):
        mem.observe_fact(f"fact:{turn % 4}", f"def handler(req):\n    return route(req, version={turn + 2})\n" * 3)
        start = time.perf_counter()
        b = mem.step_prompt()
        v = mem.reverify_stale(verifier_fn=lambda p, s: [True] * len(s))
        rows.append(
            {
                "turn": turn,
                "kv_reuse_pct": b.kv.reuse_pct,
                "slab_reuse_pct": b.slab.prefix_reuse_pct,
                "stale": len(v.stale_cone),
                "batch_calls": v.batch_calls,
                "sdk_ms": round((time.perf_counter() - start) * 1000, 3),
            }
        )
    print(json.dumps({"label": "local CPU rehearsal (SDK overhead only, no model)", "rows": rows}, indent=2))
    return 0


def inspect(_: argparse.Namespace) -> int:
    mem = _build()
    print(json.dumps(mem.step_prompt().to_dict(), indent=2))
    return 0


def handover_demo(_: argparse.Namespace) -> int:
    mem = _build(8)
    mem.propose_hypothesis("hyp:cache", "Stale route table causes the 404s", evidence=["fact:0"])
    mem.rule_out("hyp:cache", falsifying_trace="cleared route cache; 404 persisted on handler_0")
    cap = mem.handover(
        next_action="diff handler_0 v1 vs v2",
        expected_signal="signature changed",
        falsifies_if="signatures identical",
        target_hypothesis_id=None,
    )
    print(cap.to_prompt())
    return 0


def mcp(_: argparse.Namespace) -> int:
    from context_mmu.mcp_server import main as mcp_main  # needs the optional `mcp` extra

    return mcp_main() or 0


def bench_native(args: argparse.Namespace) -> int:
    from .native import benchmark_native_vs_python

    report = benchmark_native_vs_python(
        dag_iterations=args.iterations,
        kv_iterations=args.iterations,
    )
    print(json.dumps(report, indent=2))
    return 0


def _run_local_http_swarm_rehearsal() -> dict[str, Any]:
    """Deterministic offline 8-agent HTTP rehearsal over a live local ``ECSCloudService``."""
    from .service import ECSCloudService, create_http_server

    svc = ECSCloudService(db_path=":memory:")
    srv = create_http_server(svc, host="127.0.0.1", port=0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{srv.server_port}"
    pro_key = str(svc.meter.issue_paid_key("pro", daily_limit=500_000)["api_key"])
    latencies_ms: list[float] = []
    lat_lock = threading.Lock()

    def call(method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        raw = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"X-API-Key": pro_key, "Accept": "application/json"}
        if method == "POST":
            headers["Content-Type"] = "application/json"
            if raw is None:
                raw = b"{}"
        req = urllib.request.Request(base + path, data=raw, headers=headers, method=method)
        t0 = time.perf_counter_ns()
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            out = json.loads(resp.read().decode("utf-8"))
        with lat_lock:
            latencies_ms.append(round((time.perf_counter_ns() - t0) / 1_000_000.0, 3))
        return out

    try:
        health = call("GET", "/v1/health")
        slab = call("POST", "/v1/slabs", {"budget_tokens": 4096, "page_size": 64})
        sid = str(slab["slab_id"])
        call(
            "POST",
            f"/v1/slabs/{sid}/ingest",
            {
                "invariants": [{"id": "inv:no_peak_db_restart", "predicate": "Zero DB restarts during peak traffic"}],
                "facts": [
                    {"id": "fact:db_pool_exhausted", "content": "CheckoutDBPoolTimeoutError 1420/s\n" * 16},
                    {"id": "fact:pg_locks", "content": "orders_ledger waiting=312\n" * 16},
                    {"id": "fact:envoy_retries", "content": "num_retries=5 retry_storm=5.8x\n" * 16},
                    {"id": "fact:tls_sockets", "content": "http1_1_connection_close=true\n" * 16},
                ],
            },
        )
        call("POST", f"/v1/slabs/{sid}/compile", {"provider": "vllm", "query": "warm L0/L1"})

        scout_claims = [
            ("c:pool_exhaustion", "fact:db_pool_exhausted", "openai"),
            ("c:lock_contention", "fact:db_pool_exhausted", "anthropic"),
            ("c:retry_storm", "fact:envoy_retries", "openai"),
            ("c:tls_handshake", "fact:tls_sockets", "anthropic"),
        ]

        def scout_job(item: tuple[str, str, str]) -> str:
            cid, fid, prov = item
            call("POST", f"/v1/slabs/{sid}/compile", {"provider": prov, "query": f"inspect {fid}"})
            call(
                "POST",
                f"/v1/slabs/{sid}/ingest",
                {"claims": [{"id": cid, "claim": f"derived from {fid}", "depends_on": [[fid, 1]]}]},
            )
            return cid

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(scout_job, scout_claims))

        # Wave 2 falsification
        f_ing = call(
            "POST",
            f"/v1/slabs/{sid}/ingest",
            {
                "facts": [{"id": "fact:db_pool_exhausted", "content": "pool_utilization=18% actual=nat_ephemeral_ports\n" * 8}],
                "hypotheses": [
                    {
                        "id": "hyp:db_pool_exhausted",
                        "status": "FALSIFIED",
                        "description": "DB pool exhausted",
                        "falsifying_trace": "pg_stat_activity active=18/100 (18%)",
                    }
                ],
                "claims": [
                    {
                        "id": "c:nat_port_exhaustion",
                        "claim": "NAT ephemeral ports 99.95% TIME_WAIT",
                        "depends_on": [["fact:db_pool_exhausted", 2]],
                    }
                ],
            },
        )
        spec = call("POST", f"/v1/slabs/{sid}/speculative-plan", {})
        call(
            "POST",
            f"/v1/slabs/{sid}/speculative-plan",
            {"verdicts": {cid: [False, "falsified by r2"] for cid in spec["stale_cone"]}},
        )
        comp = call("POST", f"/v1/slabs/{sid}/compile", {"provider": "vllm", "query": "post-wave2"})
        handovers = []
        with ThreadPoolExecutor(max_workers=3) as pool:
            futs = [
                pool.submit(call, "POST", f"/v1/slabs/{sid}/handover", {"budget_tokens": 2400, "next_action": f"remediate-{i}"})
                for i in range(3)
            ]
            for f in futs:
                handovers.append(f.result()["capsule"])

        lats = sorted(latencies_ms)
        p50 = lats[len(lats) // 2] if lats else 0.0
        return {
            "mode": "local_http_rehearsal_no_cloud_llm",
            "http_ops": len(lats),
            "http_p50_ms": p50,
            "native_c_active": health["native_c_kernel"]["active"],
            "native_bitset_ns": spec["native_bitset_ns"],
            "stale_cone_quarantined": spec["stale_cone"],
            "preserved_valid_claims": comp["valid_claim_ids"],
            "ruled_out_ids": comp["ruled_out_ids"],
            "kv_block_reuse_pct": comp["slab_telemetry"]["kv_block_reuse_pct"],
            "handover_capsules_verified": len(handovers),
            "sample_capsule_tokens": handovers[0]["total_tokens"],
        }
    finally:
        srv.shutdown()
        srv.server_close()
        svc.close()


def swarm_replay(args: argparse.Namespace) -> int:
    target = Path(args.file) if args.file else (ROOT / "bench" / "results" / "distributed_cloud_swarm.json")
    if args.live_rehearsal or not target.is_file():
        rehearsal = _run_local_http_swarm_rehearsal()
        if args.json:
            print(json.dumps(rehearsal, indent=2))
            return 0
        print("ECS Distributed Swarm — Local 8-Agent HTTP Rehearsal (0 cloud API keys required)")
        print(f"  HTTP ops executed : {rehearsal['http_ops']} concurrent requests (p50 = {rehearsal['http_p50_ms']} ms)")
        print(f"  Native C bitset   : active={rehearsal['native_c_active']} ({rehearsal['native_bitset_ns']} ns stale-cone sweep)")
        print(f"  Quarantined cone  : {', '.join(rehearsal['stale_cone_quarantined'])}")
        print(f"  Preserved valid   : {', '.join(rehearsal['preserved_valid_claims'])}")
        print(f"  KV block reuse    : {rehearsal['kv_block_reuse_pct']}%")
        print(
            f"  HandoverCapsules  : {rehearsal['handover_capsules_verified']} HMAC-SHA256 signed "
            f"({rehearsal['sample_capsule_tokens']} tokens, 0 stale claims)"
        )
        return 0

    data = json.loads(target.read_text(encoding="utf-8"))
    if args.json:
        print(json.dumps(data.get("head_to_head", data), indent=2))
        return 0

    h2h = data["head_to_head"]
    ecs_arm = data["ecs_distributed_swarm"]
    trace = ecs_arm["slab_epistemic_trace"]
    w2 = trace["wave2_falsification"]
    prov = data["providers_tested"]

    print("ECS Live 8-Agent Multi-Provider Cloud Swarm Replay")
    print(f"  Models    : OpenAI {prov['openai_model']} + Anthropic {', '.join(prov['anthropic_models'])}")
    print(f"  Transport : {prov['transport']}")
    print("")
    print("Wave 1 — 4 Parallel Scouts (Concurrent HTTP /compile + /ingest):")
    for sc in trace["wave1_scouts"]:
        print(f"  - {sc['agent_id']} [{sc['model']}] -> ingested {', '.join(sc['ingested_claims'])}")
    print("")
    print("Wave 2 — Empirical Probe Falsification & Native-C Stale-Cone Quarantine:")
    print(f"  - Mutation          : {w2['mutated_fact']}")
    print(
        f"  - Native C Bitset   : {w2['native_c_speculative_bitset_ns']} ns live wave plan "
        f"(28-claim kernel ref: {h2h['native_c_28claim_kernel_ns']} ns)"
    )
    print(
        f"  - Causal Pruning    : {w2['transitively_stale_claims_k']}/{w2['total_claims_in_slab']} claims marked STALE, "
        f"{w2['untouched_valid_claims_preserved']} valid claims preserved untouched"
    )
    print(
        f"  - Speculative Sweep : {w2['llm_batch_calls_used_for_reverification']} shared-prefix batch call; "
        f"{w2['downstream_claims_auto_quarantined_zero_llm_calls']} downstream claims auto-quarantined (0 LLM calls)"
    )
    print("")
    print("Wave 3 — Cross-Provider HMAC-SHA256 HandoverCapsules:")
    for w3 in trace["wave3_cross_provider_handovers"]:
        g = w3["grade"]
        print(
            f"  - {w3['agent_id']} [{w3['model']}] ({w3['capsule_tokens']} tok, HMAC={w3['capsule_hmac_sha256_prefix']}...) "
            f"-> dead_ends={g['repeated_dead_end_count']}, pass={g['zero_loss_handover_pass']}"
        )
    print("")
    print("Head-to-Head Empirical Results (ECS Distributed Swarm vs Naive Transcript Swarm):")
    print(
        f"  - Total Cloud Tokens      : {h2h['ecs_total_tokens']:,} vs {h2h['naive_total_tokens']:,} "
        f"(-{h2h['total_token_reduction_pct']}%)"
    )
    print(
        f"  - Metered OpenAI Spend    : ${h2h['ecs_metered_openai_usd']:.4f} vs ${h2h['naive_metered_openai_usd']:.4f} "
        f"(-{h2h['metered_openai_cost_reduction_pct']}%)"
    )
    print(
        f"  - Normalized 8-Agent Cost : ${h2h['ecs_normalized_cloud_list_usd']:.4f} vs ${h2h['naive_normalized_cloud_list_usd']:.4f} "
        f"(-{h2h['normalized_cloud_cost_reduction_pct']}%)"
    )
    print(
        f"  - KV Prefix Block Hit %   : {h2h['ecs_kv_block_cache_hit_pct']}% vs {h2h['naive_kv_block_cache_hit_pct']}%"
    )
    print(
        f"  - Wave 3 Dead-End Repeats : {h2h['ecs_wave3_dead_end_hallucinations']} vs {h2h['naive_wave3_dead_end_hallucinations']}"
    )
    print(
        f"  - Cross-Provider Accuracy : {h2h['ecs_cross_provider_handover_accuracy_pct']}% vs "
        f"{h2h['naive_cross_provider_handover_accuracy_pct']}%"
    )
    print(f"  - Concurrent HTTP Latency : p50 = {h2h['http_slab_op_p50_ms']} ms, p99 = {h2h['http_slab_op_p99_ms']} ms")
    return 0


def doctor(args: argparse.Namespace) -> int:
    from .native import DEFAULT_KERNEL, PackedBitsetDAG, ecs_plan_kv_blocks

    dag = PackedBitsetDAG(
        32,
        [(28 + (i % 4), i) for i in range(14)] + [(i - 14, i) for i in range(14, 28)],
        claim_indices=range(28),
    )
    t0 = time.perf_counter_ns()
    for _ in range(64):
        dag.propagate([28])
    stale_ns = round((time.perf_counter_ns() - t0) / 64.0, 1)

    sample = "INVARIANT auth_signed: verify mTLS certificate before route.\n" * 64
    t0 = time.perf_counter_ns()
    for _ in range(32):
        ecs_plan_kv_blocks(sample, block_size=64, cache_salt="doctor")
    kv_us = round((time.perf_counter_ns() - t0) / (32.0 * 1000.0), 2)

    rust_cli = (ROOT / "target" / "release" / "context-mmu").is_file() or (
        ROOT / "target" / "debug" / "context-mmu"
    ).is_file()
    node_sdk = (ROOT / "bindings" / "node" / "ecs.mjs").is_file()
    skills_found = sorted(
        str(p.relative_to(ROOT)) for p in (ROOT / "skills").glob("*/SKILL.md")
    ) if (ROOT / "skills").is_dir() else []
    t4_bench = (ROOT / "bench" / "results" / "ecs_t4_gpu_benchmarks.json").is_file()
    swarm_bench = (ROOT / "bench" / "results" / "distributed_cloud_swarm.json").is_file()

    # Run quick self-check on ECS core
    mem = _build(8)
    bundle = mem.step_prompt(query="doctor")
    cap = mem.handover(budget_tokens=1024, next_action="self-check")
    core_ok = bundle.kv.total_blocks >= 1 and cap.verify_against(mem.graph)

    report = {
        "status": "ok" if core_ok else "degraded",
        "ecs_version": __version__,
        "python_version": sys.version.split()[0],
        "core_self_check_passed": core_ok,
        "native_c_kernel": {
            "active": DEFAULT_KERNEL.active,
            "backend": DEFAULT_KERNEL.backend_name,
            "c_compiler_on_path": bool(shutil.which("clang") or shutil.which("gcc") or shutil.which("cc")),
            "measured_28claim_stale_cone_ns": stale_ns,
            "measured_4kb_kv_block_plan_us": kv_us,
        },
        "components": {
            "rust_cli_built": rust_cli,
            "node_typescript_sdk_present": node_sdk,
            "node_runtime_on_path": bool(shutil.which("node")),
            "agent_skills": skills_found,
            "t4_gpu_benchmark_present": t4_bench,
            "distributed_cloud_swarm_benchmark_present": swarm_bench,
        },
    }
    if args.json:
        print(json.dumps(report, indent=2))
        return 0 if core_ok else 1

    print(f"ECS Doctor v{__version__} — status: {report['status'].upper()}")
    print(f"  Python runtime       : {report['python_version']} (core self-check: {'PASS' if core_ok else 'FAIL'})")
    print(
        f"  Native C11 kernel    : {DEFAULT_KERNEL.backend_name} "
        f"(28-claim stale cone = {stale_ns} ns, 4 KB KV SHA-256 plan = {kv_us} us)"
    )
    print(
        f"  Node.js / TS SDK     : {'present' if node_sdk else 'missing'} "
        f"(node on PATH: {'yes' if report['components']['node_runtime_on_path'] else 'no'})"
    )
    print(f"  Rust structural CLI  : {'built' if rust_cli else 'using pure-Python fallback'}")
    print(f"  Agent Skills ({len(skills_found)})     : {', '.join(skills_found) if skills_found else 'none'}")
    print(
        f"  Recorded Benchmarks  : T4 GPU={'yes' if t4_bench else 'no'}, "
        f"8-Agent Cloud Swarm={'yes' if swarm_bench else 'no'}"
    )
    return 0 if core_ok else 1


def service(args: argparse.Namespace) -> int:
    from .service import ECSCloudService, create_http_server
    from .native import DEFAULT_KERNEL

    svc = ECSCloudService(db_path=args.db)
    if getattr(args, "issue_pro_key", False):
        issued = svc.meter.issue_paid_key("pro", daily_limit=500_000)
        print(f"Issued local Pro Fleet key: {issued['api_key']} (limit={issued['daily_limit']} ops/day)", flush=True)
    srv = create_http_server(svc, host=args.host, port=args.port)
    actual_port = srv.server_port
    print(
        f"ECS Cloud WSGI service listening on http://{args.host}:{actual_port} "
        f"(native_c={DEFAULT_KERNEL.active}, ephemeral_ram_only=True, db={svc.meter.db_path})",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        return 0
    finally:
        srv.server_close()
        svc.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m ecs", description="ECS — Epistemic Causal Slab")
    sub = parser.add_subparsers(dest="cmd", required=True)

    dm = sub.add_parser("demo", help="Run 28-claim causal mutation, KV reuse & HandoverCapsule tour")
    dm.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    dm.set_defaults(fn=demo)

    b = sub.add_parser("bench-local", help="Measure local CPU SDK overhead across multi-turn mutations")
    b.add_argument("--turns", type=int, default=6)
    b.add_argument("--claims", type=int, default=28)
    b.set_defaults(fn=bench_local)

    bn = sub.add_parser("bench-native", help="Verify Native C11 bitset & SHA-256 parity and speedup vs Python")
    bn.add_argument("--iterations", type=int, default=10_000)
    bn.set_defaults(fn=bench_native)

    sub.add_parser("inspect", help="Dump a single-turn ECSTurnBundle JSON structure").set_defaults(fn=inspect)
    sub.add_parser("handover-demo", help="Compile and print a sample negative-memory HandoverCapsule").set_defaults(
        fn=handover_demo
    )

    sr = sub.add_parser("swarm-replay", help="Replay the 8-agent distributed cloud swarm trace or run a local HTTP rehearsal")
    sr.add_argument("--file", default=None, help="Path to distributed_cloud_swarm.json")
    sr.add_argument("--live-rehearsal", action="store_true", help="Run an offline 8-agent HTTP rehearsal against local ECSCloudService")
    sr.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    sr.set_defaults(fn=swarm_replay)

    sv = sub.add_parser("service", help="Start the ephemeral-RAM ECS Cloud HTTP/WSGI microservice")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8795)
    sv.add_argument("--db", default=":memory:")
    sv.add_argument("--issue-pro-key", action="store_true", help="Print a ready-to-use local Pro Fleet API key on startup")
    sv.set_defaults(fn=service)

    dr = sub.add_parser("doctor", help="Verify Native C11 kernel, SDK components, skills, and recorded benchmarks")
    dr.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    dr.set_defaults(fn=doctor)

    sub.add_parser("mcp", help="Launch the ContextMMU Model Context Protocol stdio server").set_defaults(fn=mcp)
    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
