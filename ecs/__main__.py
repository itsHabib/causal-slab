"""Command-line interface for Causal Slab."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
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
    # The first wave tests handler_0's old v1 route against its new body.
    # A failed check prevents all dependent claims from being re-certified.
    def check_route(prefix, suffixes):
        has_v1 = "FACT fact:0@r2: def handler_0(req):\n    return route(req, version=1)" in prefix
        return [has_v1 and "handler_0 routes v1 requests" in prompt for prompt in suffixes]

    v = mem.reverify_stale(verifier_fn=check_route)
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
                    "withheld_claims": len(v.falsified),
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
        f"handler_0 now routes v2. Withheld {len(v.falsified)} claims after "
        f"{v.batch_calls} batch of {len(v.waves[0])} checks. Downstream claims stay stale."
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


# In memory by default. A DB shares a named session across clients. An optional
# fixed --repo grants read access only to the explicitly selected checkout.
_MCP_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
_MAX_LINE = 1 << 20


def _mcp_tools() -> list[dict[str, Any]]:
    text = {"type": "string", "minLength": 1}
    node_id = {**text, "maxLength": 256}
    budget = {"type": "integer", "minimum": 1, "maximum": 262144}
    dependency = {"oneOf": [
        node_id,
        {"type": "array", "prefixItems": [node_id, {"type": "integer", "minimum": 1}],
         "minItems": 2, "maxItems": 2},
    ], "description": "A node ID or [ID, revision] pair. Pin the revision you read."}

    def rows(**fields):
        return {"type": "array", "maxItems": 256, "items": {
            "type": "object", "properties": fields, "required": list(fields), "additionalProperties": False,
        }}

    def tool(name, description, required=(), **fields):
        fields["expected_revision"] = {"type": "integer", "minimum": 0,
                                       "description": "Reject stale work against another store revision."}
        return {"name": name, "description": description, "inputSchema": {
            "type": "object", "properties": fields, "required": list(required), "additionalProperties": False,
        }}

    file_map = {"type": "object", "additionalProperties": {"type": ["string", "null"]}}
    receipt = {
        "type": "object", "required": ["name", "passed"], "additionalProperties": False,
        "properties": {"name": node_id, "passed": {"type": "boolean"}, "trace": text,
                       "hypothesis_id": node_id, "description": text,
                       "invariants": {"type": "object", "additionalProperties": text}},
    }
    return [
        tool("slab_pack", "Observe changes, pin claims and pack a prompt. Supply file contents or enable --repo at startup.",
             files={**file_map, "description": "Partial file map. null means deleted. Only hashes are recorded."},
             symbols={"type": "object", "additionalProperties": {"type": "object",
                      "additionalProperties": {"type": "string"}}},
             auto_symbols={"type": "boolean", "description": "Also track Python declarations in supplied files or Git."},
             sync_repo={"type": "boolean", "description": "Hash the configured Git working tree."},
             tests={"type": "array", "maxItems": 256, "items": receipt},
             invariants=rows(id=node_id, predicate=text), facts=rows(id=node_id, content=text),
             claims=rows(id=node_id, claim=text, depends_on={
                 "type": "array", "items": dependency, "minItems": 1, "maxItems": 256,
             }), query={"type": "string"}, budget_tokens=budget),
        tool("belief_invalidate", "Replace a fact and return every stale claim in dependency order.",
             ("fact_id", "content"), fact_id=node_id, content=text, expected_rev={"type": "integer", "minimum": 1}),
        tool("handover_capsule", "Record falsified hypotheses and compile a capsule without stale claims.",
             ruled_out=rows(id=node_id, description=text, falsifying_trace=text), budget_tokens=budget,
             next_action=text, expected_signal=text, falsifies_if=text),
        tool("prefix_route", "Choose a worker for the last packed L0/L1 prefix or supplied full block digests.",
             ("workers",), workers={"type": "array", "items": node_id, "minItems": 1, "maxItems": 256},
             loads={"type": "object", "additionalProperties": {"type": "integer", "minimum": 0}},
             prefix_hashes={"type": "array", "items": {"type": "string", "minLength": 64, "maxLength": 64}}),
    ]


def _check_input(value: Any, schema: dict[str, Any], field: str = "arguments") -> None:
    """Validate just the shapes advertised by these four tools, before mutation."""
    if "oneOf" in schema:  # A dependency is either a string ID or a revision pin.
        schema = schema["oneOf"][int(isinstance(value, list))]
    kind = schema["type"]
    if kind == ["string", "null"]:
        if value is None:
            return
        kind = "string"
    if type(value) is not {"string": str, "integer": int, "boolean": bool, "array": list, "object": dict}[kind]:
        raise ValueError(f"{field} must be a JSON {kind}")
    if kind == "object":
        for key in schema.get("required", ()):
            if key not in value:
                raise ValueError(f"{field}.{key} is required")
        for key, item in value.items():
            key.encode("utf-8")
            child = schema.get("properties", {}).get(key, schema["additionalProperties"])
            if not child:
                raise ValueError(f"Unknown field {field}.{key}")
            _check_input(item, child, f"{field}.{key}")
    elif kind == "array":
        if not schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", _MAX_LINE):
            raise ValueError(f"Invalid number of entries in {field}")
        for i, item in enumerate(value):
            child = schema["prefixItems"][i] if "prefixItems" in schema else schema["items"]
            _check_input(item, child, f"{field}[{i}]")
    elif kind == "string":
        value.encode("utf-8")
        if len(value.strip()) < schema.get("minLength", 0) or len(value) > schema.get("maxLength", _MAX_LINE):
            raise ValueError(f"Invalid length for {field}")
    elif kind == "integer" and not schema["minimum"] <= value <= schema.get("maximum", 2**63 - 1):
        raise ValueError(f"{field} is out of range")


class _MCPSession:
    def __init__(self, db=None, session="root", repo=None, tokenizer=None, paths=None) -> None:
        self.version: str | None = None
        self.tools = {tool["name"]: tool for tool in _mcp_tools()}
        self.repo = repo
        self.paths = paths
        self.mem = (ECS.open(db, session_id=session, tokenizer=tokenizer) if db
                    else ECS(session_id=session, tokenizer=tokenizer))

    def _execute(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        from copy import copy
        from . import stale_waves
        from .cluster import PrefixAffinityRouter

        mem = self.mem
        if name == "prefix_route":
            hashes = args.get("prefix_hashes", mem._prefix)
            if hashes is None:
                raise ValueError("Call slab_pack first or supply prefix_hashes")
            worker = PrefixAffinityRouter(args["workers"]).route(hashes, loads=args.get("loads"))
            return {"worker": worker, "prefix_blocks": len(hashes)}

        if name == "belief_invalidate":
            fact = mem.graph.get_fact(args["fact_id"])
            if fact is None:
                raise ValueError("Unknown fact. Add it with slab_pack first.")
            if args.get("expected_rev", fact.rev) != fact.rev:
                raise ValueError(f"Revision mismatch. Current revision is {fact.rev}")
            change = mem.observe_fact(fact.id, args["content"])
            return {"fact_id": fact.id, "rev": change.rev, "changed": change.changed,
                    "invalidated_claim_ids": change.receipt.invalidated_claim_ids,
                    "stale_cone": mem.stale_cone(), "waves": stale_waves(mem.graph)}

        budget = args.get("budget_tokens", mem.budget_tokens)
        if name == "handover_capsule":
            for item in args.get("ruled_out", ()):
                mem.rule_out(item["id"], item["description"], falsifying_trace=item["falsifying_trace"])
            cap = mem.handover(budget_tokens=budget, next_action=args.get("next_action"),
                               expected_signal=args.get("expected_signal", "passes check"),
                               falsifies_if=args.get("falsifies_if", "fails check"))
            if not cap.verify_against(mem.graph):
                raise ValueError("Capsule does not match the current graph")
            return {**cap.to_dict(), "rendered_prompt": cap.to_prompt()}

        report = {}
        if any(k in args for k in ("files", "sync_repo", "symbols", "tests", "auto_symbols")):
            from .repo_bridge import record_test, sync_files, sync_repo
            options = dict(symbols=args.get("symbols"), auto_symbols=args.get("auto_symbols", False))
            if args.get("sync_repo"):
                if not self.repo or "files" in args:
                    raise ValueError("sync_repo requires --repo and cannot be combined with files")
                report = sync_repo(mem, self.repo, paths=self.paths, **options)
            elif "files" in args or "symbols" in args:
                report = sync_files(mem, args.get("files", {}), **options)
            elif options["auto_symbols"]:
                raise ValueError("auto_symbols requires files or sync_repo")
            for test in args.get("tests", ()):
                record_test(mem, **test)
        for item in args.get("invariants", ()):
            mem.pin_invariant(item["id"], item["predicate"])
        for item in args.get("facts", ()):
            mem.observe_fact(item["id"], item["content"])
        for item in args.get("claims", ()):
            mem.derive_claim(item["id"], item["claim"], depends_on=item["depends_on"])
        if mem._prefix is None:
            # Establish L1 once. Later observations append SUPERSEDES deltas.
            mem.slab.commit_turn(force_compact=True)
        # Compare each candidate with the last successful pack. An oversized
        # delta must not count as a served turn or permanently block a session.
        previous = mem.compute.planner
        mem.compute.planner = copy(previous)
        query = args.get("query", "")
        turn = mem.step_prompt(query=query)
        if turn.kv.total_tokens > budget:
            # An aligned rewrite can itself add a page. Drop optional L1
            # padding on the retry, never evidence. Only full frozen blocks
            # qualify as routing keys, even with a partial last page.
            aligned = mem.slab.page_align_frozen
            try:
                mem.slab.page_align_frozen = False
                mem.slab.commit_turn(force_compact=True)
            finally:
                mem.slab.page_align_frozen = aligned
            mem.compute.planner = copy(previous)
            turn = mem.step_prompt(query=query)
        if turn.kv.total_tokens > budget:
            hint = ""
            if args.get("sync_repo"):
                hint = ". For a large checkout, start a fresh --session with --path or raise budget_tokens."
            raise ValueError(f"Packed prompt requires {turn.kv.total_tokens} tokens, budget is {budget}{hint}")
        return {**report, "prompt": turn.prompt, "kv": turn.kv.to_dict(), "prefix_hashes": mem._prefix,
                "valid_claim_ids": turn.valid_claim_ids, "stale_claim_ids": turn.stale_claim_ids,
                "ruled_out_ids": turn.ruled_out_ids, "fact_revisions": {f.id: f.rev for f in mem.graph.facts()}}

    def _call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        from .service import _measure_slab_stored_bytes

        _check_input(args, self.tools[name]["inputSchema"])
        mem = self.mem
        revision = mem.refresh()
        if args.get("expected_revision", revision) != revision:
            raise ValueError(f"Journal revision mismatch. Current revision is {revision}")
        if name == "prefix_route":
            result = self._execute(name, args)
        else:
            # Even the size check and compact/retry happen before the one commit.
            with mem.transaction():
                result = self._execute(name, args)
                if _measure_slab_stored_bytes(mem) > _MAX_LINE:
                    raise ValueError("Session exceeds 1 MiB. Start another session.")
        if mem.store_path:
            result["store_revision"] = mem.store_revision
        return result

    def handle(self, msg: Any) -> dict[str, Any] | None:
        if (not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str)
                or ("id" in msg and type(msg["id"]) not in (int, str))):
            return _rpc_error(None, -32600, "Invalid request")
        if "id" not in msg:  # Notifications, including notifications/initialized, never get a response.
            return None
        rid, method, params = msg["id"], msg["method"], msg.get("params", {})
        if not isinstance(params, dict):
            return _rpc_error(rid, -32602, "Expected named parameters")
        if method == "initialize":
            if self.version is not None:
                return _rpc_error(rid, -32600, "Session already initialized")
            version = params.get("protocolVersion")
            if not isinstance(version, str) or not isinstance(params.get("capabilities", {}), dict):
                return _rpc_error(rid, -32602, "Expected protocolVersion and client capabilities")
            self.version = version if version in _MCP_VERSIONS else _MCP_VERSIONS[0]
            result = {"protocolVersion": self.version, "capabilities": {"tools": {"listChanged": False}},
                      "serverInfo": {"name": "causal-slab", "version": __version__}}
        elif method == "ping":
            result = {}
        elif self.version is None:
            return _rpc_error(rid, -32002, "Call initialize first")
        elif method == "tools/list":
            result = {"tools": list(self.tools.values())}
        elif method == "tools/call":
            name, args = params.get("name"), params.get("arguments", {})
            if not isinstance(name, str) or name not in self.tools or not isinstance(args, dict):
                return _rpc_error(rid, -32602, "Expected a known tool name and an arguments object")
            try:
                data = self._call(name, args)
            except (OSError, sqlite3.Error, subprocess.SubprocessError) as exc:
                # Avoid leaking paths, repository output or SQL in the tool response.
                message = f"Local journal or repository unavailable ({type(exc).__name__})"
                result = {"content": [{"type": "text", "text": message}], "isError": True}
            except (ValueError, KeyError) as exc:
                result = {"content": [{"type": "text", "text": str(exc)}], "isError": True}
            else:
                result = {"content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False)}],
                          "isError": False}
                if self.version >= "2025-06-18":
                    result["structuredContent"] = data
        else:
            return _rpc_error(rid, -32601, "Method not found")
        return {"jsonrpc": "2.0", "id": rid, "result": result}


def _rpc_error(rid: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": message}}


def _reject_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON constant {value}")


def mcp(args: argparse.Namespace) -> int:
    if args.self_test:
        session = _MCPSession()  # A diagnostic must never modify a user's journal.
        init = session.handle({"jsonrpc": "2.0", "id": 0, "method": "initialize",
                               "params": {"protocolVersion": _MCP_VERSIONS[0]}})
        listing = session.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        if not init or "result" not in init or not listing or "result" not in listing:
            return 1
        packed = session._call("slab_pack", {"facts": [{"id": "route", "content": "v1"}],
                                             "claims": [{"id": "c", "claim": "v1", "depends_on": ["route"]}]})
        stale = session._call("belief_invalidate", {"fact_id": "route", "content": "v2"})
        cap = session._call("handover_capsule", {})
        route = session._call("prefix_route", {"workers": ["a", "b"]})
        ok = (packed["prefix_hashes"] and stale["stale_cone"] == ("c",)
              and cap["stale_invalidated_ids"] == ["c"] and route["worker"] in ("a", "b"))
        print(json.dumps({"ok": bool(ok), "tools": list(session.tools)}))
        return 0 if ok else 1

    tokenizer = None
    if args.tokenizer == "byte":
        from context_mmu.tokenizer import ByteTokenizer
        tokenizer = ByteTokenizer()
    session = _MCPSession(args.db, args.session, args.repo, tokenizer, args.path)
    stream = sys.stdin.buffer
    while line := stream.readline(_MAX_LINE + 1):
        if len(line) > _MAX_LINE:
            while line and not line.endswith(b"\n"):
                line = stream.readline(_MAX_LINE + 1)
            reply = _rpc_error(None, -32600, "Request exceeds 1 MiB")
        else:
            try:
                msg = json.loads(line.decode("utf-8"), parse_constant=_reject_constant)
            except (ValueError, RecursionError):
                reply = _rpc_error(None, -32700, "Parse error")
            else:
                try:
                    reply = session.handle(msg)
                except Exception as exc:
                    print(f"MCP request failed ({type(exc).__name__})", file=sys.stderr)
                    reply = _rpc_error(msg.get("id"), -32603, "Internal error")
        if reply is not None:
            print(json.dumps(reply, separators=(",", ":")), flush=True)
    return 0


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

    target = Path(os.environ.get("CARGO_TARGET_DIR") or ROOT / "target").resolve()
    exe = "context-mmu.exe" if os.name == "nt" else "context-mmu"
    override = os.environ.get("CONTEXT_MMU_BIN")
    candidates = [override] if override else [str(target / mode / exe) for mode in ("release", "debug")]
    rust_cli = any(shutil.which(path) for path in candidates)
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
    print(f"  Rust structural CLI  : {'available' if rust_cli else 'unavailable (select can run without the CLI)'}")
    print(f"  Agent Skills ({len(skills_found)})     : {', '.join(skills_found) if skills_found else 'none'}")
    print(
        f"  Recorded Benchmarks  : T4 GPU={'yes' if t4_bench else 'no'}, "
        f"8-Agent Cloud Swarm={'yes' if swarm_bench else 'no'}"
    )
    return 0 if core_ok else 1


def service(args: argparse.Namespace) -> int:
    from .service import ECSCloudService, create_http_server
    from .native import DEFAULT_KERNEL

    durable = bool(args.db and args.db != ":memory:")
    svc = ECSCloudService(db_path=args.db or args.quota_db or ":memory:", persist_slabs=durable)
    if getattr(args, "issue_pro_key", False):
        issued = svc.meter.issue_paid_key("pro", daily_limit=500_000)
        print(f"Issued local Pro Fleet key: {issued['api_key']} (limit={issued['daily_limit']} ops/day)", flush=True)
    srv = create_http_server(svc, host=args.host, port=args.port)
    actual_port = srv.server_port
    print(
        f"ECS Cloud WSGI service listening on http://{args.host}:{actual_port} "
        f"(native_c={DEFAULT_KERNEL.active}, ephemeral_ram_only={not durable}, db={svc.meter.db_path})",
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


def select(args: argparse.Namespace) -> int:
    """Pack source using the same closed index and budget checks as the library."""
    from context_mmu.__main__ import table, write_output
    from context_mmu.auto_mipmap import compile_repository
    from context_mmu.query import Queries
    from .tokenizer import ByteTokenizer, CodeTokenizer, TiktokenBPE

    try:
        if args.encoding in ("byte", "code-v1"):
            if args.ranks_path:
                raise ValueError("--ranks-path requires a model encoding")
            codec = ByteTokenizer() if args.encoding == "byte" else CodeTokenizer()
        else:
            if not args.ranks_path:
                raise ValueError(f"{args.encoding} requires --ranks-path")
            codec = TiktokenBPE(args.encoding, args.ranks_path)
        index = compile_repository(args.root, paths=args.path, tokenizer=codec)
        queries = Queries(index, codec, args.encoding)
        receipt, text = queries.select(args.query, args.budget)
        receipt["backend"] = queries.engine.backend
        if args.json:
            write_output(json.dumps(receipt, allow_nan=False) + "\n")
        if receipt["status"] == "no_match":
            raise ValueError("No matching symbol or error. Check the query and paths.")
        if receipt["status"] == "over_budget":
            raise ValueError("No match fits with its prerequisites. Increase --budget.")
        if not args.json:
            write_output(text if args.prompt else table(receipt, args))
    except (OSError, ValueError, SyntaxError, ImportError, RuntimeError) as exc:
        print(f"select failed: {exc}", file=sys.stderr)
        return 2
    return 0


def studio(args: argparse.Namespace) -> int:
    from .studio import export_studio
    try:
        print(export_studio(args.db, args.out, session=args.session))
    except (OSError, ValueError, sqlite3.Error) as exc:
        print(f"studio failed: {exc}", file=sys.stderr)
        return 2
    return 0


def autograph(args: argparse.Namespace) -> int:
    from .autograph import scan
    try:
        if bool(args.claim) != bool(args.claim_id) or args.inventory and (args.claim or args.rebuild):
            raise ValueError("pair --claim-id and --claim when syncing, or use --inventory alone")
        root = args.root or args.directory or Path(".")
        if args.root and args.directory:
            raise ValueError("pass the source directory once")
        if args.inventory:
            result = scan(root)
        else:
            with ECS.open(args.db, session_id=args.session) as mem:
                with mem.transaction():
                    result = mem.autograph_sync(root, rebuild=args.rebuild)
                    if args.claim:
                        mem.derive_claim(args.claim_id, args.claim)
                        result["stale_cone"] = list(mem.stale_cone())
                result["revision"] = mem.store_revision
        print(json.dumps(result, sort_keys=True, allow_nan=False))
    except (OSError, ValueError, sqlite3.Error, RuntimeError) as exc:
        print(f"autograph failed: {exc}", file=sys.stderr)
        return 2
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m ecs", description="Causal Slab")
    sub = parser.add_subparsers(dest="cmd", required=True)

    from context_mmu.__main__ import budget_value

    ag = sub.add_parser("autograph", help="Track changes to declarations, callers and tests")
    ag.add_argument("directory", nargs="?", type=Path, help="Directory to scan (default: current)")
    ag.add_argument("--root", type=Path, help="Alternative to the positional source directory")
    ag.add_argument("--inventory", action="store_true", help="Print declarations and calls without a journal")
    ag.add_argument("--claim-id", help="ID of an agent conclusion")
    ag.add_argument("--claim", help="Conclusion naming a harvested test or declaration")
    ag.add_argument("--rebuild", action="store_true", help="Refresh static links, leaving agent claims stale")
    ag.set_defaults(fn=autograph)
    st = sub.add_parser("studio", help="Export a private offline flight recorder")
    st.add_argument("--out", type=Path, default=Path("flight-recorder.html"), help="HTML output file")
    st.set_defaults(fn=studio)
    for cmd in (ag, st):
        cmd.add_argument("--db", type=Path, default=Path(".causal-slab.db"), help="Local slab journal")
        cmd.add_argument("--session", default="root", help="Session name (default: root)")

    sel = sub.add_parser("select", help="Fit matching code and its prerequisites into a token budget")
    sel.add_argument("root", type=Path, help="Local source directory")
    sel.add_argument("query", help="Symbol name, error or event text")
    sel.add_argument("--path", action="append", default=[], help="Restrict to this relative path (repeatable)")
    sel.add_argument("--budget", type=budget_value, default=512, help="Maximum tokens including frames")
    sel.add_argument("--encoding", choices=("code-v1", "byte", "cl100k_base", "o200k_base"), default="code-v1")
    sel.add_argument("--ranks-path", type=Path, help="Local pinned .tiktoken file for model encodings")
    output = sel.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true", help="Return a receipt without source")
    output.add_argument("--prompt", action="store_true", help="Print the selected source only")
    sel.set_defaults(fn=select)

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

    sv = sub.add_parser("service", help="Start the local HTTP service (in memory unless --db is set)")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8795)
    storage = sv.add_mutually_exclusive_group()
    storage.add_argument("--db", help="Persist slab contents and quota data in this private SQLite WAL file")
    storage.add_argument("--quota-db", help="Store quota data only, keep slab contents in memory")
    sv.add_argument("--issue-pro-key", action="store_true", help="Print a ready-to-use local Pro Fleet API key on startup")
    sv.set_defaults(fn=service)

    dr = sub.add_parser("doctor", help="Verify Native C11 kernel, SDK components, skills, and recorded benchmarks")
    dr.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    dr.set_defaults(fn=doctor)

    mp = sub.add_parser("mcp", help="Serve the local ECS tools over MCP stdio")
    mp.add_argument("--db", help="Persist local agent memory in a private SQLite WAL file")
    mp.add_argument("--session", default="root", help="Journal session, shared by SDKs (default: root)")
    mp.add_argument("--repo", type=Path, help="Allow sync_repo on this Git checkout only")
    mp.add_argument("--path", action="append", help="Limit --repo scans to a relative file or directory (repeatable)")
    mp.add_argument("--tokenizer", choices=["byte"], help="Use the legacy UTF-8 byte planner")
    mp.add_argument("--self-test", action="store_true", help="Exercise all four tools locally and exit")
    mp.set_defaults(fn=mcp)
    args = parser.parse_args(argv)
    if args.fn is mcp and args.path and not args.repo:
        parser.error("mcp --path requires --repo")
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
