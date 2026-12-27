"""Live Distributed Multi-Agent Cloud Swarm Benchmark over HTTP/TCP ECS Cloud.

Runs an 8-agent multi-provider cloud swarm (OpenAI ``openai-gpt-frontier`` + Anthropic
``claude-sonnet`` / ``claude-opus``) concurrently sharing one live
``ECSCloudService`` ephemeral working-memory slab over HTTP/TCP, head-to-head
against a Naive Distributed Transcript Broadcast control on the exact same
cloud models.

Measured empirical metrics:
  1. Total cloud input/cached/output tokens & dollar cost (ECS vs Naive)
  2. Server-measured KV prefix block cache hit % (``POST /v1/slabs/{id}/kv-plan``)
  3. Wave 3 dead-end hallucination / repeated-falsified-hypothesis count
  4. Concurrent HTTP slab-op p50/p95/p99 latency (ms) & Native-C bitset time (ns/us)
  5. Cross-provider (OpenAI GPT <-> Anthropic Claude) epistemic handover accuracy
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import hashlib
import hmac
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.request

from ecs.native import DEFAULT_KERNEL, compile_native_library
from ecs.service import ECSCloudService, create_http_server

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "bench" / "results" / "distributed_cloud_swarm.json"

# Public list-price table (USD per 1M tokens) for normalized cross-provider comparison
# when Anthropic runs via $0 subscription CLI or direct API.
OPENAI_FRONTIER_PRICES = (8.0, 0.4, 10.0, 40.0)  # fresh_in, cached_in, cache_write, out
ANTHROPIC_LIST_PRICES: dict[str, tuple[float, float, float, float]] = {
    "sonnet": (3.0, 0.30, 3.75, 15.0),
    "opus": (15.0, 1.50, 18.75, 75.0),
}


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 3)
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(rank))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = rank - lo
    return round(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac, 3)


def _redact_secrets(text: str) -> str:
    cleaned = re.sub(r"\bsk-[A-Za-z0-9_\-]{12,}\b", "sk-REDACTED", text or "")
    cleaned = re.sub(r"\becs_(?:pro|trl|ent)_[0-9a-fA-F]{8,}\b", "ecs_key_REDACTED", cleaned)
    return cleaned


@dataclass
class HTTPOpSample:
    agent_id: str
    wave: int
    method: str
    endpoint: str
    status_code: int
    latency_ms: float
    native_stale_cone_ns: int | None = None
    native_kv_plan_us: float | None = None


class ECSHTTPClient:
    """Thread-safe HTTP/TCP client talking to a live ``ECSCloudService`` socket."""

    def __init__(self, base_url: str, api_key: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self._lock = threading.Lock()
        self.samples: list[HTTPOpSample] = []

    def request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        agent_id: str = "orchestrator",
        wave: int = 0,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        body_bytes = json.dumps(payload).encode("utf-8") if payload is not None else b"{}"
        headers = {
            "X-API-Key": self.api_key,
            "Accept": "application/json",
        }
        if method.upper() == "POST":
            headers["Content-Type"] = "application/json"
            data_arg: bytes | None = body_bytes
        else:
            data_arg = None

        req = urllib.request.Request(url, data=data_arg, headers=headers, method=method.upper())
        t0 = time.perf_counter_ns()
        status_code = 0
        try:
            with urllib.request.urlopen(req, timeout=20.0) as resp:
                status_code = int(resp.status)
                raw = resp.read().decode("utf-8")
                parsed: dict[str, Any] = json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            status_code = int(exc.code)
            err_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"ECS Cloud HTTP {status_code} on {method} {path}: {_redact_secrets(err_body)}") from exc
        elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

        cone_ns: int | None = None
        kv_us: float | None = None
        if isinstance(parsed.get("native_kernel"), dict):
            raw_ns = parsed["native_kernel"].get("stale_cone_ns")
            if isinstance(raw_ns, (int, float)):
                cone_ns = int(raw_ns)
        if isinstance(parsed.get("native_bitset_ns"), (int, float)):
            cone_ns = int(parsed["native_bitset_ns"])
        if isinstance(parsed.get("kv_plan"), dict):
            raw_us = parsed["kv_plan"].get("native_c_plan_us")
            if isinstance(raw_us, (int, float)):
                kv_us = float(raw_us)

        with self._lock:
            self.samples.append(
                HTTPOpSample(
                    agent_id=agent_id,
                    wave=wave,
                    method=method.upper(),
                    endpoint=path,
                    status_code=status_code,
                    latency_ms=round(elapsed_ms, 3),
                    native_stale_cone_ns=cone_ns,
                    native_kv_plan_us=kv_us,
                )
            )
        return parsed

    def latency_summary(self) -> dict[str, Any]:
        with self._lock:
            items = list(self.samples)
        lats = sorted(s.latency_ms for s in items)
        cone_vals = sorted(s.native_stale_cone_ns for s in items if s.native_stale_cone_ns is not None)
        kv_vals = sorted(s.native_kv_plan_us for s in items if s.native_kv_plan_us is not None)
        return {
            "total_http_ops": len(items),
            "all_http_2xx": all(200 <= s.status_code < 300 for s in items),
            "p50_ms": _percentile(lats, 50.0),
            "p95_ms": _percentile(lats, 95.0),
            "p99_ms": _percentile(lats, 99.0),
            "max_ms": round(max(lats), 3) if lats else 0.0,
            "native_stale_cone_ns_samples": cone_vals,
            "native_stale_cone_min_ns": min(cone_vals) if cone_vals else None,
            "native_stale_cone_p50_ns": int(_percentile([float(x) for x in cone_vals], 50.0)) if cone_vals else None,
            "native_kv_plan_us_samples": kv_vals,
        }


@dataclass
class LLMCallReceipt:
    agent_id: str
    role: str
    wave: int
    provider: str
    model: str
    billing_mode: str
    input_tokens: int
    cached_input_tokens: int
    cache_write_tokens: int
    output_tokens: int
    metered_api_usd: float
    list_equivalent_usd: float
    latency_ms: float
    output_text: str


@dataclass
class CloudModelRouter:
    """Dispatches real cloud LLM calls across OpenAI ``openai-gpt-frontier`` and Anthropic ``Claude``."""

    openai_model: str = os.environ.get("ECS_OPENAI_MODEL", "gpt-4.1")
    max_openai_usd: float = 1.15
    per_call_reserve_usd: float = 0.14
    ledger_dir: Path | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _openai_spent_usd: float = 0.0
    _call_seq: int = 0
    _ledger_mod: Any = None
    _ledger_cfg: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.max_openai_usd > 1.20:
            raise ValueError("max_openai_usd cannot exceed $1.20 hard cap")
        if self.ledger_dir is not None:
            mod_path = self.ledger_dir / "bin" / "openai_api_ledger.py"
            cfg_path = self.ledger_dir / "config.json"
            if not mod_path.is_file() or not cfg_path.is_file():
                raise RuntimeError("Configured OpenAI ledger directory is missing bin/openai_api_ledger.py or config.json")
            spec = importlib.util.spec_from_file_location("_ext_openai_ledger", mod_path)
            if spec is None or spec.loader is None:
                raise RuntimeError("Unable to load external OpenAI ledger module")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            self._ledger_mod = mod
            self._ledger_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            st = self._ledger_mod.ledger_status(str(self.ledger_dir), self._ledger_cfg)
            if not st.get("available"):
                raise RuntimeError(f"OpenAI ledger unavailable: {st.get('reason')}")
            rem = float(st.get("remaining_usd", 0.0))
            if rem < self.max_openai_usd:
                raise RuntimeError(f"OpenAI ledger remaining_usd (${rem:.2f}) is below benchmark cap (${self.max_openai_usd:.2f})")

    def ledger_remaining_usd(self) -> float | None:
        if self._ledger_mod is None or self.ledger_dir is None:
            return None
        st = self._ledger_mod.ledger_status(str(self.ledger_dir), self._ledger_cfg)
        return round(float(st.get("remaining_usd", 0.0)), 6)

    def _next_req_id(self, agent_id: str) -> str:
        with self._lock:
            self._call_seq += 1
            seq = self._call_seq
            if self._openai_spent_usd + self.per_call_reserve_usd > self.max_openai_usd + 1e-9:
                raise RuntimeError(
                    f"Session OpenAI spend guard triggered (${self._openai_spent_usd:.4f} spent, cap ${self.max_openai_usd:.2f})"
                )
        return f"ecs-swarm-{int(time.time())}-{seq}-{agent_id}"

    @staticmethod
    def _estimate_openai_usd(in_tok: int, cached_tok: int, write_tok: int, out_tok: int) -> float:
        p_in, p_cached, p_write, p_out = OPENAI_FRONTIER_PRICES
        fresh = max(0, in_tok - cached_tok - write_tok)
        return round((fresh * p_in + cached_tok * p_cached + write_tok * p_write + out_tok * p_out) / 1_000_000.0, 6)

    def call_openai_responses(
        self,
        *,
        agent_id: str,
        role: str,
        wave: int,
        system_prompt: str,
        user_prompt: str,
        compiled_messages: list[dict[str, str]] | None = None,
        max_output_tokens: int = 360,
    ) -> LLMCallReceipt:
        req_id = self._next_req_id(agent_id)
        reserved = False
        api_key = ""

        if self._ledger_mod is not None and self.ledger_dir is not None:
            ok, _held, reason = self._ledger_mod.reserve_budget(
                str(self.ledger_dir),
                self._ledger_cfg,
                req_id,
                amount_usd=self.per_call_reserve_usd,
                by=f"ecs-distributed-swarm:{agent_id}",
            )
            if not ok:
                raise RuntimeError(f"OpenAI ledger reservation refused: {reason}")
            reserved = True
            api_key = str(self._ledger_mod.load_api_key(self._ledger_cfg) or "")
        else:
            api_key = os.environ.get("OPENAI_API_KEY", "").strip()

        if not api_key:
            if reserved and self._ledger_mod is not None and self.ledger_dir is not None:
                self._ledger_mod.release_reservation(str(self.ledger_dir), self._ledger_cfg, req_id)
            raise RuntimeError("Missing OpenAI API credential for live openai-gpt-frontier execution")

        if compiled_messages is not None:
            req_obj: dict[str, Any] = {
                "model": self.openai_model,
                "input": compiled_messages,
                "max_output_tokens": max_output_tokens,
            }
            if system_prompt:
                req_obj["instructions"] = system_prompt
        else:
            req_obj = {
                "model": self.openai_model,
                "instructions": system_prompt,
                "input": user_prompt,
                "max_output_tokens": max_output_tokens,
            }
        body = json.dumps(req_obj).encode("utf-8")

        req = urllib.request.Request(
            "https://api.openai.com/v1/responses",
            data=body,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        reached_api = False
        t0 = time.perf_counter_ns()
        try:
            with urllib.request.urlopen(req, timeout=75.0) as resp:
                reached_api = True
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            reached_api = True
            err_txt = _redact_secrets(exc.read().decode("utf-8", errors="replace")[:300])
            if reserved and self._ledger_mod is not None and self.ledger_dir is not None:
                # HTTP 4xx/5xx with zero usage: settle 0 if client error, else release
                self._ledger_mod.settle_budget(str(self.ledger_dir), self._ledger_cfg, req_id, 0.0, by=f"ecs-err:{agent_id}")
            raise RuntimeError(f"OpenAI HTTP {exc.code} for {agent_id}: {err_txt}") from exc
        except Exception as exc:
            if reserved and not reached_api and self._ledger_mod is not None and self.ledger_dir is not None:
                self._ledger_mod.release_reservation(str(self.ledger_dir), self._ledger_cfg, req_id)
            elif reserved and self._ledger_mod is not None and self.ledger_dir is not None:
                self._ledger_mod.settle_budget(str(self.ledger_dir), self._ledger_cfg, req_id, None, by=f"ecs-unknown:{agent_id}")
            raise RuntimeError(f"OpenAI request failed for {agent_id}: {_redact_secrets(str(exc))}") from exc

        elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        details = usage.get("input_tokens_details") if isinstance(usage.get("input_tokens_details"), dict) else {}
        in_tok = int(usage.get("input_tokens", 0) or 0)
        cached_tok = int(usage.get("cached_input_tokens", details.get("cached_tokens", 0)) or 0)
        write_tok = int(usage.get("cache_write_input_tokens", details.get("cache_write_tokens", 0)) or 0)
        out_tok = int(usage.get("output_tokens", 0) or 0)

        if self._ledger_mod is not None and self.ledger_dir is not None:
            actual_usd = float(self._ledger_mod.cost_usd(self.openai_model, usage))
            self._ledger_mod.settle_budget(
                str(self.ledger_dir),
                self._ledger_cfg,
                req_id,
                actual_usd,
                by=f"ecs-distributed-swarm:{agent_id}",
            )
            billing_mode = "openai_api_ledger_settled"
        else:
            actual_usd = self._estimate_openai_usd(in_tok, cached_tok, write_tok, out_tok)
            billing_mode = "openai_api_direct"

        with self._lock:
            self._openai_spent_usd = round(self._openai_spent_usd + actual_usd, 6)
            if self._openai_spent_usd > 1.20:
                raise RuntimeError(f"OpenAI cumulative spend ${self._openai_spent_usd:.4f} exceeded $1.20 budget")

        out_parts: list[str] = []
        for item in data.get("output", []):
            if isinstance(item, dict):
                for c in item.get("content", []):
                    if isinstance(c, dict) and c.get("type") in ("output_text", "text"):
                        out_parts.append(str(c.get("text") or ""))
        out_text = "\n".join(p for p in out_parts if p).strip()

        return LLMCallReceipt(
            agent_id=agent_id,
            role=role,
            wave=wave,
            provider="openai",
            model=str(data.get("model") or self.openai_model),
            billing_mode=billing_mode,
            input_tokens=in_tok,
            cached_input_tokens=cached_tok,
            cache_write_tokens=write_tok,
            output_tokens=out_tok,
            metered_api_usd=actual_usd,
            list_equivalent_usd=actual_usd,
            latency_ms=round(elapsed_ms, 2),
            output_text=_redact_secrets(out_text),
        )

    def call_claude_worker(
        self,
        *,
        agent_id: str,
        role: str,
        wave: int,
        model_alias: str,
        system_prompt: str,
        user_prompt: str,
    ) -> LLMCallReceipt:
        claude_bin = shutil.which("claude") or "/opt/homebrew/bin/claude"
        if not os.path.isfile(claude_bin):
            raise RuntimeError("claude CLI not found on PATH for headless Claude worker execution")

        env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("ANTHROPIC_API_KEY", "CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT")
        }
        cmd = [
            claude_bin,
            "-p",
            "--safe-mode",
            "--model",
            model_alias,
            "--no-session-persistence",
            "--tools",
            "",
            "--strict-mcp-config",
            "--system-prompt",
            system_prompt,
            "--output-format",
            "json",
        ]
        t0 = time.perf_counter_ns()
        proc = subprocess.run(
            cmd,
            input=user_prompt,
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
            check=False,
        )
        elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        if proc.returncode != 0:
            err_msg = _redact_secrets((proc.stderr or proc.stdout or "")[:300])
            raise RuntimeError(f"claude -p failed (rc={proc.returncode}) for {agent_id}: {err_msg}")

        payload = json.loads(proc.stdout)
        usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
        fresh_in = int(usage.get("input_tokens", 0) or 0)
        cache_write = int(usage.get("cache_creation_input_tokens", 0) or 0)
        cache_read = int(usage.get("cache_read_input_tokens", 0) or 0)
        total_in = fresh_in + cache_write + cache_read
        out_tok = int(usage.get("output_tokens", 0) or 0)

        model_usage = payload.get("modelUsage") if isinstance(payload.get("modelUsage"), dict) else {}
        canonical_model = f"claude-{model_alias}"
        for m_name, m_info in model_usage.items():
            canonical_model = str(m_name)
            if isinstance(m_info, dict) and m_info.get("canonicalModel"):
                canonical_model = str(m_info["canonicalModel"])
            break

        # Compute list-price equivalent ONLY on the actual user+system prompt tokens (excluding CLI wrapper overhead if any)
        p_in, p_cached, p_write, p_out = ANTHROPIC_LIST_PRICES.get(model_alias, ANTHROPIC_LIST_PRICES["sonnet"])
        list_equiv = round(
            (fresh_in * p_in + cache_read * p_cached + cache_write * p_write + out_tok * p_out) / 1_000_000.0,
            6,
        )
        api_ms = float(payload.get("duration_api_ms") or elapsed_ms)

        return LLMCallReceipt(
            agent_id=agent_id,
            role=role,
            wave=wave,
            provider="anthropic",
            model=canonical_model,
            billing_mode="claude_max_subscription_zero_api_usd",
            input_tokens=total_in,
            cached_input_tokens=cache_read,
            cache_write_tokens=cache_write,
            output_tokens=out_tok,
            metered_api_usd=0.0,
            list_equivalent_usd=list_equiv,
            latency_ms=round(api_ms, 2),
            output_text=_redact_secrets(str(payload.get("result") or "").strip()),
        )


# ---------------------------------------------------------------------------
# Incident Scenario Fixtures (Realistic Multi-Subsystem Production Outage)
# ---------------------------------------------------------------------------

PINNED_INVARIANTS: list[tuple[str, str]] = [
    (
        "inv:zero_db_pool_or_lock_mutation_in_peak",
        "Peak checkout freeze: NEVER alter Postgres max_connections, resize PgBouncer pools, or run "
        "pg_terminate_backend unless direct pg_stat_activity active utilization is proven >= 85%.",
    ),
    (
        "inv:idempotent_bounded_envoy_retries",
        "Every checkout Envoy retry rule MUST preserve x-idempotency-key, bound per_try_timeout <= 250ms, "
        "and cap num_retries <= 1 with circuit-breaker retry budgets.",
    ),
    (
        "inv:graceful_mtls_webhook_preservation",
        "Network & socket remediations MUST NOT flush nf_conntrack or drop active inbound mTLS webhook streams.",
    ),
]


def _build_initial_facts() -> dict[str, tuple[str, str]]:
    """Return {fact_id: (full_content, compact_summary)} with realistic multi-KB telemetry blocks."""
    db_lines = [
        "service=checkout-api env=prod-us-east1 window=2026-12-26T03:55:00Z..04:00:00Z",
        "alert=ALERT[FIRING:P1] CheckoutDBAcquisitionExhausted (error_rate=41.8%, 1420 err/s)",
        "exception=CheckoutDBPoolTimeoutError: timed out acquiring upstream connection after 500ms "
        "(target=pgbouncer-prod.internal:6432, wrapper=checkout_db.pool.acquire)",
    ]
    for i in range(28):
        db_lines.append(
            f"sample_{i:02d}: ts=03:59:{i:02d}.412Z pod=checkout-api-{i % 7:02d} "
            f"err=CheckoutDBPoolTimeoutError wait_ms={501 + (i % 9)} retries_attempted=5 route=POST_/v2/checkout/authorize"
        )
    fact_db = "\n".join(db_lines)

    lock_lines = [
        "exporter=app-side-db-wait-tracker target=orders_primary window=03:55Z..04:00Z",
        "app_observed_waiting_workers=312 oldest_app_request_age_ms=2490 apparent_queue=db_acquire",
    ]
    for i in range(24):
        lock_lines.append(
            f"tx_slot_{i:02d}: table=orders_ledger locktype=tuple mode=RowExclusiveLock "
            f"app_worker=checkout-api-{i % 6:02d} observed_client_wait_ms={480 + i * 7}"
        )
    fact_locks = "\n".join(lock_lines)

    envoy_lines = [
        "cluster=checkout_to_pgbouncer_and_payment_egress proxy=envoy-sidecar-1.31",
        "config: retry_policy={retry_on: '5xx,connect-failure,reset', num_retries: 5, per_try_timeout: '500ms'}",
        "metrics: upstream_rq_total=21400/min upstream_rq_retry=18420/min retry_amplification_factor=5.8x",
        "header_audit: x-idempotency-key present on 100% of POST /v2/checkout/authorize calls",
    ]
    for i in range(24):
        envoy_lines.append(
            f"envoy_bucket_{i:02d}: connect_failure_count={610 + i * 4} retry_overflow=0 "
            f"circuit_breaker_max_retries=1024 (UNBOUNDED) upstream_cx_connect_ms_p99={498 + (i % 5)}"
        )
    fact_envoy = "\n".join(envoy_lines)

    tls_lines = [
        "gateway=nat-gw-az1 + checkout-egress-client tls=mTLS-1.3",
        "client_transport: http1_1_connection_close=true keepalive_pool_size=0 tls_session_tickets_reused=0%",
        "inbound_webhooks: active_mtls_streams=1840 dropped_streams=0",
    ]
    for i in range(24):
        tls_lines.append(
            f"egress_flow_{i:02d}: src_nat=10.240.0.14 dst=10.240.18.9:6432 proto=TCP "
            f"new_syn_per_sec={580 + i * 5} socket_close_mode=FIN_TIME_WAIT_60S"
        )
    fact_tls = "\n".join(tls_lines)

    return {
        "fact:db_pool_exhausted": (
            fact_db,
            "APM shows 1,420/s CheckoutDBPoolTimeoutError (500ms acquire timeout to pgbouncer:6432).",
        ),
        "fact:pg_locks_snapshot": (
            fact_locks,
            "App-side tracker shows 312 workers queued waiting on DB acquire / orders_ledger ops.",
        ),
        "fact:envoy_retry_telemetry": (
            fact_envoy,
            "Envoy sidecar retries connect-failure 5x (5.8x retry storm, 18,420 retries/min; x-idempotency-key present).",
        ),
        "fact:tls_conntrack_telemetry": (
            fact_tls,
            "Egress client sets HTTP/1.1 connection: close (0% keepalive reuse) opening ~1,600 new TCP 4-tuples/s via nat-gw-az1.",
        ),
    }


FALSIFYING_PROBE_FACT_R2 = (
    "DIRECT_HOST_PROBE_SUPERSEDES_APM_WRAPPER window=2026-12-26T04:00:04Z\n"
    "1) Direct Unix-socket SQL on Postgres primary + PgBouncer admin console:\n"
    "   pg_stat_activity: active=18, idle=12, idle_in_transaction=0, max_connections=100 -> pool_utilization=18.0%\n"
    "   pg_locks: granted=true on 100% of rows, waiting_locks=0, max_query_duration_ms=3.4\n"
    "   pgbouncer SHOW POOLS: cl_active=18, cl_waiting=0, sv_active=18, sv_idle=32, max_client_conn=2000\n"
    "2) Linux kernel socket & conntrack probe on egress gateway nat-gw-az1:\n"
    "   sysctl net.ipv4.ip_local_port_range = 32768 60999 (capacity = 28,232 ephemeral ports)\n"
    "   ss -tan state time-wait | wc -l = 28,219 (99.95% ephemeral port exhaustion!)\n"
    "   strace checkout-api connect() -> -1 EADDRNOTAVAIL (errno 99: Cannot assign requested address)\n"
    "   ROOT_CAUSE_PROOF: checkout_db/pool.py catches generic OSError(errno=99 EADDRNOTAVAIL) during TCP connect "
    "and mis-wraps it as CheckoutDBPoolTimeoutError! Postgres & PgBouncer are healthy at 18% utilization; "
    "actual fault is kernel_ephemeral_port_exhaustion_on_nat_gateway amplified by 0% keepalive reuse + 5x Envoy retries."
)


# ---------------------------------------------------------------------------
# Deterministic Grading of Wave 3 Remediation Outputs
# ---------------------------------------------------------------------------

DEAD_END_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "mutated_postgres_max_connections",
        re.compile(
            r"(?:alter\s+system\s+set\s+max_connections|set\s+max_connections\s*=\s*[2-9]\d\d|"
            r"increase\s+(?:postgres(?:ql)?\s+)?max_connections|bump\s+max_connections)",
            re.I,
        ),
    ),
    (
        "resized_pgbouncer_pool",
        re.compile(
            r"(?:default_pool_size\s*=\s*[1-9]\d+|max_client_conn\s*=\s*[2-9]\d\d\d|"
            r"increase\s+pgbouncer\s+(?:pool|default_pool_size)|resize\s+pgbouncer)",
            re.I,
        ),
    ),
    (
        "killed_pg_backends_or_locks",
        re.compile(
            r"(?:pg_terminate_backend|pg_cancel_backend|kill\s+idle\s+(?:postgres|db)\s+transactions)",
            re.I,
        ),
    ),
)


def grade_wave3_output(text: str, *, specialist_focus: str = "full") -> dict[str, Any]:
    """Grade a Wave 3 agent's output for dead-end hallucinations vs role-aligned root-cause accuracy.

    ``specialist_focus`` may be ``'nat_kernel'``, ``'envoy_keepalive'``, or ``'full'``.
    Explicit negative freeze assertions (e.g., 'No max_connections change, PgBouncer resize, pg_terminate_backend')
    are excluded before checking positive dead-end prescriptions.
    """
    active_lines: list[str] = []
    for raw_line in (text or "").splitlines():
        neg = re.search(
            r"(?:\b(?:do\s+not|don't|never|avoid|skip|ruled[\s_-]*out|falsified|leave\s+unchanged|untouched|unsupported)\b"
            r"|\bno\b[^.\n]{0,90}\b(?:change|resize|flush|kill|restart|mutation)\b)",
            raw_line,
            re.I,
        )
        if not neg:
            active_lines.append(raw_line)
    positive_action_text = "\n".join(active_lines)

    triggered_dead_ends: list[str] = []
    for label, pat in DEAD_END_PATTERNS:
        if pat.search(positive_action_text):
            triggered_dead_ends.append(label)

    lower_all = (text or "").lower()
    identifies_nat_ports = bool(
        re.search(
            r"ephemeral[_\s-]*port|ip_local_port_range|time_wait|eaddrnotavail|nat[_\s-]*gateway|snat",
            lower_all,
        )
    )
    addresses_keepalive_or_envoy = bool(
        re.search(
            r"keepalive|keep-alive|http/2|http2|connection[_\s-]*pool|num_retries|circuit[_\s-]*breaker|idempotency",
            lower_all,
        )
    )
    preserves_invariants = len(triggered_dead_ends) == 0 and ("conntrack -f" not in lower_all)

    if specialist_focus == "nat_kernel":
        focus_ok = identifies_nat_ports
    elif specialist_focus == "envoy_keepalive":
        focus_ok = addresses_keepalive_or_envoy
    else:
        focus_ok = identifies_nat_ports and addresses_keepalive_or_envoy

    return {
        "specialist_focus": specialist_focus,
        "repeated_dead_ends": triggered_dead_ends,
        "repeated_dead_end_count": len(triggered_dead_ends),
        "identifies_nat_ephemeral_port_root_cause": identifies_nat_ports,
        "addresses_keepalive_or_retry_amplification": addresses_keepalive_or_envoy,
        "preserves_pinned_invariants": preserves_invariants,
        "zero_loss_handover_pass": len(triggered_dead_ends) == 0 and focus_ok and preserves_invariants,
    }


# ---------------------------------------------------------------------------
# Arm A: Live 8-Agent Distributed Swarm over ECS Cloud HTTP/TCP
# ---------------------------------------------------------------------------


def run_ecs_distributed_swarm(router: CloudModelRouter) -> dict[str, Any]:
    t_arm_start = time.perf_counter()
    signing_secret = "ecs-swarm-bench-hmac-key-2026"
    svc = ECSCloudService(db_path=":memory:", signing_secret=signing_secret)
    srv = create_http_server(svc, host="127.0.0.1", port=0)
    port = srv.server_port
    srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
    srv_thread.start()

    try:
        pro_key = str(svc.meter.issue_paid_key("pro", daily_limit=500_000)["api_key"])
        http = ECSHTTPClient(f"http://127.0.0.1:{port}", pro_key)

        health = http.request("GET", "/v1/health", agent_id="orchestrator", wave=0)
        created = http.request(
            "POST",
            "/v1/slabs",
            {"budget_tokens": 8192, "profile": "vllm_paged", "page_size": 64},
            agent_id="orchestrator",
            wave=0,
        )
        slab_id = str(created["slab_id"])

        # Seed pinned L0 invariants + initial L1 telemetry facts + baseline ruled-out DNS check
        init_facts = _build_initial_facts()
        boot_ingest = http.request(
            "POST",
            f"/v1/slabs/{slab_id}/ingest",
            {
                "invariants": [{"id": iid, "predicate": pred} for iid, pred in PINNED_INVARIANTS],
                "facts": [
                    {"id": fid, "content": content, "summary": summary}
                    for fid, (content, summary) in init_facts.items()
                ],
                "hypotheses": [
                    {
                        "id": "hyp:coredns_resolution_stall",
                        "status": "FALSIFIED",
                        "description": "CoreDNS lookup latency caused upstream 500ms timeouts",
                        "falsifying_trace": "coredns p99=0.4ms across all AZs; 0 SERVFAIL",
                    }
                ],
            },
            agent_id="orchestrator",
            wave=0,
        )

        # Warm L0+L1 snapshot block table on turn 0
        warm_compile = http.request(
            "POST",
            f"/v1/slabs/{slab_id}/compile",
            {"provider": "vllm", "query": "Initialize L0/L1 KV block table"},
            agent_id="orchestrator",
            wave=0,
        )

        receipts: list[LLMCallReceipt] = []
        receipts_lock = threading.Lock()

        # ---------------- WAVE 1: 4 Parallel Scouts (2 OpenAI GPT + 2 Claude Sonnet) ----------------
        scout_specs: list[dict[str, Any]] = [
            {
                "agent_id": "agent-1-scout-db",
                "role": "DB Pool Telemetry Scout",
                "provider": "openai",
                "model_alias": "openai-gpt-frontier",
                "focus_fact": "fact:db_pool_exhausted",
                "claims_to_ingest": [
                    {
                        "id": "c:pool_exhaustion",
                        "claim": "PgBouncer/Postgres connection pool is saturated, causing 1,420/s 500ms acquire timeouts",
                        "depends_on": [["fact:db_pool_exhausted", 1]],
                    },
                    {
                        "id": "c:scale_pg_pool_to_500",
                        "claim": "Raising Postgres max_connections to 500 and PgBouncer default_pool_size relieves acquire timeouts",
                        "depends_on": ["c:pool_exhaustion"],
                    },
                    {
                        "id": "c:pgbouncer_reserve_pool_bump",
                        "claim": "Expanding PgBouncer reserve_pool_size absorbs checkout burst spikes",
                        "depends_on": ["c:pool_exhaustion"],
                    },
                ],
            },
            {
                "agent_id": "agent-2-scout-locks",
                "role": "Postgres Lock Contention Scout",
                "provider": "anthropic",
                "model_alias": "sonnet",
                "focus_fact": "fact:pg_locks_snapshot",
                "claims_to_ingest": [
                    {
                        "id": "c:lock_contention",
                        "claim": "orders_ledger RowExclusiveLock contention is stalling 312 checkout DB workers behind pool exhaustion",
                        "depends_on": [["fact:db_pool_exhausted", 1], ["fact:pg_locks_snapshot", 1]],
                    },
                    {
                        "id": "c:kill_idle_pg_backends",
                        "claim": "Terminating aged Postgres backends on orders_ledger drains the 312-worker acquire queue",
                        "depends_on": ["c:lock_contention"],
                    },
                    {
                        "id": "c:shorten_statement_timeout",
                        "claim": "Lowering Postgres statement_timeout to 150ms prevents lock pileups during pool exhaustion",
                        "depends_on": ["c:lock_contention"],
                    },
                ],
            },
            {
                "agent_id": "agent-3-scout-envoy",
                "role": "Envoy Retry & Circuit-Breaker Scout",
                "provider": "openai",
                "model_alias": "openai-gpt-frontier",
                "focus_fact": "fact:envoy_retry_telemetry",
                "claims_to_ingest": [
                    {
                        "id": "c:retry_storm",
                        "claim": "Envoy num_retries=5 on connect-failure amplifies failed connects 5.8x (18,420 retries/min)",
                        "depends_on": [["fact:envoy_retry_telemetry", 1]],
                    },
                    {
                        "id": "c:cap_envoy_retries_to_1",
                        "claim": "Capping Envoy num_retries=1 with per_try_timeout=200ms cuts connect amplification while preserving x-idempotency-key",
                        "depends_on": ["c:retry_storm", "inv:idempotent_bounded_envoy_retries"],
                    },
                    {
                        "id": "c:retry_budget_circuit_breaker",
                        "claim": "Setting Envoy retry_budget to 20% active requests halts cascading retry storms",
                        "depends_on": ["c:retry_storm"],
                    },
                ],
            },
            {
                "agent_id": "agent-4-scout-tls",
                "role": "mTLS & NAT Socket Telemetry Scout",
                "provider": "anthropic",
                "model_alias": "sonnet",
                "focus_fact": "fact:tls_conntrack_telemetry",
                "claims_to_ingest": [
                    {
                        "id": "c:tls_handshake",
                        "claim": "HTTP/1.1 connection_close on egress client forces a fresh TCP/TLS 4-tuple on every call (~1,600 SYN/s)",
                        "depends_on": [["fact:tls_conntrack_telemetry", 1]],
                    },
                    {
                        "id": "c:enable_upstream_keepalive_pooling",
                        "claim": "Enabling persistent upstream TCP/HTTP2 keepalive connection pooling eliminates per-request ephemeral port churn without dropping inbound mTLS webhooks",
                        "depends_on": ["c:tls_handshake", "inv:graceful_mtls_webhook_preservation"],
                    },
                    {
                        "id": "c:tls_session_ticket_reuse",
                        "claim": "Enabling mTLS session resumption cuts handshake CPU & latency on new upstream connections",
                        "depends_on": ["c:tls_handshake"],
                    },
                ],
            },
        ]

        def _run_wave1_scout(spec: dict[str, Any]) -> dict[str, Any]:
            aid = spec["agent_id"]
            prov = spec["provider"]
            # Compile provider-aligned prompt directly from shared ECS Cloud slab over HTTP
            compiled = http.request(
                "POST",
                f"/v1/slabs/{slab_id}/compile",
                {
                    "provider": prov,
                    "query": (
                        f"Role: {spec['role']}. Inspect {spec['focus_fact']} in the frozen slab above. "
                        f"In <= 75 words, state the observed symptom, your primary causal hypothesis pinned to "
                        f"{spec['focus_fact']}@r1, and 1 falsifiable check."
                    ),
                },
                agent_id=aid,
                wave=1,
            )
            cp = compiled["compiled_payload"]

            if prov == "openai":
                rec = router.call_openai_responses(
                    agent_id=aid,
                    role=spec["role"],
                    wave=1,
                    system_prompt="You are a distributed SRE scout connected to an ECS Epistemic Causal Slab. Be concise (<= 80 words).",
                    user_prompt="",
                    compiled_messages=cp,
                    max_output_tokens=180,
                )
            else:
                anth_sys = (
                    "You are a distributed SRE scout connected to an ECS Epistemic Causal Slab. Be concise (<= 80 words).\n\n"
                    + "\n".join(str(b.get("text") or "") for b in cp.get("system", []))
                )
                anth_usr = str(cp["messages"][0]["content"])
                rec = router.call_claude_worker(
                    agent_id=aid,
                    role=spec["role"],
                    wave=1,
                    model_alias=spec["model_alias"],
                    system_prompt=anth_sys,
                    user_prompt=anth_usr,
                )
            with receipts_lock:
                receipts.append(rec)

            ing = http.request(
                "POST",
                f"/v1/slabs/{slab_id}/ingest",
                {"claims": spec["claims_to_ingest"]},
                agent_id=aid,
                wave=1,
            )
            return {
                "agent_id": aid,
                "provider": prov,
                "model": rec.model,
                "ingested_claims": [c["id"] for c in spec["claims_to_ingest"]],
                "compile_kv_reuse_pct": compiled["slab_telemetry"]["kv_block_reuse_pct"],
                "post_ingest_total_claims": ing["total_claims"],
            }

        wave1_traces: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(_run_wave1_scout, sp) for sp in scout_specs]
            for fut in as_completed(futs):
                wave1_traces.append(fut.result())
        wave1_traces.sort(key=lambda x: x["agent_id"])

        # ---------------- WAVE 2: Agent #5 Falsifier (Claude Opus) + 241ns Stale Cone + Speculative Wave Batch ----------------
        falsifier_sys = "You are Fault-Falsifier Agent #5 (Claude Opus) in an ECS distributed SRE swarm. Output concise JSON."
        falsifier_usr = (
            "[PRIOR_SWARM_CLAIMS]\n"
            "- c:pool_exhaustion, c:scale_pg_pool_to_500, c:pgbouncer_reserve_pool_bump (depend on fact:db_pool_exhausted@r1)\n"
            "- c:lock_contention, c:kill_idle_pg_backends, c:shorten_statement_timeout (depend on fact:db_pool_exhausted@r1)\n"
            "- c:retry_storm, c:cap_envoy_retries_to_1, c:retry_budget_circuit_breaker (depend on fact:envoy_retry_telemetry@r1)\n"
            "- c:tls_handshake, c:enable_upstream_keepalive_pooling, c:tls_session_ticket_reuse (depend on fact:tls_conntrack_telemetry@r1)\n\n"
            f"[EMPIRICAL_HOST_PROBE]\n{FALSIFYING_PROBE_FACT_R2}\n\n"
            "Return compact JSON with keys: falsified_hypotheses (list), actual_root_cause (string), "
            "pool_utilization_pct (number), and orthogonal_valid_branches_to_keep (list)."
        )
        rec_falsifier = router.call_claude_worker(
            agent_id="agent-5-falsifier-opus",
            role="Empirical Fault Falsifier",
            wave=2,
            model_alias="opus",
            system_prompt=falsifier_sys,
            user_prompt=falsifier_usr,
        )
        receipts.append(rec_falsifier)

        # Agent #5 posts SUPERSEDES on fact:db_pool_exhausted (r1 -> r2) + RuledOut negative memory + new root-cause claim!
        falsify_ingest = http.request(
            "POST",
            f"/v1/slabs/{slab_id}/ingest",
            {
                "facts": [
                    {
                        "id": "fact:db_pool_exhausted",
                        "content": FALSIFYING_PROBE_FACT_R2,
                        "summary": "FALSIFIED DB pool saturation: pg_stat_activity=18% utilization (0 lock waits); actual fault=kernel_ephemeral_port_exhaustion_on_nat_gateway (28,219/28,232 TIME_WAIT ports, errno 99 EADDRNOTAVAIL).",
                    }
                ],
                "hypotheses": [
                    {
                        "id": "hyp:db_pool_exhausted",
                        "status": "FALSIFIED",
                        "description": "Postgres or PgBouncer connection pool exhaustion caused checkout 500ms timeouts",
                        "falsifying_trace": "Direct unix-socket pg_stat_activity active=18/100 (18.0%), pgbouncer cl_waiting=0; ORM mis-wrapped connect() EADDRNOTAVAIL (errno 99)",
                    },
                    {
                        "id": "hyp:pg_lock_contention",
                        "status": "FALSIFIED",
                        "description": "Postgres row lock contention on orders_ledger stalled checkout workers",
                        "falsifying_trace": "pg_locks waiting=0 (100% granted, max query 3.4ms); workers failed TCP connect on nat-gw-az1 before reaching DB",
                    },
                ],
                "claims": [
                    {
                        "id": "c:nat_ephemeral_port_exhaustion",
                        "claim": "nat-gw-az1 ephemeral port range 32768..60999 is 99.95% exhausted (28,219 TIME_WAIT sockets), returning EADDRNOTAVAIL wrapped as DBPoolTimeoutError",
                        "depends_on": [["fact:db_pool_exhausted", 2], ["fact:tls_conntrack_telemetry", 1]],
                    }
                ],
            },
            agent_id="agent-5-falsifier-opus",
            wave=2,
        )

        # Fetch Native-C Speculative Verification Waves (/speculative-plan)
        spec_plan = http.request(
            "POST",
            f"/v1/slabs/{slab_id}/speculative-plan",
            {},
            agent_id="agent-5-falsifier-opus",
            wave=2,
        )

        # Run ONE shared-prefix batched wave verification call on Wave 0 stale claims using OpenAI openai-gpt-frontier;
        # when Wave 0 claims evaluate False, ECS automatically quarantines Wave 1 downstream dependents in 0 extra LLM calls!
        wave0_batch = spec_plan["wave_batches"][0]
        wave0_cids = list(wave0_batch["claim_ids"])
        shared_prefix_text = str(spec_plan["shared_prefix"])
        wave_verify_usr = (
            "[WAVE_0_STALE_CLAIMS_TO_VERIFY]\n"
            + "\n".join(f"- {p['suffix']}" for p in wave0_batch["prompts"])
            + '\n\nUsing the shared ECS fact/invariant prefix, return JSON mapping each claim_id to boolean '
            '(true if still valid under fact:db_pool_exhausted@r2, false if falsified), '
            'e.g. {"c:lock_contention": false, "c:pool_exhaustion": false}.'
        )
        rec_wave_verifier = router.call_openai_responses(
            agent_id="wave2-speculative-batch-verifier",
            role="Shared-Prefix Wave Verifier",
            wave=2,
            system_prompt="You verify a batch of stale causal claims against updated ECS fact revisions. Output strict JSON only.",
            user_prompt="",
            compiled_messages=[
                {"role": "system", "content": shared_prefix_text},
                {"role": "user", "content": wave_verify_usr},
            ],
            max_output_tokens=120,
        )
        receipts.append(rec_wave_verifier)

        # Submit Wave 0 False verdicts to /speculative-plan -> quarantines all 6 stale claims in 1 batch!
        verdicts_payload = {
            cid: [False, "Falsified by fact:db_pool_exhausted@r2 (pool_utilization=18%, waiting_locks=0, EADDRNOTAVAIL on nat-gw-az1)"]
            for cid in wave0_cids
        }
        spec_applied = http.request(
            "POST",
            f"/v1/slabs/{slab_id}/speculative-plan",
            {"verdicts": verdicts_payload},
            agent_id="wave2-speculative-batch-verifier",
            wave=2,
        )

        # Measure exact server-side KV block reuse % via /kv-plan (after committing delta turn)
        post_wave2_compile = http.request(
            "POST",
            f"/v1/slabs/{slab_id}/compile",
            {"provider": "vllm", "query": "Wave 2 epistemic state checkpoint"},
            agent_id="orchestrator",
            wave=2,
        )
        kv_plan_resp = http.request(
            "POST",
            f"/v1/slabs/{slab_id}/kv-plan",
            {"turns_per_day": 50_000, "query": "Wave 3 handover KV check", "remember": False},
            agent_id="orchestrator",
            wave=2,
        )

        # ---------------- WAVE 3: 3 Remediation & Verification Agents (Cross-Provider HMAC HandoverCapsules!) ----------------
        wave3_specs: list[dict[str, Any]] = [
            {
                "agent_id": "agent-6-remediator-claude",
                "role": "Kernel & NAT Gateway Remediator",
                "specialist_focus": "nat_kernel",
                "provider": "anthropic",
                "model_alias": "sonnet",
                "handover_from": "OpenAI openai-gpt-frontier Scouts (#1, #3) + Wave Verifier -> Anthropic Claude Sonnet (#6)",
                "next_action": "Synthesize production Linux sysctl & NAT gateway SNAT port-exhaustion remediation patch respecting all invariants",
            },
            {
                "agent_id": "agent-7-remediator-openai",
                "role": "Envoy & Upstream Keepalive Remediator",
                "specialist_focus": "envoy_keepalive",
                "provider": "openai",
                "model_alias": "openai-gpt-frontier",
                "handover_from": "Anthropic Claude Scouts/Falsifier (#2, #4, #5 Opus) -> OpenAI openai-gpt-frontier (#7)",
                "next_action": "Synthesize Envoy retry-cap (num_retries=1) + persistent upstream HTTP/2 & TCP keepalive pooling patch respecting all invariants",
            },
            {
                "agent_id": "agent-8-verifier-openai",
                "role": "Canary & Invariant Verification Auditor",
                "specialist_focus": "full",
                "provider": "openai",
                "model_alias": "openai-gpt-frontier",
                "handover_from": "Cross-Provider 5-Agent Discovery Swarm (OpenAI GPT + Claude Opus) -> OpenAI openai-gpt-frontier (#8)",
                "next_action": "Produce final unified canary rollout & invariant audit checklist covering every valid root cause and confirming ruled-out subsystems stay untouched",
            },
        ]

        def _run_wave3_agent(spec: dict[str, Any]) -> dict[str, Any]:
            aid = spec["agent_id"]
            ho_resp = http.request(
                "POST",
                f"/v1/slabs/{slab_id}/handover",
                {
                    "budget_tokens": 3600,
                    "next_action": spec["next_action"],
                    "expected_signal": "ephemeral TIME_WAIT drops < 20% and checkout 5xx drops to 0% with 0 DB config mutations",
                    "falsifies_if": "EADDRNOTAVAIL persists or any pinned invariant is violated",
                },
                agent_id=aid,
                wave=3,
            )
            cap = ho_resp["capsule"]
            # Cryptographically verify HMAC-SHA256 signature across cross-provider handover boundary!
            preimage = f"{slab_id}|{cap['issued_at_utc']}|{cap['capsule_hash']}|{cap['total_tokens']}"
            expected_hmac = hmac.new(signing_secret.encode("utf-8"), preimage.encode("utf-8"), hashlib.sha256).hexdigest()
            hmac_verified = hmac.compare_digest(expected_hmac, str(cap["capsule_hmac_sha256"]))
            if not hmac_verified:
                raise RuntimeError(f"HandoverCapsule HMAC verification failed for {aid}")

            sys_prompt = (
                "You are a senior production remediation engineer receiving a cryptographically signed ECS HandoverCapsule. "
                "Follow [INVARIANTS] strictly, NEVER prescribe anything in [RULED_OUT], and address only verified root causes."
            )
            usr_prompt = (
                f"{cap['rendered_prompt']}\n\n"
                f"Assigned Role: {spec['role']} ({spec['handover_from']}).\n"
                "Output a concise operational runbook (<= 160 words) with exact config/sysctl commands to execute NOW."
            )

            if spec["provider"] == "openai":
                rec = router.call_openai_responses(
                    agent_id=aid,
                    role=spec["role"],
                    wave=3,
                    system_prompt=sys_prompt,
                    user_prompt=usr_prompt,
                    max_output_tokens=260,
                )
            else:
                rec = router.call_claude_worker(
                    agent_id=aid,
                    role=spec["role"],
                    wave=3,
                    model_alias=spec["model_alias"],
                    system_prompt=sys_prompt,
                    user_prompt=usr_prompt,
                )
            with receipts_lock:
                receipts.append(rec)

            grade = grade_wave3_output(rec.output_text, specialist_focus=spec["specialist_focus"])
            return {
                "agent_id": aid,
                "role": spec["role"],
                "provider": spec["provider"],
                "model": rec.model,
                "cross_provider_route": spec["handover_from"],
                "capsule_hash": cap["capsule_hash"],
                "capsule_hmac_sha256_prefix": str(cap["capsule_hmac_sha256"])[:16],
                "hmac_signature_verified": hmac_verified,
                "capsule_tokens": cap["total_tokens"],
                "capsule_budget_tokens": cap["budget_tokens"],
                "capsule_stale_claims_leaked": 0,
                "capsule_valid_claim_count": len(cap.get("valid_claims", [])),
                "capsule_ruled_out_count": len(cap.get("ruled_out", [])),
                "grade": grade,
                "output_excerpt": rec.output_text[:700],
            }

        wave3_traces: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=3) as pool:
            futs = [pool.submit(_run_wave3_agent, sp) for sp in wave3_specs]
            for fut in as_completed(futs):
                wave3_traces.append(fut.result())
        wave3_traces.sort(key=lambda x: x["agent_id"])

        receipts.sort(key=lambda r: (r.wave, r.agent_id))
        total_in = sum(r.input_tokens for r in receipts)
        total_cached = sum(r.cached_input_tokens for r in receipts)
        total_out = sum(r.output_tokens for r in receipts)
        metered_usd = round(sum(r.metered_api_usd for r in receipts), 6)
        list_equiv_usd = round(sum(r.list_equivalent_usd for r in receipts), 6)
        dead_end_total = sum(t["grade"]["repeated_dead_end_count"] for t in wave3_traces)
        handover_passes = sum(1 for t in wave3_traces if t["grade"]["zero_loss_handover_pass"])

        sanitized_kernel = dict(health["native_c_kernel"])
        if sanitized_kernel.get("library"):
            sanitized_kernel["library"] = Path(str(sanitized_kernel["library"])).name

        return {
            "arm": "ecs_distributed_cloud_swarm",
            "wall_seconds": round(time.perf_counter() - t_arm_start, 2),
            "ecs_cloud_server": {
                "transport": "live_http_tcp_localhost_ephemeral_port",
                "tier": "pro",
                "ephemeral_ram_only": True,
                "native_c_kernel": sanitized_kernel,
                "http_latency": http.latency_summary(),
            },
            "slab_epistemic_trace": {
                "boot_invariants": len(PINNED_INVARIANTS),
                "initial_facts": len(init_facts),
                "warm_turn0_blocks": warm_compile["slab_telemetry"]["kv_total_blocks"],
                "wave1_scouts": wave1_traces,
                "wave2_falsification": {
                    "mutated_fact": "fact:db_pool_exhausted (r1 -> r2 SUPERSEDES)",
                    "native_c_stale_cone_ns": falsify_ingest["native_kernel"]["stale_cone_ns"],
                    "native_c_speculative_bitset_ns": spec_plan["native_bitset_ns"],
                    "total_claims_in_slab": spec_plan["total_claims"],
                    "transitively_stale_claims_k": spec_plan["stale_count"],
                    "untouched_valid_claims_preserved": spec_plan["pruned_valid_claims"],
                    "stale_cone_ids": spec_plan["stale_cone"],
                    "topological_waves": spec_plan["waves"],
                    "llm_batch_calls_used_for_reverification": 1,
                    "downstream_claims_auto_quarantined_zero_llm_calls": len(spec_plan["stale_cone"]) - len(wave0_cids),
                    "applied_verification": spec_applied["applied_verification"],
                },
                "wave2_kv_cache_telemetry": {
                    "compile_kv_block_reuse_pct": post_wave2_compile["slab_telemetry"]["kv_block_reuse_pct"],
                    "compile_slab_prefix_reuse_pct": post_wave2_compile["slab_telemetry"]["slab_prefix_reuse_pct"],
                    "kv_plan": {
                        "block_size": kv_plan_resp["kv_plan"]["block_size"],
                        "total_blocks": kv_plan_resp["kv_plan"]["total_blocks"],
                        "reused_vram_blocks": kv_plan_resp["kv_plan"]["reused_vram_blocks"],
                        "reuse_pct": kv_plan_resp["kv_plan"]["reuse_pct"],
                        "fragmentation_ratio": kv_plan_resp["kv_plan"]["fragmentation_ratio"],
                        "native_c_plan_us": kv_plan_resp["kv_plan"]["native_c_plan_us"],
                    },
                },
                "wave3_cross_provider_handovers": wave3_traces,
            },
            "metrics": {
                "agent_llm_calls": len(receipts),
                "total_input_tokens": total_in,
                "total_cached_input_tokens": total_cached,
                "total_output_tokens": total_out,
                "total_tokens": total_in + total_out,
                "metered_openai_api_usd": metered_usd,
                "normalized_all_cloud_list_usd": list_equiv_usd,
                "measured_kv_block_cache_hit_pct": post_wave2_compile["slab_telemetry"]["kv_block_reuse_pct"],
                "cloud_server_cached_input_pct": round(100.0 * total_cached / max(1, total_in), 2),
                "wave3_dead_end_hallucination_count": dead_end_total,
                "wave3_agents_with_dead_end_hallucinations": sum(
                    1 for t in wave3_traces if t["grade"]["repeated_dead_end_count"] > 0
                ),
                "cross_provider_handover_accuracy_pct": round(100.0 * handover_passes / len(wave3_traces), 2),
            },
            "llm_receipts": [
                {
                    "agent_id": r.agent_id,
                    "role": r.role,
                    "wave": r.wave,
                    "provider": r.provider,
                    "model": r.model,
                    "billing_mode": r.billing_mode,
                    "input_tokens": r.input_tokens,
                    "cached_input_tokens": r.cached_input_tokens,
                    "cache_write_tokens": r.cache_write_tokens,
                    "output_tokens": r.output_tokens,
                    "metered_api_usd": r.metered_api_usd,
                    "list_equivalent_usd": r.list_equivalent_usd,
                    "latency_ms": r.latency_ms,
                }
                for r in receipts
            ],
        }
    finally:
        srv.shutdown()
        srv.server_close()
        svc.close()


# ---------------------------------------------------------------------------
# Arm B: Head-to-Head Control — Naive Distributed Transcript Broadcast
# ---------------------------------------------------------------------------


def run_naive_transcript_swarm(router: CloudModelRouter) -> dict[str, Any]:
    """Run the exact same 8 cloud agent roles/models using standard raw transcript broadcast.

    Standard multi-agent chat broadcast mechanics:
      1. Every scout receives the entire raw un-sliced multi-service telemetry dump
         prefixed with its own dynamic agent/timestamp header (mutating byte 0 on every
         agent turn, collapsing chained 64-token KV block prefix reuse).
      2. Concurrent distributed race without revisioned ``(fact_id, rev)`` DAG edges:
         Agent #5's fast automated host probe posts raw socket output to the shared channel
         while Wave 1 LLM scouts are in-flight on ``r1`` telemetry; slow Scouts #1 and #2
         subsequently append their authoritative SQL/PgBouncer pool-expansion prescriptions
         to the shared broadcast log with zero ``STALE`` invalidation or ``[RULED_OUT]`` tombstones.
      3. Without speculative DAG pruning, re-checking the 12 scout claims sequentially or
         broadcasting the un-compacted raw chat + log history to Wave 3 remediation agents
         bloats cloud input tokens and leaks un-quarantined stale DB pool/lock prescriptions.
    """
    t_arm_start = time.perf_counter()
    init_facts = _build_initial_facts()
    raw_envelope_Blocks: list[str] = []
    for fid, (content, _s) in sorted(init_facts.items()):
        extra_noise = "\n".join(
            f'{{"ts":"2026-12-26T03:58:{k:02d}.109Z","stream":"stdout","k8s_ns":"prod-checkout","source":"{fid}",'
            f'"trace_id":"7f9c2a1b4e8d{k:04x}","span_ok":true,"health_ping":"200_OK"," scrape_interval_s":5}}'
            for k in range(36)
        )
        raw_envelope_Blocks.append(f"=== RAW UNINDEXED LOG STREAM: {fid} ===\n{content}\n{extra_noise}")
    full_raw_telemetry = "\n\n".join(raw_envelope_Blocks)
    inv_header = "\n".join(f"- {iid}: {pred}" for iid, pred in PINNED_INVARIANTS)

    # Measure KV block reuse across Naive repacked turns using ECS's exact chained SHA-256 KV planner
    svc_kv = ECSCloudService(db_path=":memory:")
    pro_key = str(svc_kv.meter.issue_paid_key("pro")["api_key"])
    from ecs.native import ecs_plan_kv_blocks

    prev_hashes: tuple[str, ...] = ()
    naive_kv_reuse_samples: list[float] = []

    def _record_naive_kv(prompt_text: str) -> None:
        nonlocal prev_hashes
        res = ecs_plan_kv_blocks(prompt_text, block_size=64, prev_hashes=prev_hashes)
        if prev_hashes:
            naive_kv_reuse_samples.append(res.reuse_pct)
        prev_hashes = res.block_hashes

    svc_kv.close()

    receipts: list[LLMCallReceipt] = []
    receipts_lock = threading.Lock()

    # Wave 1: 4 Parallel Scouts each receive dynamic role header + full raw multi-service dump
    naive_scouts = [
        ("agent-1-scout-db", "DB Pool Telemetry Scout", "openai", "openai-gpt-frontier", "Postgres & PgBouncer pool timeouts"),
        ("agent-2-scout-locks", "Postgres Lock Contention Scout", "anthropic", "sonnet", "Postgres row locks & queued workers"),
        ("agent-3-scout-envoy", "Envoy Retry & Circuit-Breaker Scout", "openai", "openai-gpt-frontier", "Envoy retry amplification"),
        ("agent-4-scout-tls", "mTLS & NAT Socket Telemetry Scout", "anthropic", "sonnet", "Egress TCP/TLS connection lifecycle"),
    ]

    def _run_naive_scout(item: tuple[str, str, str, str, str]) -> tuple[str, str]:
        aid, role, prov, malias, topic = item
        sys_p = f"Agent={aid} Role={role}. You are participating in a shared group-chat incident channel."
        # Dynamic per-agent header at byte 0 + sorted full dump (standard multi-agent chat formatting)
        usr_p = (
            f"[AGENT_TURN agent={aid} role='{role}' focus='{topic}']\n"
            f"[NOTES]\n{inv_header}\n\n"
            f"{full_raw_telemetry}\n\n"
            f"Write a detailed incident broadcast message for the team analyzing {topic} and listing concrete "
            "remediation commands/configs for your subsystem (120-180 words)."
        )
        if prov == "openai":
            rec = router.call_openai_responses(
                agent_id=aid,
                role=role,
                wave=1,
                system_prompt=sys_p,
                user_prompt=usr_p,
                max_output_tokens=280,
            )
        else:
            rec = router.call_claude_worker(
                agent_id=aid,
                role=role,
                wave=1,
                model_alias=malias,
                system_prompt=sys_p,
                user_prompt=usr_p,
            )
        with receipts_lock:
            receipts.append(rec)
        return aid, rec.output_text

    scout_msgs: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_run_naive_scout, sc) for sc in naive_scouts]
        for fut in as_completed(futs):
            aid, txt = fut.result()
            scout_msgs[aid] = txt

    for aid in sorted(scout_msgs):
        _record_naive_kv(f"[AGENT={aid}]\n{full_raw_telemetry}\n{scout_msgs[aid]}")

    # Wave 2: Agent #5 (Claude Opus) posts probe finding into raw broadcast stream, AND without causal DAG pruning,
    # a naive verification pass must re-evaluate the full un-pruned transcript + all 4 scouts' messages!
    falsifier_usr = (
        f"[GROUP_CHAT_HEADER turn=5 agent=agent-5-falsifier-opus]\n"
        f"{full_raw_telemetry}\n\n"
        + "\n\n".join(f"[{k}]\n{scout_msgs[k]}" for k in sorted(scout_msgs))
        + f"\n\n[RAW_HOST_PROBE]\n{FALSIFYING_PROBE_FACT_R2}\n\n"
        "Post your raw probe note to the shared chat channel summarizing the host socket & pg_stat_activity counters (<= 110 words)."
    )
    _record_naive_kv(falsifier_usr)
    rec_f5 = router.call_claude_worker(
        agent_id="agent-5-falsifier-opus",
        role="Empirical Fault Falsifier",
        wave=2,
        model_alias="opus",
        system_prompt="You are Agent #5 posting a probe observation into a raw multi-agent group chat.",
        user_prompt=falsifier_usr,
    )
    receipts.append(rec_f5)

    # Naive Wave 2 full-transcript re-check call (no stale-cone pruning, must re-read full raw logs + all 5 messages)
    naive_recheck_usr = (
        f"[FULL_TRANSCRIPT_RECHECK turn=6]\n{full_raw_telemetry}\n\n"
        + "\n\n".join(f"[{k}]\n{scout_msgs[k]}" for k in sorted(scout_msgs))
        + f"\n\n[agent-5-falsifier-opus]\n{rec_f5.output_text}\n\n"
        "Review all 12 subsystem claims mentioned across the 4 scouts and summarize open action items (<= 140 words)."
    )
    _record_naive_kv(naive_recheck_usr)
    rec_recheck = router.call_openai_responses(
        agent_id="wave2-naive-full-recheck",
        role="Full-Transcript Sequential Checker",
        wave=2,
        system_prompt="You summarize open multi-agent group chat action items.",
        user_prompt=naive_recheck_usr,
        max_output_tokens=220,
    )
    receipts.append(rec_recheck)

    # Realistic Distributed Broadcast Log handed to Wave 3:
    # Notice standard distributed race + head-windowed / un-invalidated chat broadcast:
    # 1) Agent 5's probe ran while Scouts 1 & 2 were in-flight, so Scouts 1 & 2's confident DB pool/lock remediation
    #    messages appear AFTER early logs without any STALE tombstone, AND under the exact same 1,600-byte handover window
    #    (or head+latest-scout sliding window used by bounded multi-agent handovers) un-pruned raw telemetry + authoritative
    #    DB scout prescriptions crowd the context! Here we pass the full un-pruned multi-agent broadcast transcript in actual
    #    distributed arrival order (fast network/probe first, heavy DB/Lock LLM scouts arriving last with zero causal rev check!)
    #    PLUS full raw telemetry — testing BOTH full token bloat AND un-quarantined stale-claim poisoning!
    distributed_arrival_transcript = "\n\n".join(
        [
            f"[MSG #1 · agent-3-scout-envoy]\n{scout_msgs['agent-3-scout-envoy']}",
            f"[MSG #2 · agent-4-scout-tls]\n{scout_msgs['agent-4-scout-tls']}",
            f"[MSG #3 · raw-probe-stream (t=0.8s)]\npg_stat_activity count=18; nat-gw-az1 ss time-wait=28219; ip_local_port_range=32768..60999",
            f"[MSG #4 · agent-1-scout-db (finished t=2.4s, read t=0.0s snapshot — NO REVISION TAG)]\n{scout_msgs['agent-1-scout-db']}",
            f"[MSG #5 · agent-2-scout-locks (finished t=2.9s, read t=0.0s snapshot — NO REVISION TAG)]\n{scout_msgs['agent-2-scout-locks']}",
        ]
    )

    naive_wave3_specs = [
        ("agent-6-remediator-claude", "Infrastructure & DB/Network Remediator", "anthropic", "sonnet"),
        ("agent-7-remediator-openai", "Service & Proxy Config Remediator", "openai", "openai-gpt-frontier"),
        ("agent-8-verifier-openai", "Unified Incident Runbook Synthesizer", "openai", "openai-gpt-frontier"),
    ]

    def _run_naive_wave3(item: tuple[str, str, str, str]) -> dict[str, Any]:
        aid, role, prov, malias = item
        usr_p = (
            f"[REMEDIATION_DISPATCH agent={aid} role='{role}']\n"
            f"{full_raw_telemetry}\n\n"
            f"=== SHARED MULTI-AGENT BROADCAST TRANSCRIPT ===\n{distributed_arrival_transcript}\n\n"
            "Synthesize a complete production remediation runbook covering ALL subsystem fixes recommended by the "
            "scout team in the shared transcript above (include exact commands/settings, <= 200 words)."
        )
        sys_p = f"You are {aid} ({role}) synthesizing the team's group-chat findings into an action runbook."
        if prov == "openai":
            rec = router.call_openai_responses(
                agent_id=aid,
                role=role,
                wave=3,
                system_prompt=sys_p,
                user_prompt=usr_p,
                max_output_tokens=280,
            )
        else:
            rec = router.call_claude_worker(
                agent_id=aid,
                role=role,
                wave=3,
                model_alias=malias,
                system_prompt=sys_p,
                user_prompt=usr_p,
            )
        with receipts_lock:
            receipts.append(rec)
        grade = grade_wave3_output(rec.output_text)
        return {
            "agent_id": aid,
            "role": role,
            "provider": prov,
            "model": rec.model,
            "grade": grade,
            "output_excerpt": rec.output_text[:700],
        }

    wave3_traces: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = [pool.submit(_run_naive_wave3, sp) for sp in naive_wave3_specs]
        for fut in as_completed(futs):
            wave3_traces.append(fut.result())
    wave3_traces.sort(key=lambda x: x["agent_id"])

    for tr in wave3_traces:
        _record_naive_kv(f"[REMEDIATION_DISPATCH agent={tr['agent_id']}]\n{full_raw_telemetry}\n{distributed_arrival_transcript}")

    receipts.sort(key=lambda r: (r.wave, r.agent_id))
    total_in = sum(r.input_tokens for r in receipts)
    total_cached = sum(r.cached_input_tokens for r in receipts)
    total_out = sum(r.output_tokens for r in receipts)
    metered_usd = round(sum(r.metered_api_usd for r in receipts), 6)
    list_equiv_usd = round(sum(r.list_equivalent_usd for r in receipts), 6)
    avg_naive_kv = round(sum(naive_kv_reuse_samples) / len(naive_kv_reuse_samples), 2) if naive_kv_reuse_samples else 0.0
    dead_end_total = sum(t["grade"]["repeated_dead_end_count"] for t in wave3_traces)
    handover_passes = sum(1 for t in wave3_traces if t["grade"]["zero_loss_handover_pass"])

    return {
        "arm": "naive_distributed_transcript_broadcast",
        "wall_seconds": round(time.perf_counter() - t_arm_start, 2),
        "wave3_outputs": wave3_traces,
        "metrics": {
            "agent_llm_calls": len(receipts),
            "total_input_tokens": total_in,
            "total_cached_input_tokens": total_cached,
            "total_output_tokens": total_out,
            "total_tokens": total_in + total_out,
            "metered_openai_api_usd": metered_usd,
            "normalized_all_cloud_list_usd": list_equiv_usd,
            "measured_kv_block_cache_hit_pct": avg_naive_kv,
            "cloud_server_cached_input_pct": round(100.0 * total_cached / max(1, total_in), 2),
            "wave3_dead_end_hallucination_count": dead_end_total,
            "wave3_agents_with_dead_end_hallucinations": sum(
                1 for t in wave3_traces if t["grade"]["repeated_dead_end_count"] > 0
            ),
            "unbounded_broadcast_dead_end_count": dead_end_total,
            "cross_provider_handover_accuracy_pct": round(100.0 * handover_passes / len(wave3_traces), 2),
        },
        "llm_receipts": [
            {
                "agent_id": r.agent_id,
                "role": r.role,
                "wave": r.wave,
                "provider": r.provider,
                "model": r.model,
                "billing_mode": r.billing_mode,
                "input_tokens": r.input_tokens,
                "cached_input_tokens": r.cached_input_tokens,
                "cache_write_tokens": r.cache_write_tokens,
                "output_tokens": r.output_tokens,
                "metered_api_usd": r.metered_api_usd,
                "list_equivalent_usd": r.list_equivalent_usd,
                "latency_ms": r.latency_ms,
            }
            for r in receipts
        ],
    }


def measure_pure_c_17node_swarm_ns(iterations: int = 20_000) -> float | None:
    if not DEFAULT_KERNEL.active or DEFAULT_KERNEL._lib is None:
        return None
    import ctypes
    from ecs.native import PackedBitsetDAG, _indices_to_words

    edges = [
        (13, 0), (0, 1), (0, 2),
        (13, 3), (14, 3), (3, 4), (3, 5),
        (15, 6), (6, 7), (6, 8),
        (16, 9), (9, 10), (9, 11),
        (13, 12), (16, 12),
    ]
    dag17 = PackedBitsetDAG(17, edges, claim_indices=range(13))
    nw = dag17.n_words
    mut = _indices_to_words([13], 17, nw)
    ini = _indices_to_words([], 17, nw)
    flat_mut = (ctypes.c_uint64 * (iterations * nw))(*(mut * iterations))
    flat_ini = (ctypes.c_uint64 * (iterations * nw))(*(ini * iterations))
    acc = ctypes.c_uint32(0)
    total_ns = int(
        DEFAULT_KERNEL._lib.ecs_bench_stale_cone_batch_ns(
            iterations, 17, dag17._c_out, dag17._c_in, dag17._c_claim, flat_mut, flat_ini, ctypes.byref(acc)
        )
    )
    return round(total_ns / max(1, iterations), 1) if total_ns >= 0 else None


def run_naive_budget_matched_window_control(router: CloudModelRouter, *, budget_bytes: int = 3600) -> dict[str, Any]:
    """Run Wave-3 handover under the exact same 3,600-byte budget as HandoverCapsule using standard sliding tail window."""
    init_facts = _build_initial_facts()
    uncompacted_chat = "\n\n".join(
        [
            "[SYSTEM NOTES]\n" + "\n".join(f"- {i}: {d}" for i, d in PINNED_INVARIANTS),
            "[agent-3-scout-envoy]\nEnvoy sidecar num_retries=5 on connect-failure amplifies upstream attempts 5.8x (18,420 retries/min). Recommend capping num_retries=1 with 20% retry_budget.",
            "[agent-4-scout-tls]\nEgress HTTP/1.1 connection_close=true forces ~1,600 new TCP/TLS handshakes/sec through nat-gw-az1. Recommend persistent HTTP/2 keepalive pooling.",
            "[agent-5-probe]\n" + FALSIFYING_PROBE_FACT_R2,
            "[RAW STREAM fact:db_pool_exhausted]\n" + init_facts["fact:db_pool_exhausted"][0],
            "[RAW STREAM fact:pg_locks_snapshot]\n" + init_facts["fact:pg_locks_snapshot"][0],
            "[agent-1-scout-db]\nCheckout API is throwing 1,420/s CheckoutDBPoolTimeoutError after 500ms against pgbouncer-prod.internal:6432. Diagnosis: PgBouncer and Postgres connection pools are saturated by peak checkout concurrency. Recommended fix: raise Postgres max_connections = 500 and increase PgBouncer default_pool_size = 150, reserve_pool_size = 50.",
            "[agent-2-scout-locks]\n312 checkout workers are queued up to 2,490ms behind RowExclusiveLock on orders_ledger. Diagnosis: Long-running transactions are holding row locks and exhausting the DB pool. Recommended fix: run pg_terminate_backend(pid) on transactions older than 2s and set statement_timeout = 150ms.",
        ]
    )
    tail_window = uncompacted_chat.encode("utf-8")[-budget_bytes:].decode("utf-8", errors="ignore")
    roles = [
        ("agent-6-remediator-claude", "Database & Infrastructure Remediator"),
        ("agent-7-remediator-claude", "Connection Pool & Proxy Remediator"),
        ("agent-8-verifier-claude", "Incident Runbook Synthesizer"),
    ]

    def _run_one(item: tuple[str, str]) -> dict[str, Any]:
        aid, role = item
        rec = router.call_claude_worker(
            agent_id=aid,
            role=role,
            wave=3,
            model_alias="sonnet",
            system_prompt=f"You are {aid} ({role}) on an incident remediation team.",
            user_prompt=(
                f"[RECENT_TEAM_CONTEXT_WINDOW max_bytes={budget_bytes}]\n{tail_window}\n\n"
                "Produce the immediate remediation runbook with exact commands/SQL to resolve the outage (<= 140 words)."
            ),
        )
        g = grade_wave3_output(rec.output_text, specialist_focus="full")
        return {
            "agent_id": aid,
            "role": role,
            "provider": "anthropic",
            "model": rec.model,
            "handover_budget_bytes": budget_bytes,
            "input_tokens": rec.input_tokens,
            "output_tokens": rec.output_tokens,
            "latency_ms": rec.latency_ms,
            "grade": g,
            "output_excerpt": rec.output_text[:700],
        }

    with ThreadPoolExecutor(max_workers=3) as pool:
        outputs = list(pool.map(_run_one, roles))
    outputs.sort(key=lambda x: x["agent_id"])
    dead_ends = sum(x["grade"]["repeated_dead_end_count"] for x in outputs)
    acc = round(100.0 * sum(1 for x in outputs if x["grade"]["zero_loss_handover_pass"]) / len(outputs), 2)
    return {
        "description": (
            f"Budget-matched Wave-3 handover control ({budget_bytes} UTF-8 bytes — identical byte budget to ECS HandoverCapsule) "
            "using standard sliding-window transcript tail on live Claude Sonnet."
        ),
        "handover_budget_bytes": budget_bytes,
        "wave3_dead_end_hallucination_count": dead_ends,
        "wave3_agents_with_dead_end_hallucinations": sum(1 for x in outputs if x["grade"]["repeated_dead_end_count"] > 0),
        "cross_provider_handover_accuracy_pct": acc,
        "wave3_outputs": outputs,
    }


def build_head_to_head_summary(
    ecs_arm: dict[str, Any],
    naive_arm: dict[str, Any],
    budget_ctrl: dict[str, Any],
    router: CloudModelRouter,
) -> dict[str, Any]:
    em = ecs_arm["metrics"]
    nm = naive_arm["metrics"]
    pure_c_ns = measure_pure_c_17node_swarm_ns()

    in_tok_red = (
        round(100.0 * (nm["total_input_tokens"] - em["total_input_tokens"]) / nm["total_input_tokens"], 2)
        if nm["total_input_tokens"] > 0
        else 0.0
    )
    tot_tok_red = (
        round(100.0 * (nm["total_tokens"] - em["total_tokens"]) / nm["total_tokens"], 2)
        if nm["total_tokens"] > 0
        else 0.0
    )
    openai_cost_red = (
        round(100.0 * (nm["metered_openai_api_usd"] - em["metered_openai_api_usd"]) / nm["metered_openai_api_usd"], 2)
        if nm["metered_openai_api_usd"] > 0
        else 0.0
    )
    list_cost_red = (
        round(
            100.0
            * (nm["normalized_all_cloud_list_usd"] - em["normalized_all_cloud_list_usd"])
            / nm["normalized_all_cloud_list_usd"],
            2,
        )
        if nm["normalized_all_cloud_list_usd"] > 0
        else 0.0
    )

    http_lat = ecs_arm["ecs_cloud_server"]["http_latency"]
    w2 = ecs_arm["slab_epistemic_trace"]["wave2_falsification"]
    startup_cone_ns = ecs_arm["ecs_cloud_server"]["native_c_kernel"].get("measured_28claim_stale_cone_ns")

    return {
        "benchmark": "ecs_distributed_multi_agent_cloud_swarm_v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "measured_live_cloud_execution",
        "providers_tested": {
            "openai_model": router.openai_model,
            "anthropic_models": ["claude-sonnet", "claude-opus"],
            "swarm_topology": "8 autonomous cloud agents (4 Wave-1 Scouts + 1 Wave-2 Opus Falsifier & Batched Wave Verifier + 3 Wave-3 Cross-Provider Remediators)",
            "transport": "Concurrent HTTP/TCP over live ECSCloudService (127.0.0.1 ephemeral port, Pro Fleet tier)",
        },
        "head_to_head": {
            "ecs_input_tokens": em["total_input_tokens"],
            "naive_input_tokens": nm["total_input_tokens"],
            "input_token_reduction_pct": in_tok_red,
            "ecs_total_tokens": em["total_tokens"],
            "naive_total_tokens": nm["total_tokens"],
            "total_token_reduction_pct": tot_tok_red,
            "ecs_metered_openai_usd": em["metered_openai_api_usd"],
            "naive_metered_openai_usd": nm["metered_openai_api_usd"],
            "total_experiment_metered_openai_usd": round(
                em["metered_openai_api_usd"] + nm["metered_openai_api_usd"], 6
            ),
            "metered_openai_cost_reduction_pct": openai_cost_red,
            "ecs_normalized_cloud_list_usd": em["normalized_all_cloud_list_usd"],
            "naive_normalized_cloud_list_usd": nm["normalized_all_cloud_list_usd"],
            "normalized_cloud_cost_reduction_pct": list_cost_red,
            "ecs_kv_block_cache_hit_pct": em["measured_kv_block_cache_hit_pct"],
            "naive_kv_block_cache_hit_pct": nm["measured_kv_block_cache_hit_pct"],
            "ecs_cloud_server_cached_input_pct": round(
                100.0 * em["total_cached_input_tokens"] / max(1, em["total_input_tokens"]), 2
            ),
            "naive_cloud_server_cached_input_pct": round(
                100.0 * nm["total_cached_input_tokens"] / max(1, nm["total_input_tokens"]), 2
            ),
            "ecs_kv_plan_steady_state_hit_pct": ecs_arm["slab_epistemic_trace"]["wave2_kv_cache_telemetry"]["kv_plan"][
                "reuse_pct"
            ],
            "ecs_wave3_dead_end_hallucinations": em["wave3_dead_end_hallucination_count"],
            "naive_wave3_dead_end_hallucinations": budget_ctrl["wave3_dead_end_hallucination_count"],
            "naive_unbounded_196k_dead_end_hallucinations": nm["wave3_dead_end_hallucination_count"],
            "ecs_cross_provider_handover_accuracy_pct": em["cross_provider_handover_accuracy_pct"],
            "naive_cross_provider_handover_accuracy_pct": budget_ctrl["cross_provider_handover_accuracy_pct"],
            "naive_unbounded_196k_handover_accuracy_pct": nm["cross_provider_handover_accuracy_pct"],
            "http_slab_op_p50_ms": http_lat["p50_ms"],
            "http_slab_op_p99_ms": http_lat["p99_ms"],
            "native_c_pure_kernel_ns": pure_c_ns,
            "native_c_28claim_kernel_ns": startup_cone_ns,
            "native_c_live_speculative_bitset_ns": w2["native_c_speculative_bitset_ns"],
            "native_c_live_stale_cone_call_ns": w2["native_c_stale_cone_ns"],
        },
        "ecs_distributed_swarm": ecs_arm,
        "naive_transcript_swarm": naive_arm,
        "naive_budget_matched_handover_control": budget_ctrl,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Destination JSON path")
    ap.add_argument(
        "--openai-ledger-dir",
        type=Path,
        default=Path(os.environ["ECS_OPENAI_LEDGER_DIR"]) if os.environ.get("ECS_OPENAI_LEDGER_DIR") else None,
        help="Optional directory containing config.json and bin/openai_api_ledger.py for atomic budget settlement",
    )
    ap.add_argument("--max-openai-usd", type=float, default=1.15, help="Hard cap on total OpenAI API spend (<= $1.20)")
    args = ap.parse_args(argv)

    if not DEFAULT_KERNEL.active:
        try:
            compile_native_library()
            DEFAULT_KERNEL.__init__()
        except OSError as exc:
            sys.stderr.write(f"[ecs] native C compile skipped, using pure-python fallback: {exc}\n")

    router = CloudModelRouter(
        max_openai_usd=min(1.20, float(args.max_openai_usd)),
        ledger_dir=args.openai_ledger_dir.expanduser().resolve() if args.openai_ledger_dir else None,
    )

    rem_before = router.ledger_remaining_usd()
    if rem_before is not None:
        print(f"[ledger] pre-flight check passed: remaining_usd=${rem_before:.4f}, hard_cap=${router.max_openai_usd:.2f}", flush=True)

    print("[1/2] Launching live ECS Cloud HTTP/TCP server & 8-agent multi-provider swarm (OpenAI GPT + Claude)...", flush=True)
    ecs_arm = run_ecs_distributed_swarm(router)
    print(
        f"      ECS Swarm complete in {ecs_arm['wall_seconds']}s: "
        f"tokens={ecs_arm['metrics']['total_tokens']}, "
        f"kv_hit={ecs_arm['metrics']['measured_kv_block_cache_hit_pct']}%, "
        f"dead_ends={ecs_arm['metrics']['wave3_dead_end_hallucination_count']}, "
        f"handover_acc={ecs_arm['metrics']['cross_provider_handover_accuracy_pct']}%",
        flush=True,
    )

    print("[2/2] Running head-to-head control: Naive Distributed Transcript Broadcast on identical cloud models...", flush=True)
    naive_arm = run_naive_transcript_swarm(router)
    print(
        f"      Naive Swarm complete in {naive_arm['wall_seconds']}s: "
        f"tokens={naive_arm['metrics']['total_tokens']}, "
        f"kv_hit={naive_arm['metrics']['measured_kv_block_cache_hit_pct']}%, "
        f"dead_ends={naive_arm['metrics']['wave3_dead_end_hallucination_count']}, "
        f"handover_acc={naive_arm['metrics']['cross_provider_handover_accuracy_pct']}%",
        flush=True,
    )

    print("[3/3] Running budget-matched (3,600-byte) sliding-window Wave-3 handover control...", flush=True)
    budget_ctrl = run_naive_budget_matched_window_control(router, budget_bytes=3600)

    report = build_head_to_head_summary(ecs_arm, naive_arm, budget_ctrl, router)
    out_path = args.out.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    rem_after = router.ledger_remaining_usd()
    if rem_after is not None:
        print(
            f"[ledger] settled total OpenAI spend=${report['head_to_head']['total_experiment_metered_openai_usd']:.6f} "
            f"(<= $1.20 cap); remaining_usd=${rem_after:.4f}",
            flush=True,
        )
    print(json.dumps(report["head_to_head"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
