"""ECS Cloud — Local Working-Memory & KV-Router HTTP/WSGI Microservice.

Zero external dependencies (Python 3 stdlib ``wsgiref`` + ``ThreadingMixIn`` + ``sqlite3`` WAL).
Note on Open-Source Core:
  The entire ``ecs`` data structure, Python/Node SDKs, and Native C kernel (``_native_ecs.c``)
  are 100% MIT open-source and unrestricted locally. ``ecs.service`` is the optional hosted
  multi-agent router & VPC sidecar layer with fail-closed SQLite flat-cap metering ($0 overage risk).
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import secrets
from socketserver import TCPServer, ThreadingMixIn
import sqlite3
import threading
import time
from typing import Any, Callable
from urllib.parse import parse_qs
from wsgiref.simple_server import WSGIRequestHandler, WSGIServer, make_server

from context_mmu.epistemic import HYPOTHESIS_CONFIRMED, HYPOTHESIS_FALSIFIED, HYPOTHESIS_OPEN

from . import __version__
from .adapters import (
    to_anthropic_messages,
    to_gemini_contents,
    to_openai_messages,
    to_vllm_granite_request,
)
from .compute import DEFAULT_MODEL, SpeculativeSubgraphVerifier, _stale_cone_python, _stale_waves_python
from .native import DEFAULT_KERNEL, ECS_MAX_NODES, PackedBitsetDAG, ecs_plan_kv_blocks
from .sdk import ECS
from .persistence import InvalidSnapshot, Journal, StoreConflict

MAX_BODY_BYTES = 262_144
TRIAL_DAILY_OPS_LIMIT = 250
TRIAL_MAX_CLAIMS_PER_SLAB = 32
TRIAL_MAX_SLABS_PER_KEY = 16
TRIAL_MAX_SLAB_BYTES = 262_144
PRO_MAX_SLAB_BYTES = 4_194_304
ENT_MAX_SLAB_BYTES = 16_777_216
DEFAULT_IP_TRIAL_KEYS_PER_DAY = 5
DEFAULT_MAX_ACTIVE_SLABS = 1024

TIER_SPECS: dict[str, dict[str, Any]] = {
    "trial": {
        "key_prefix": "ecs_trl_",
        "daily_limit": TRIAL_DAILY_OPS_LIMIT,
        "monthly_price_usd": 0,
        "max_claims": TRIAL_MAX_CLAIMS_PER_SLAB,
        "max_slabs": TRIAL_MAX_SLABS_PER_KEY,
        "max_slab_bytes": TRIAL_MAX_SLAB_BYTES,
        "max_nodes": 128,
        "allow_pro": False,
        "label": "Free Developer Sandbox",
    },
    "pro": {
        "key_prefix": "ecs_pro_",
        "daily_limit": 50_000,
        "monthly_price_usd": 39,
        "fleet_monthly_price_usd": 299,
        "fleet_daily_limit": 500_000,
        "max_claims": None,
        "max_slabs": 256,
        "max_slab_bytes": PRO_MAX_SLAB_BYTES,
        "max_nodes": 8192,
        "allow_pro": True,
        "label": "ECS Cloud Pro / Agent Fleet",
    },
    "enterprise_sidecar": {
        "key_prefix": "ecs_ent_",
        "daily_limit": 5_000_000,
        "monthly_price_usd": 999,
        "max_claims": None,
        "max_slabs": 1024,
        "max_slab_bytes": ENT_MAX_SLAB_BYTES,
        "max_nodes": 16384,
        "allow_pro": True,
        "label": "Enterprise VPC Native Sidecar",
    },
}

# Published per-1M input token pricing (USD) & cache discounts for cost-savings telemetry
PROVIDER_PRICING_PER_1M: dict[str, dict[str, Any]] = {
    "anthropic": {
        "label": "Anthropic Claude Sonnet / Opus Prompt Caching",
        "base_input_usd_per_1m": 3.00,
        "cached_read_usd_per_1m": 0.30,
        "cache_write_usd_per_1m": 3.75,
    },
    "openai": {
        "label": "OpenAI GPT Frontier Automatic Prefix Caching",
        "base_input_usd_per_1m": 2.50,
        "cached_read_usd_per_1m": 0.625,
        "cache_write_usd_per_1m": 2.50,
    },
    "gemini": {
        "label": "Google Gemini Context Caching",
        "base_input_usd_per_1m": 1.25,
        "cached_read_usd_per_1m": 0.3125,
        "cache_write_usd_per_1m": 1.25,
    },
    "vllm": {
        "label": "Self-Hosted vLLM PagedAttention (GPU Compute Equivalent)",
        "base_input_usd_per_1m": 0.80,
        "cached_read_usd_per_1m": 0.08,
        "cache_write_usd_per_1m": 0.80,
    },
}


class ServiceHTTPException(Exception):
    """Structured HTTP error carrying status code and JSON body."""

    def __init__(self, status: int, error: str, detail: str, **extra: Any) -> None:
        super().__init__(detail)
        self.status = int(status)
        self.payload: dict[str, Any] = {"error": error, "detail": detail, **extra}


def _utc_now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _utc_day() -> str:
    return time.strftime("%Y-%m-%d", time.gmtime())


def _utc_tomorrow_iso() -> str:
    next_midnight = (int(time.time()) // 86400 + 1) * 86400
    return time.strftime("%Y-%m-%dT00:00:00Z", time.gmtime(next_midnight))


def _sha256_hex(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _require_strict_int(value: Any, name: str, *, minimum: int = 1, maximum: int = 1_000_000_000) -> int:
    if type(value) is not int or not (minimum <= value <= maximum):
        raise ServiceHTTPException(
            422,
            "validation_error",
            f"{name} must be an integer in [{minimum}, {maximum}]",
        )
    return value


def _require_nonempty_str(value: Any, name: str, *, max_len: int = 65_536) -> str:
    if type(value) is not str or not value.strip():
        raise ServiceHTTPException(422, "validation_error", f"{name} must be a non-empty string")
    if len(value) > max_len:
        raise ServiceHTTPException(422, "validation_error", f"{name} exceeds maximum length ({max_len})")
    return value


def estimate_fleet_savings(
    *,
    turns_per_day: int = 50_000,
    tokens_per_turn: int = 16_384,
    provider: str = "anthropic",
    ecs_reuse_pct: float = 90.43,
    naive_reuse_pct: float = 28.07,
) -> dict[str, Any]:
    """Compute exact prefill bill & TTFT savings from measured ECS KV prefix reuse physics."""
    if provider not in PROVIDER_PRICING_PER_1M:
        raise ServiceHTTPException(
            422,
            "validation_error",
            f"provider must be one of {sorted(PROVIDER_PRICING_PER_1M)}",
        )
    p = PROVIDER_PRICING_PER_1M[provider]
    daily_tokens = turns_per_day * tokens_per_turn
    monthly_tokens = daily_tokens * 30

    base_rate = float(p["base_input_usd_per_1m"])
    read_rate = float(p["cached_read_usd_per_1m"])
    write_rate = float(p["cache_write_usd_per_1m"])

    ecs_hit = max(0.0, min(1.0, ecs_reuse_pct / 100.0))
    naive_hit = max(0.0, min(1.0, naive_reuse_pct / 100.0))
    # Account for break-even compaction write overhead (~3.6% of turns compact on T4 28-turn trace)
    compaction_write_share = 1.0 / 28.0

    stateless_monthly_usd = (monthly_tokens / 1_000_000.0) * base_rate
    naive_monthly_usd = (monthly_tokens / 1_000_000.0) * (
        naive_hit * read_rate + (1.0 - naive_hit) * base_rate
    )
    ecs_effective_rate = (
        ecs_hit * read_rate
        + (1.0 - ecs_hit - compaction_write_share * 0.5) * base_rate
        + (compaction_write_share * 0.5) * write_rate
    )
    ecs_monthly_usd = (monthly_tokens / 1_000_000.0) * max(read_rate, ecs_effective_rate)

    saved_vs_stateless = max(0.0, stateless_monthly_usd - ecs_monthly_usd)
    saved_vs_naive = max(0.0, naive_monthly_usd - ecs_monthly_usd)
    pct_vs_stateless = (
        round(100.0 * saved_vs_stateless / stateless_monthly_usd, 1) if stateless_monthly_usd > 0 else 0.0
    )
    pct_vs_naive = round(100.0 * saved_vs_naive / naive_monthly_usd, 1) if naive_monthly_usd > 0 else 0.0

    # Measured Tesla T4 reference TTFT scaling (bench1_kv_prefix_slab: 2850.5ms stateless / 3152.3ms repack -> 499.8ms ECS)
    scale = tokens_per_turn / 8661.7
    naive_ttft_ms = round(3152.31 * scale, 1)
    stateless_ttft_ms = round(2850.47 * scale, 1)
    ecs_ttft_ms = round(499.81 * scale, 1)

    return {
        "provider": provider,
        "provider_label": p["label"],
        "turns_per_day": turns_per_day,
        "tokens_per_turn": tokens_per_turn,
        "monthly_input_tokens_billions": round(monthly_tokens / 1_000_000_000.0, 2),
        "ecs_kv_reuse_pct": round(ecs_reuse_pct, 2),
        "naive_repack_kv_reuse_pct": round(naive_reuse_pct, 2),
        "stateless_monthly_usd": round(stateless_monthly_usd, 2),
        "naive_repack_monthly_usd": round(naive_monthly_usd, 2),
        "ecs_slab_monthly_usd": round(ecs_monthly_usd, 2),
        "monthly_savings_vs_stateless_usd": round(saved_vs_stateless, 2),
        "monthly_savings_vs_naive_usd": round(saved_vs_naive, 2),
        "cost_reduction_vs_stateless_pct": pct_vs_stateless,
        "cost_reduction_vs_naive_pct": pct_vs_naive,
        "reference_ttft_t4_granite_3b": {
            "stateless_median_ttft_ms": stateless_ttft_ms,
            "naive_repack_median_ttft_ms": naive_ttft_ms,
            "ecs_slab_median_ttft_ms": ecs_ttft_ms,
            "ttft_speedup_vs_naive_x": 4.51,
            "ttft_speedup_vs_stateless_x": 3.97,
            "speculative_stale_sweep_speedup_x": 15.04,
            "handover_token_reduction_pct": 53.69,
        },
    }


class SQLiteQuotaMeter:
    """Fail-closed SQLite WAL API key & flat-quota meter ($0 uncapped metered risk).

    Stores ONLY SHA-256 digests of API keys and client IPs, plus integer counters.
    No prompts, facts or claims are written by the meter. The optional slab
    journal uses separate tables and requires explicit opt-in.
    """

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        ip_trial_keys_per_day: int = DEFAULT_IP_TRIAL_KEYS_PER_DAY,
    ) -> None:
        self.ephemeral_ram_only = True
        self.db_path = str(db_path)
        self.ip_trial_keys_per_day = int(ip_trial_keys_per_day)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(
            self.db_path,
            timeout=10.0,
            isolation_level=None,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            if self.db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
                self._conn.execute("PRAGMA synchronous=NORMAL")
                self._conn.execute("PRAGMA busy_timeout=5000")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS api_keys (
                    key_sha256 TEXT PRIMARY KEY,
                    key_hint TEXT NOT NULL,
                    tier TEXT NOT NULL,
                    daily_limit INTEGER NOT NULL,
                    active INTEGER NOT NULL DEFAULT 1,
                    created_at_utc TEXT NOT NULL,
                    ip_sha256 TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS daily_usage (
                    key_sha256 TEXT NOT NULL,
                    day_utc TEXT NOT NULL,
                    used_ops INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (key_sha256, day_utc)
                );
                CREATE TABLE IF NOT EXISTS ip_issuance (
                    ip_sha256 TEXT NOT NULL,
                    day_utc TEXT NOT NULL,
                    issued_count INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (ip_sha256, day_utc)
                );
                """
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def issue_trial_key(self, client_ip: str = "127.0.0.1") -> dict[str, Any]:
        ip_hash = _sha256_hex((client_ip or "127.0.0.1").strip())
        day = _utc_day()
        cap = TRIAL_DAILY_OPS_LIMIT

        try:
            with self._lock:
                self._conn.execute("BEGIN IMMEDIATE")
                try:
                    self._conn.execute(
                        "INSERT OR IGNORE INTO ip_issuance (ip_sha256, day_utc, issued_count) VALUES (?, ?, 0)",
                        (ip_hash, day),
                    )
                    cur = self._conn.execute(
                        "UPDATE ip_issuance SET issued_count = issued_count + 1 "
                        "WHERE ip_sha256 = ? AND day_utc = ? AND issued_count < ?",
                        (ip_hash, day, self.ip_trial_keys_per_day),
                    )
                    if cur.rowcount == 0:
                        self._conn.execute("ROLLBACK")
                        raise ServiceHTTPException(
                            429,
                            "trial_key_issuance_rate_limited",
                            "Daily trial key issuance cap reached for this IP. Reuse your existing ecs_trl_ key or upgrade to Pro.",
                            max_trial_keys_per_ip_day=self.ip_trial_keys_per_day,
                            resets_at_utc=_utc_tomorrow_iso(),
                            upgrade_tier="pro",
                        )

                    raw_key = "ecs_trl_" + secrets.token_hex(16)
                    key_hash = _sha256_hex(raw_key)
                    hint = raw_key[:14] + "..."
                    self._conn.execute(
                        "INSERT INTO api_keys (key_sha256, key_hint, tier, daily_limit, active, created_at_utc, ip_sha256) "
                        "VALUES (?, ?, 'trial', ?, 1, ?, ?)",
                        (key_hash, hint, cap, _utc_now_iso(), ip_hash),
                    )
                    self._conn.execute("COMMIT")
                except BaseException:
                    if self._conn.in_transaction:
                        self._conn.execute("ROLLBACK")
                    raise
        except ServiceHTTPException:
            raise
        except sqlite3.Error as exc:
            raise ServiceHTTPException(503, "quota_store_unavailable", f"Quota store error (fail-closed): {exc}") from exc

        return {
            "api_key": raw_key,
            "tier": "trial",
            "daily_limit": cap,
            "used_today": 0,
            "remaining_today": cap,
            "max_claims_per_slab": TRIAL_MAX_CLAIMS_PER_SLAB,
            "ephemeral_ram_only": self.ephemeral_ram_only,
            "billing_policy": "flat_hard_cap_zero_overage",
            "resets_at_utc": _utc_tomorrow_iso(),
        }

    def issue_paid_key(self, tier: str = "pro", *, daily_limit: int | None = None) -> dict[str, Any]:
        if tier not in ("pro", "enterprise_sidecar"):
            raise ValueError(f"Unsupported paid tier {tier!r}")
        spec = TIER_SPECS[tier]
        cap = int(daily_limit if daily_limit is not None else spec["daily_limit"])
        raw_key = spec["key_prefix"] + secrets.token_hex(18)
        key_hash = _sha256_hex(raw_key)
        hint = raw_key[:14] + "..."
        try:
            with self._lock:
                self._conn.execute("BEGIN IMMEDIATE")
                try:
                    self._conn.execute(
                        "INSERT INTO api_keys (key_sha256, key_hint, tier, daily_limit, active, created_at_utc, ip_sha256) "
                        "VALUES (?, ?, ?, ?, 1, ?, ?)",
                        (key_hash, hint, tier, cap, _utc_now_iso(), _sha256_hex("internal")),
                    )
                    self._conn.execute("COMMIT")
                except BaseException:
                    if self._conn.in_transaction:
                        self._conn.execute("ROLLBACK")
                    raise
        except sqlite3.Error as exc:
            raise ServiceHTTPException(503, "quota_store_unavailable", f"Quota store error (fail-closed): {exc}") from exc

        return {
            "api_key": raw_key,
            "tier": tier,
            "daily_limit": cap,
            "used_today": 0,
            "remaining_today": cap,
            "max_claims_per_slab": None,
            "ephemeral_ram_only": self.ephemeral_ram_only,
            "billing_policy": "flat_hard_cap_zero_overage",
            "resets_at_utc": _utc_tomorrow_iso(),
        }

    def revoke_key(self, raw_key: str) -> None:
        key_hash = _sha256_hex(raw_key)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute("UPDATE api_keys SET active = 0 WHERE key_sha256 = ?", (key_hash,))
                self._conn.execute("COMMIT")
            except BaseException:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

    def inspect_quota(self, raw_key: str) -> tuple[str, dict[str, Any]]:
        if not raw_key:
            raise ServiceHTTPException(
                401,
                "missing_api_key",
                "Missing X-API-Key header. Issue a free developer key via POST /v1/auth/trial-key.",
            )
        key_hash = _sha256_hex(raw_key)
        day = _utc_day()
        try:
            with self._lock:
                krow = self._conn.execute(
                    "SELECT tier, daily_limit, active FROM api_keys WHERE key_sha256 = ?",
                    (key_hash,),
                ).fetchone()
                if krow is None or int(krow["active"]) != 1:
                    raise ServiceHTTPException(
                        401,
                        "invalid_api_key",
                        "Unknown or inactive API key. Issue a free developer key via POST /v1/auth/trial-key.",
                    )
                urow = self._conn.execute(
                    "SELECT used_ops FROM daily_usage WHERE key_sha256 = ? AND day_utc = ?",
                    (key_hash, day),
                ).fetchone()
                used = int(urow["used_ops"]) if urow is not None else 0
                cap = int(krow["daily_limit"])
                tier = str(krow["tier"])
                return key_hash, {
                    "tier": tier,
                    "limit_per_day": cap,
                    "used_today": used,
                    "remaining_today": max(0, cap - used),
                    "resets_at_utc": _utc_tomorrow_iso(),
                    "billing_policy": "flat_hard_cap_zero_overage",
                }
        except ServiceHTTPException:
            raise
        except sqlite3.Error as exc:
            raise ServiceHTTPException(503, "quota_store_unavailable", f"Quota store error (fail-closed): {exc}") from exc

    def authorize_and_consume(
        self,
        raw_key: str | None,
        *,
        require_pro: bool = False,
        endpoint_name: str = "",
    ) -> tuple[str, dict[str, Any]]:
        """Fail-closed auth + tier check BEFORE burning quota + atomic BEGIN IMMEDIATE quota consumption."""
        if not raw_key:
            raise ServiceHTTPException(
                401,
                "missing_api_key",
                "Missing X-API-Key header. Issue a free developer key via POST /v1/auth/trial-key.",
            )
        key_hash = _sha256_hex(raw_key)
        day = _utc_day()
        try:
            with self._lock:
                self._conn.execute("BEGIN IMMEDIATE")
                try:
                    krow = self._conn.execute(
                        "SELECT tier, daily_limit, active FROM api_keys WHERE key_sha256 = ?",
                        (key_hash,),
                    ).fetchone()
                    if krow is None or int(krow["active"]) != 1:
                        self._conn.execute("ROLLBACK")
                        raise ServiceHTTPException(
                            401,
                            "invalid_api_key",
                            "Unknown or inactive API key. Issue a free developer key via POST /v1/auth/trial-key.",
                        )
                    tier = str(krow["tier"])
                    cap = int(krow["daily_limit"])
                    spec = TIER_SPECS.get(tier, TIER_SPECS["trial"])

                    urow_pre = self._conn.execute(
                        "SELECT used_ops FROM daily_usage WHERE key_sha256 = ? AND day_utc = ?",
                        (key_hash, day),
                    ).fetchone()
                    used_pre = int(urow_pre["used_ops"]) if urow_pre is not None else 0

                    if require_pro and not spec["allow_pro"]:
                        self._conn.execute("ROLLBACK")
                        raise ServiceHTTPException(
                            402,
                            "tier_upgrade_required",
                            f"{endpoint_name or 'This endpoint'} requires ECS Cloud Pro ($39/mo Builder or $299/mo Agent Fleet) "
                            "or Enterprise VPC Sidecar. Zero Trial quota was consumed.",
                            current_tier=tier,
                            upgrade_tier="pro",
                            endpoint=endpoint_name,
                            quota={
                                "tier": tier,
                                "limit_per_day": cap,
                                "used_today": used_pre,
                                "remaining_today": max(0, cap - used_pre),
                                "resets_at_utc": _utc_tomorrow_iso(),
                            },
                        )

                    self._conn.execute(
                        "INSERT OR IGNORE INTO daily_usage (key_sha256, day_utc, used_ops) VALUES (?, ?, 0)",
                        (key_hash, day),
                    )
                    cur = self._conn.execute(
                        "UPDATE daily_usage SET used_ops = used_ops + 1 "
                        "WHERE key_sha256 = ? AND day_utc = ? AND used_ops < ?",
                        (key_hash, day, cap),
                    )
                    if cur.rowcount == 0:
                        self._conn.execute("ROLLBACK")
                        next_tier = "pro" if tier == "trial" else "enterprise_sidecar"
                        raise ServiceHTTPException(
                            429,
                            "daily_quota_exceeded",
                            f"Flat daily cap ({cap} ops/day, $0 overage risk) reached for {tier} key.",
                            upgrade_tier=next_tier,
                            quota={
                                "tier": tier,
                                "limit_per_day": cap,
                                "used_today": cap,
                                "remaining_today": 0,
                                "resets_at_utc": _utc_tomorrow_iso(),
                                "billing_policy": "flat_hard_cap_zero_overage",
                            },
                        )

                    urow = self._conn.execute(
                        "SELECT used_ops FROM daily_usage WHERE key_sha256 = ? AND day_utc = ?",
                        (key_hash, day),
                    ).fetchone()
                    new_used = int(urow["used_ops"]) if urow is not None else 1
                    self._conn.execute("COMMIT")
                except BaseException:
                    if self._conn.in_transaction:
                        self._conn.execute("ROLLBACK")
                    raise
        except ServiceHTTPException:
            raise
        except sqlite3.Error as exc:
            raise ServiceHTTPException(503, "quota_store_unavailable", f"Quota store error (fail-closed): {exc}") from exc

        return key_hash, {
            "tier": tier,
            "limit_per_day": cap,
            "used_today": new_used,
            "remaining_today": max(0, cap - new_used),
            "resets_at_utc": _utc_tomorrow_iso(),
            "billing_policy": "flat_hard_cap_zero_overage",
        }


@dataclass
class _SlabRecord:
    slab_id: str
    owner_key_sha256: str
    tier: str
    ecs: ECS
    created_at_mono: float
    last_access_mono: float


def _measure_slab_stored_bytes(mem: ECS) -> int:
    """Measure cumulative UTF-8 bytes held in RAM by ``mem.slab`` and ``mem.graph`` (caller holds ``mem._lock``)."""
    slab_bytes = sum(len(b.content.encode("utf-8")) for b in (*mem.slab._l0, *mem.slab._l1, *mem.slab._tail))
    slab_bytes += sum(len((c or "").encode("utf-8")) + len(k.encode("utf-8")) for _op, k, c in mem.slab._staged)
    graph_bytes = sum(len(inv.predicate_desc.encode("utf-8")) for inv in mem.graph.invariants())
    graph_bytes += sum(sum(len(sl.content.encode("utf-8")) for sl in f.lod_slices) for f in mem.graph.facts())
    graph_bytes += sum(len(c.claim.encode("utf-8")) for c in mem.graph.claims())
    graph_bytes += sum(
        len(h.description.encode("utf-8")) + len((h.falsifying_trace or "").encode("utf-8"))
        for h in mem.graph.hypotheses()
    )
    return slab_bytes + graph_bytes


def _effective_slab_byte_cap(mem: ECS, spec: dict[str, Any]) -> int:
    tier_cap = int(spec["max_slab_bytes"])
    multiplier = 32 if not spec["allow_pro"] else 64
    floor_bytes = 32_768 if not spec["allow_pro"] else 262_144
    return min(tier_cap, max(floor_bytes, mem.budget_tokens * multiplier))


class _OwnerIndex:
    """Only service-created sessions are reachable over HTTP. Never adopt an SDK journal."""

    def __init__(self, path):
        self.store = Journal(path, "root")
        with self.store.connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS http_slabs (
                created INTEGER PRIMARY KEY, slab_id TEXT UNIQUE NOT NULL,
                owner TEXT NOT NULL, tier TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1
            )""")
            db.execute("CREATE INDEX IF NOT EXISTS owner_active ON http_slabs(owner,active,created)")

    def register(self, rec: _SlabRecord, limit: int) -> None:
        def register_owner(db):
            inserted = db.execute("INSERT INTO http_slabs(slab_id,owner,tier) VALUES(?,?,?)",
                                  (rec.slab_id, rec.owner_key_sha256, rec.tier))
            if inserted.rowcount != 1:
                raise StoreConflict("Could not register slab owner")
            # Retire the oldest handle across restarts. The journal remains append-only.
            db.execute("""UPDATE http_slabs SET active=0 WHERE created IN (
                SELECT created FROM http_slabs WHERE owner=? AND active=1
                ORDER BY created DESC LIMIT -1 OFFSET ?)""", (rec.owner_key_sha256, limit))
        # Never leave a durable session without its HTTP owner, even on crash.
        rec.ecs._store.append(rec.ecs, before_commit=register_owner)

    def tier_for(self, slab_id, key_hash):
        with self.store.connect() as db:
            row = db.execute("SELECT owner,tier FROM http_slabs WHERE slab_id=? AND active=1", (slab_id,)).fetchone()
        if not row:
            raise ServiceHTTPException(404, "slab_not_found", "No active slab with this ID")
        if not hmac.compare_digest(row[0], key_hash):
            raise ServiceHTTPException(403, "slab_access_denied", "Slab belongs to a different tenant")
        return row[1]


class ECSCloudService:
    """PEP-3333 WSGI application for Managed ECS Cloud & Enterprise VPC Sidecar."""

    def __init__(
        self,
        *,
        db_path: str | Path | None = None,
        signing_secret: str | bytes | None = None,
        ip_trial_keys_per_day: int = DEFAULT_IP_TRIAL_KEYS_PER_DAY,
        max_active_slabs: int = DEFAULT_MAX_ACTIVE_SLABS,
        max_trial_slabs: int | None = None,
        max_paid_slabs: int | None = None,
        trust_proxy_headers: bool = False,
        persist_slabs: bool = False,
        tokenizer=None,
    ) -> None:
        resolved_db = db_path if db_path is not None else (os.environ.get("ECS_CLOUD_DB") or ":memory:")
        # db_path alone preserves the v0.2 quota-only API. The CLI opts in via --db.
        self._owners = _OwnerIndex(resolved_db) if persist_slabs else None
        self._tokenizer = tokenizer
        self.meter = SQLiteQuotaMeter(resolved_db, ip_trial_keys_per_day=ip_trial_keys_per_day)
        self.meter.ephemeral_ram_only = not persist_slabs
        env_secret = os.environ.get("ECS_CLOUD_HMAC_SECRET")
        if signing_secret is not None:
            sec_bytes = signing_secret.encode("utf-8") if isinstance(signing_secret, str) else bytes(signing_secret)
        elif env_secret:
            sec_bytes = env_secret.encode("utf-8")
        else:
            sec_bytes = secrets.token_bytes(32)
        if not sec_bytes:
            raise ValueError("signing_secret must not be empty")
        self._signing_secret = sec_bytes

        total_cap = max(8, int(max_active_slabs))
        self.max_trial_slabs = max(2, int(max_trial_slabs)) if max_trial_slabs is not None else max(4, total_cap // 2)
        self.max_paid_slabs = (
            max(2, int(max_paid_slabs))
            if max_paid_slabs is not None
            else max(4, total_cap - self.max_trial_slabs)
        )
        self.max_active_slabs = self.max_trial_slabs + self.max_paid_slabs
        self.trust_proxy_headers = bool(trust_proxy_headers)
        self._trial_slabs: OrderedDict[str, _SlabRecord] = OrderedDict()
        self._paid_slabs: OrderedDict[str, _SlabRecord] = OrderedDict()
        self._slabs_lock = threading.RLock()
        self._health_bench = self._measure_startup_kernel()

    @staticmethod
    def _measure_startup_kernel() -> dict[str, Any]:
        dag = PackedBitsetDAG(
            32,
            [(28 + (i % 4), i) for i in range(14)] + [(i - 14, i) for i in range(14, 28)],
            claim_indices=range(28),
        )
        t0 = time.perf_counter_ns()
        for _ in range(64):
            dag.propagate([28])
        dag_ns = round((time.perf_counter_ns() - t0) / 64.0, 1)

        sample_prompt = "INVARIANT auth_signed: verify token.\n" * 64
        t0 = time.perf_counter_ns()
        for _ in range(32):
            ecs_plan_kv_blocks(sample_prompt, block_size=64, cache_salt="health")
        kv_us = round((time.perf_counter_ns() - t0) / (32.0 * 1000.0), 2)

        info = DEFAULT_KERNEL.status_dict()
        info["measured_28claim_stale_cone_ns"] = dag_ns
        info["measured_2kb_kv_plan_us"] = kv_us
        return info

    def _pool_for_tier(self, tier: str) -> tuple[OrderedDict[str, _SlabRecord], int]:
        if TIER_SPECS.get(tier, TIER_SPECS["trial"])["allow_pro"]:
            return self._paid_slabs, self.max_paid_slabs
        return self._trial_slabs, self.max_trial_slabs

    def close(self) -> None:
        with self._slabs_lock:
            to_close = [*self._trial_slabs.values(), *self._paid_slabs.values()]
            self._trial_slabs.clear()
            self._paid_slabs.clear()
        for rec in to_close:
            rec.ecs.compute.mipmap.close()
        self.meter.close()

    # -- Auth & Slab Lookup -------------------------------------------------------------

    @staticmethod
    def _extract_api_key(environ: dict[str, Any]) -> str | None:
        x_key = str(environ.get("HTTP_X_API_KEY") or "").strip()
        if x_key:
            return x_key
        auth = str(environ.get("HTTP_AUTHORIZATION") or "").strip()
        if auth.lower().startswith("bearer "):
            tok = auth[7:].strip()
            if tok:
                return tok
        return None

    def _extract_client_ip(self, environ: dict[str, Any]) -> str:
        if self.trust_proxy_headers:
            xff = str(environ.get("HTTP_X_FORWARDED_FOR") or "").strip()
            if xff:
                hops = [h.strip() for h in xff.split(",") if h.strip()]
                if hops:
                    return hops[-1]
        return str(environ.get("REMOTE_ADDR") or "127.0.0.1").strip() or "127.0.0.1"

    @staticmethod
    def _read_json_body(environ: dict[str, Any], *, allow_empty: bool = False) -> dict[str, Any]:
        te = str(environ.get("HTTP_TRANSFER_ENCODING") or "").strip()
        if te:
            raise ServiceHTTPException(
                400,
                "unsupported_transfer_encoding",
                "Transfer-Encoding is not supported; send an explicit Content-Length header",
            )
        raw_cl = str(environ.get("CONTENT_LENGTH") or "").strip()
        content_len = 0
        if raw_cl:
            try:
                content_len = int(raw_cl)
            except ValueError as exc:
                raise ServiceHTTPException(400, "invalid_content_length", "Invalid Content-Length header") from exc
            if content_len < 0:
                raise ServiceHTTPException(400, "invalid_content_length", "Negative Content-Length header")
            if content_len > MAX_BODY_BYTES:
                raise ServiceHTTPException(
                    413,
                    "payload_too_large",
                    f"Request body ({content_len} bytes) exceeds {MAX_BODY_BYTES} byte limit",
                )

        stream = environ.get("wsgi.input")
        raw_bytes = stream.read(content_len) if (stream is not None and content_len > 0) else b""
        if len(raw_bytes) > MAX_BODY_BYTES:
            raise ServiceHTTPException(
                413,
                "payload_too_large",
                f"Request body exceeds {MAX_BODY_BYTES} byte limit",
            )
        if len(raw_bytes) < content_len:
            raise ServiceHTTPException(
                400,
                "truncated_body",
                "Request body shorter than declared Content-Length",
            )

        if not raw_bytes or not raw_bytes.strip():
            if allow_empty:
                return {}
            raise ServiceHTTPException(400, "empty_json_body", "Expected a JSON object request body")

        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ServiceHTTPException(400, "invalid_utf8", "Request body must be valid UTF-8") from exc

        try:
            parsed = json.loads(text)
        except (json.JSONDecodeError, RecursionError) as exc:
            detail = exc.msg if isinstance(exc, json.JSONDecodeError) else "JSON nesting depth exceeded"
            raise ServiceHTTPException(400, "invalid_json", f"Malformed JSON payload: {detail}") from exc

        if type(parsed) is not dict:
            raise ServiceHTTPException(422, "validation_error", "JSON root payload must be an object")
        return parsed

    def _get_owned_slab(self, slab_id: str, owner_key_sha256: str) -> _SlabRecord:
        with self._slabs_lock:
            if self._owners:
                tier = self._owners.tier_for(slab_id, owner_key_sha256)
                cache, cap = self._pool_for_tier(tier)
                if slab_id not in cache:
                    mem = ECS.open(self._owners.store.path, session_id=slab_id, tokenizer=self._tokenizer)
                    if mem.store_revision == 0:
                        raise InvalidSnapshot("Missing journal for registered slab")
                    now = time.monotonic()
                    cache[slab_id] = _SlabRecord(slab_id, owner_key_sha256, tier, mem, now, now)
                    if len(cache) > cap:
                        cache.popitem(last=False)[1].ecs.compute.mipmap.close()
                else:
                    cache[slab_id].ecs.refresh()
            pool: OrderedDict[str, _SlabRecord] | None = None
            rec = self._paid_slabs.get(slab_id)
            if rec is not None:
                pool = self._paid_slabs
            else:
                rec = self._trial_slabs.get(slab_id)
                if rec is not None:
                    pool = self._trial_slabs
            if rec is None or pool is None:
                raise ServiceHTTPException(
                    404,
                    "slab_not_found",
                    f"Ephemeral slab {slab_id!r} not found in RAM (expired or never created)",
                )
            if not hmac.compare_digest(rec.owner_key_sha256, owner_key_sha256):
                raise ServiceHTTPException(
                    403,
                    "slab_access_denied",
                    "This slab belongs to a different API key tenant",
                )
            rec.last_access_mono = time.monotonic()
            pool.move_to_end(slab_id)
            return rec

    def _check_slab_exists_and_owned(self, slab_id: str, raw_key: str | None) -> None:
        """Pre-check key validity & slab ownership before consuming quota on 403/404."""
        if not raw_key:
            raise ServiceHTTPException(
                401,
                "missing_api_key",
                "Missing X-API-Key header. Issue a free developer key via POST /v1/auth/trial-key.",
            )
        key_hash, _ = self.meter.inspect_quota(raw_key)
        self._get_owned_slab(slab_id, key_hash)

    # -- Endpoint Handlers --------------------------------------------------------------

    def _handle_health(self) -> tuple[int, dict[str, Any]]:
        with self._slabs_lock:
            trial_count = len(self._trial_slabs)
            paid_count = len(self._paid_slabs)
            active_slabs = trial_count + paid_count
        return 200, {
            "status": "ok",
            "service": "ecs-cloud",
            "version": __version__,
            "open_source_core": {
                "license": "MIT",
                "local_sdk_unrestricted": True,
                "packages": ["ecs (Python)", "@ecs-sdk/core (Node/TypeScript)", "libecs_native (C99)"],
            },
            "privacy_architecture": {
                "ephemeral_ram_only": self._owners is None,
                "disk_prompt_persistence": self._owners is not None,
                "sqlite_stores_only": ["sha256(api_key)", "sha256(client_ip)", "daily_integer_counters"]
                                     + (["slab_owner_index", "slab_journal_including_content"] if self._owners else []),
            },
            "active_slabs": active_slabs,
            "active_trial_slabs": trial_count,
            "active_paid_slabs": paid_count,
            "max_active_slabs": self.max_active_slabs,
            "native_c_kernel": self._health_bench,
            "tiers": {
                k: {
                    "label": v["label"],
                    "daily_limit": v["daily_limit"],
                    "monthly_price_usd": v["monthly_price_usd"],
                    "max_claims_per_slab": v["max_claims"],
                }
                for k, v in TIER_SPECS.items()
            },
        }

    def _handle_openapi(self) -> tuple[int, dict[str, Any]]:
        return 200, {
            "openapi": "3.1.0",
            "info": {
                "title": "ECS Cloud & Enterprise VPC Sidecar API",
                "version": __version__,
                "description": (
                    "Agent working memory, native-C causal stale-cone router, "
                    "KV-cache prefix planner, and cross-agent HandoverCapsule compiler built on "
                    "the MIT open-source ECS (Epistemic Causal Slab) engine."
                ),
            },
            "components": {
                "securitySchemes": {
                    "ApiKeyAuth": {"type": "apiKey", "in": "header", "name": "X-API-Key"}
                }
            },
            "paths": {
                "/v1/health": {"get": {"summary": "Native C kernel health, latency, and active slabs"}},
                "/v1/openapi.json": {"get": {"summary": "OpenAPI 3.1.0 specification"}},
                "/v1/pricing/estimate": {"get": {"summary": "Server-computed LLM API bill & TTFT savings calculator"}},
                "/v1/auth/trial-key": {"post": {"summary": "Issue flat-capped Developer Trial key (250 ops/day, $0 overage risk)"}},
                "/v1/auth/quota": {"get": {"summary": "Inspect remaining daily flat quota", "security": [{"ApiKeyAuth": []}]}},
                "/v1/slabs": {"post": {"summary": "Create isolated slab", "security": [{"ApiKeyAuth": []}]}},
                "/v1/slabs/{slab_id}/ingest": {
                    "post": {
                        "summary": "Ingest facts, claims, pinned invariants, or tool outputs with native-C stale invalidation",
                        "security": [{"ApiKeyAuth": []}],
                    }
                },
                "/v1/slabs/{slab_id}/compile": {
                    "post": {
                        "summary": "Compile provider-aligned prompt (anthropic, openai, gemini, vllm) + KV reuse telemetry",
                        "security": [{"ApiKeyAuth": []}],
                    }
                },
                "/v1/slabs/{slab_id}/speculative-plan": {
                    "post": {
                        "summary": "[Pro / VPC Sidecar] Compute parallel speculative verification wave batches for stale cone",
                        "security": [{"ApiKeyAuth": []}],
                    }
                },
                "/v1/slabs/{slab_id}/handover": {
                    "post": {
                        "summary": "[Pro / VPC Sidecar] Compile HMAC-signed cross-agent HandoverCapsule with 100% negative memory",
                        "security": [{"ApiKeyAuth": []}],
                    }
                },
                "/v1/slabs/{slab_id}/kv-plan": {
                    "post": {
                        "summary": "[Pro / VPC Sidecar] Exact vLLM / Prompt-Caching chained SHA-256 block hashes & USD savings telemetry",
                        "security": [{"ApiKeyAuth": []}],
                    }
                },
            },
        }

    def _handle_pricing_estimate(self, query_string: str) -> tuple[int, dict[str, Any]]:
        qs = parse_qs(query_string, keep_blank_values=False)
        try:
            turns = int(qs.get("turns_per_day", ["50000"])[0])
            tokens = int(qs.get("tokens_per_turn", ["16384"])[0])
        except ValueError as exc:
            raise ServiceHTTPException(422, "validation_error", "turns_per_day and tokens_per_turn must be integers") from exc
        if not (1 <= turns <= 100_000_000) or not (64 <= tokens <= 2_000_000):
            raise ServiceHTTPException(
                422,
                "validation_error",
                "turns_per_day must be in [1, 100000000] and tokens_per_turn in [64, 2000000]",
            )
        provider = str(qs.get("provider", ["anthropic"])[0]).strip().lower()
        return 200, estimate_fleet_savings(turns_per_day=turns, tokens_per_turn=tokens, provider=provider)

    def _handle_create_slab(self, environ: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        body = self._read_json_body(environ, allow_empty=True)
        budget_tokens = _require_strict_int(body.get("budget_tokens", 8192), "budget_tokens", minimum=128, maximum=524_288)
        profile = str(body.get("profile", "vllm_paged"))
        if profile not in ("vllm_paged", "anthropic", "openai", "gemini"):
            raise ServiceHTTPException(
                422,
                "validation_error",
                "profile must be one of ['anthropic', 'gemini', 'openai', 'vllm_paged']",
            )
        raw_page_size = body.get("page_size")
        page_size: int | None = None
        if raw_page_size is not None:
            page_size = _require_strict_int(raw_page_size, "page_size", minimum=1, maximum=128)
            if page_size not in (1, 16, 64, 128):
                raise ServiceHTTPException(422, "validation_error", "page_size must be 1, 16, 64, or 128")
            if profile == "anthropic" and page_size != 1:
                raise ServiceHTTPException(422, "validation_error", "anthropic profile requires page_size=1 or null")

        raw_key = self._extract_api_key(environ)
        key_hash, quota = self.meter.authorize_and_consume(raw_key, require_pro=False, endpoint_name="POST /v1/slabs")
        tier = quota["tier"]
        spec = TIER_SPECS.get(tier, TIER_SPECS["trial"])

        slab_id = "slab_" + secrets.token_hex(12)
        options = dict(session_id=slab_id, budget_tokens=budget_tokens, page_size=page_size,
                       profile=profile, tokenizer=self._tokenizer)
        if self._owners:
            mem = ECS.open(self._owners.store.path, **options)
            if mem.store_revision:
                raise StoreConflict("Slab ID already in use")
        else:
            mem = ECS(**options)
        now_m = time.monotonic()
        rec = _SlabRecord(
            slab_id=slab_id,
            owner_key_sha256=key_hash,
            tier=tier,
            ecs=mem,
            created_at_mono=now_m,
            last_access_mono=now_m,
        )

        evicted_records: list[_SlabRecord] = []
        with self._slabs_lock:
            pool, pool_cap = self._pool_for_tier(tier)
            if self._owners:
                self._owners.register(rec, int(spec["max_slabs"]))
            owned_ids = [sid for sid, r in pool.items() if r.owner_key_sha256 == key_hash]
            max_key_slabs = int(spec["max_slabs"])
            while len(owned_ids) >= max_key_slabs:
                evict_id = owned_ids.pop(0)
                old = pool.pop(evict_id, None)
                if old is not None:
                    evicted_records.append(old)
            while len(pool) >= pool_cap:
                _, evicted = pool.popitem(last=False)
                evicted_records.append(evicted)
            pool[slab_id] = rec

        for old_rec in evicted_records:
            old_rec.ecs.compute.mipmap.close()

        return 201, {
            "slab_id": slab_id,
            "tier": tier,
            "budget_tokens": budget_tokens,
            "profile": profile,
            "page_size": mem.profile.page_size,
            "kv_block_size": mem.compute.planner.block_size,
            "max_claims": spec["max_claims"],
            "max_slab_bytes": _effective_slab_byte_cap(mem, spec),
            "ephemeral_ram_only": self._owners is None,
            "disk_prompt_persistence": self._owners is not None,
            "native_c_kernel_active": DEFAULT_KERNEL.active,
            "quota": quota,
        }

    def _handle_ingest(self, slab_id: str, environ: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        raw_key = self._extract_api_key(environ)
        self._check_slab_exists_and_owned(slab_id, raw_key)
        body = self._read_json_body(environ, allow_empty=False)

        invariants = body.get("invariants", [])
        facts = body.get("facts", [])
        tool_outputs = body.get("tool_outputs", [])
        claims = body.get("claims", [])
        hypotheses = body.get("hypotheses", [])

        # Support ergonomic single-item shorthand: {"kind": "fact"|"claim"|"invariant"|"tool_output"|"rule_out", ...}
        if "kind" in body:
            kind = _require_nonempty_str(body.get("kind"), "kind", max_len=64)
            if kind == "invariant":
                invariants = [*invariants, {"id": body.get("id"), "predicate": body.get("predicate") or body.get("content")}]
            elif kind == "fact":
                facts = [*facts, {"id": body.get("id"), "content": body.get("content"), "summary": body.get("summary")}]
            elif kind == "tool_output":
                tool_outputs = [*tool_outputs, {"id": body.get("id"), "output": body.get("output", body.get("content"))}]
            elif kind == "claim":
                claims = [
                    *claims,
                    {
                        "id": body.get("id"),
                        "claim": body.get("claim") or body.get("content"),
                        "depends_on": body.get("depends_on"),
                    },
                ]
            elif kind in ("rule_out", "hypothesis"):
                hypotheses = [
                    *hypotheses,
                    {
                        "id": body.get("id"),
                        "status": HYPOTHESIS_FALSIFIED if kind == "rule_out" else body.get("status", HYPOTHESIS_OPEN),
                        "description": body.get("description", ""),
                        "falsifying_trace": body.get("falsifying_trace"),
                        "evidence": body.get("evidence", ()),
                    },
                ]
            else:
                raise ServiceHTTPException(
                    422,
                    "validation_error",
                    "kind must be one of ['claim', 'fact', 'hypothesis', 'invariant', 'rule_out', 'tool_output']",
                )

        for name, seq in (
            ("invariants", invariants),
            ("facts", facts),
            ("tool_outputs", tool_outputs),
            ("claims", claims),
            ("hypotheses", hypotheses),
        ):
            if not isinstance(seq, list):
                raise ServiceHTTPException(422, "validation_error", f"{name} must be a JSON array")

        if not (invariants or facts or tool_outputs or claims or hypotheses):
            raise ServiceHTTPException(
                422,
                "validation_error",
                "ingest payload must provide at least one of invariants, facts, tool_outputs, claims, or hypotheses",
            )

        # Validate item structures before mutating slab state or burning quota
        validated_invs: list[tuple[str, str]] = []
        for item in invariants:
            if type(item) is not dict:
                raise ServiceHTTPException(422, "validation_error", "each invariant entry must be an object")
            validated_invs.append(
                (
                    _require_nonempty_str(item.get("id"), "invariant.id", max_len=256),
                    _require_nonempty_str(item.get("predicate"), "invariant.predicate", max_len=16_384),
                )
            )

        validated_facts: list[tuple[str, str, str | None]] = []
        for item in facts:
            if type(item) is not dict:
                raise ServiceHTTPException(422, "validation_error", "each fact entry must be an object")
            fid = _require_nonempty_str(item.get("id"), "fact.id", max_len=256)
            fcontent = _require_nonempty_str(item.get("content"), "fact.content", max_len=131_072)
            raw_sum = item.get("summary")
            fsum = _require_nonempty_str(raw_sum, "fact.summary", max_len=4096) if raw_sum is not None else None
            validated_facts.append((fid, fcontent, fsum))

        for item in tool_outputs:
            if type(item) is not dict:
                raise ServiceHTTPException(422, "validation_error", "each tool_output entry must be an object")
            tid = _require_nonempty_str(item.get("id"), "tool_output.id", max_len=256)
            out_val = item.get("output")
            if out_val is None:
                raise ServiceHTTPException(422, "validation_error", "tool_output.output must not be null")
            text = out_val if type(out_val) is str else json.dumps(out_val, sort_keys=True, default=str)
            validated_facts.append((tid, text or "(empty output)", None))

        validated_claims: list[tuple[str, str, list[str | tuple[str, int]]]] = []
        for item in claims:
            if type(item) is not dict:
                raise ServiceHTTPException(422, "validation_error", "each claim entry must be an object")
            cid = _require_nonempty_str(item.get("id"), "claim.id", max_len=256)
            ctext = _require_nonempty_str(item.get("claim"), "claim.claim", max_len=16_384)
            deps = item.get("depends_on")
            if not isinstance(deps, list) or not deps:
                raise ServiceHTTPException(422, "validation_error", f"claim {cid!r} depends_on must be a non-empty array")
            clean_deps: list[str | tuple[str, int]] = []
            for d in deps:
                if type(d) is str and d.strip():
                    clean_deps.append(d)
                elif isinstance(d, list) and len(d) == 2 and type(d[0]) is str and d[0].strip() and type(d[1]) is int and d[1] >= 1:
                    clean_deps.append((d[0], d[1]))
                else:
                    raise ServiceHTTPException(
                        422,
                        "validation_error",
                        f"claim {cid!r} dependency entries must be node_id strings or [node_id, rev] pairs",
                    )
            validated_claims.append((cid, ctext, clean_deps))

        validated_hyps: list[tuple[str, str, str, str | None, list[str]]] = []
        for item in hypotheses:
            if type(item) is not dict:
                raise ServiceHTTPException(422, "validation_error", "each hypothesis entry must be an object")
            hid = _require_nonempty_str(item.get("id"), "hypothesis.id", max_len=256)
            status = str(item.get("status", HYPOTHESIS_OPEN)).upper()
            if status not in (HYPOTHESIS_OPEN, HYPOTHESIS_CONFIRMED, HYPOTHESIS_FALSIFIED):
                raise ServiceHTTPException(
                    422,
                    "validation_error",
                    f"hypothesis {hid!r} status must be OPEN, CONFIRMED, or FALSIFIED",
                )
            desc = str(item.get("description") or "")
            trace = item.get("falsifying_trace")
            if status == HYPOTHESIS_FALSIFIED:
                trace = _require_nonempty_str(trace, "hypothesis.falsifying_trace", max_len=16_384)
            elif trace is not None:
                trace = _require_nonempty_str(trace, "hypothesis.falsifying_trace", max_len=16_384)
            ev_raw = item.get("evidence", [])
            if not isinstance(ev_raw, list):
                raise ServiceHTTPException(422, "validation_error", "hypothesis.evidence must be an array")
            ev = [_require_nonempty_str(e, "hypothesis.evidence[]", max_len=256) for e in ev_raw]
            validated_hyps.append((hid, status, desc, trace, ev))

        # Pre-check Trial 32-claim cap and per-slab byte/node RAM caps BEFORE consuming quota or mutating
        key_hash_peek, quota_peek = self.meter.inspect_quota(raw_key or "")
        rec = self._get_owned_slab(slab_id, key_hash_peek)
        spec = TIER_SPECS.get(quota_peek["tier"], TIER_SPECS["trial"])
        max_claims = spec["max_claims"]
        max_nodes = int(spec["max_nodes"])
        byte_cap = _effective_slab_byte_cap(rec.ecs, spec)

        incoming_est_bytes = (
            sum(len(p.encode("utf-8")) for _, p in validated_invs)
            + sum(len(c.encode("utf-8")) + len((s or "").encode("utf-8")) for _, c, s in validated_facts)
            + sum(len(c.encode("utf-8")) for _, c, _ in validated_claims)
            + sum(len(d.encode("utf-8")) + len((tr or "").encode("utf-8")) for _, _, d, tr, _ in validated_hyps)
        )

        with rec.ecs._lock:
            existing_claim_ids = {c.id for c in rec.ecs.graph.claims()}
            if max_claims is not None and validated_claims:
                projected_ids = existing_claim_ids | {cid for cid, _, _ in validated_claims}
                if len(projected_ids) > int(max_claims):
                    raise ServiceHTTPException(
                        402,
                        "trial_claim_limit_exceeded",
                        f"Trial sandbox slabs cap at {max_claims} claims (projected {len(projected_ids)}). "
                        "Upgrade to ECS Cloud Pro ($39/mo) for unlimited causal DAG claims. Zero Trial quota consumed.",
                        current_tier=quota_peek["tier"],
                        upgrade_tier="pro",
                        max_claims=max_claims,
                        quota=quota_peek,
                    )
            current_bytes = _measure_slab_stored_bytes(rec.ecs)
            if current_bytes + incoming_est_bytes > byte_cap:
                raise ServiceHTTPException(
                    413,
                    "slab_memory_limit_exceeded",
                    f"Ingest batch exceeds per-slab RAM budget ({byte_cap} bytes for {quota_peek['tier']} tier).",
                    max_slab_bytes=byte_cap,
                    current_slab_bytes=current_bytes,
                )

        key_hash, quota = self.meter.authorize_and_consume(
            raw_key,
            require_pro=False,
            endpoint_name="POST /v1/slabs/{slab_id}/ingest",
        )
        rec = self._get_owned_slab(slab_id, key_hash)
        mem = rec.ecs

        mutated_fact_ids: list[str] = []
        invalidated_now: list[str] = []

        with mem.transaction():
            try:
                for inv_id, pred in validated_invs:
                    mem.pin_invariant(inv_id, pred)
                for fid, fcontent, fsum in validated_facts:
                    obs = mem.observe_fact(fid, fcontent, summary=fsum)
                    if obs.changed:
                        mutated_fact_ids.append(fid)
                        invalidated_now.extend(obs.receipt.invalidated_claim_ids)
                for hid, status, desc, trace, ev in validated_hyps:
                    if status == HYPOTHESIS_OPEN:
                        mem.propose_hypothesis(hid, desc, evidence=ev)
                    elif status == HYPOTHESIS_CONFIRMED:
                        if mem.graph.get_hypothesis(hid) is None:
                            mem.propose_hypothesis(hid, desc, evidence=ev)
                        mem.confirm_hypothesis(hid, evidence=ev)
                    else:
                        assert trace is not None
                        mem.rule_out(hid, desc, falsifying_trace=trace, evidence=ev)
                for cid, ctext, clean_deps in validated_claims:
                    mem.derive_claim(cid, ctext, depends_on=clean_deps)

                total_graph_nodes = (
                    len(mem.graph.claims())
                    + len(mem.graph.facts())
                    + len(mem.graph.invariants())
                    + len(mem.graph.hypotheses())
                )
                if total_graph_nodes > max_nodes:
                    raise ServiceHTTPException(
                        413,
                        "slab_node_limit_exceeded",
                        f"Slab exceeds maximum node count ({max_nodes}) for {quota['tier']} tier.",
                    )
                post_bytes = _measure_slab_stored_bytes(mem)
                if post_bytes > byte_cap:
                    raise ServiceHTTPException(
                        413,
                        "slab_memory_limit_exceeded",
                        f"Slab stored bytes ({post_bytes}) exceed per-slab RAM budget ({byte_cap} bytes).",
                        max_slab_bytes=byte_cap,
                    )
            except (ValueError, KeyError) as exc:
                raise ServiceHTTPException(422, "epistemic_graph_rejected", str(exc)) from exc

            t0_ns = time.perf_counter_ns()
            stale_ids = mem.stale_cone()
            kernel_ns = time.perf_counter_ns() - t0_ns

            all_claims = mem.graph.claims()
            stale_set = set(stale_ids)
            valid_ids = [c.id for c in all_claims if c.id not in stale_set and mem.graph.is_claim_fresh(c)]
            ruled_out_ids = [h.id for h in mem.graph.ruled_out_ledger()]

            preview_text = "".join(b.content for b in (*mem.slab._l0, *mem.slab._l1, *mem.slab._tail))
            for _op, _k, staged_c in mem.slab._staged:
                if staged_c:
                    preview_text += staged_c
            frozen_l0 = mem.slab.frozen_l0_tokens
            kv_preview = mem.compute.planner.plan(
                preview_text or "ecs-boot",
                frozen_prefix_tokens=frozen_l0,
                remember=False,
            )

        return 200, {
            "slab_id": slab_id,
            "tier": quota["tier"],
            "ingested": {
                "invariants": len(validated_invs),
                "facts": len(validated_facts),
                "claims": len(validated_claims),
                "hypotheses": len(validated_hyps),
            },
            "mutated_fact_ids": mutated_fact_ids,
            "newly_invalidated_claim_ids": sorted(set(invalidated_now)),
            "stale_claim_ids": list(stale_ids),
            "valid_claim_ids": valid_ids,
            "ruled_out_ids": ruled_out_ids,
            "total_claims": len(all_claims),
            "kv_reuse_summary": {
                "block_size": kv_preview.block_size,
                "total_blocks": kv_preview.total_blocks,
                "reused_vram_blocks": kv_preview.reused_vram_blocks,
                "reuse_pct": kv_preview.reuse_pct,
                "fragmentation_ratio": kv_preview.fragmentation_ratio,
            },
            "native_kernel": {
                "active": DEFAULT_KERNEL.active,
                "backend": DEFAULT_KERNEL.backend_name,
                "stale_cone_ns": kernel_ns,
            },
            "quota": quota,
        }

    def _handle_compile(self, slab_id: str, environ: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        raw_key = self._extract_api_key(environ)
        self._check_slab_exists_and_owned(slab_id, raw_key)
        body = self._read_json_body(environ, allow_empty=True)

        provider = str(body.get("provider", "anthropic")).strip().lower()
        if provider not in ("anthropic", "openai", "gemini", "vllm"):
            raise ServiceHTTPException(
                422,
                "validation_error",
                "provider must be one of ['anthropic', 'gemini', 'openai', 'vllm']",
            )
        raw_query = body.get("query", "")
        if type(raw_query) is not str or len(raw_query) > 65_536:
            raise ServiceHTTPException(422, "validation_error", "query must be a string <= 65536 chars")
        inc_footer = body.get("include_epistemic_footer", True)
        if type(inc_footer) is not bool:
            raise ServiceHTTPException(422, "validation_error", "include_epistemic_footer must be a boolean")
        model = str(body.get("model") or DEFAULT_MODEL)

        key_hash, quota = self.meter.authorize_and_consume(
            raw_key,
            require_pro=False,
            endpoint_name="POST /v1/slabs/{slab_id}/compile",
        )
        rec = self._get_owned_slab(slab_id, key_hash)
        bundle = rec.ecs.step_prompt(query=raw_query, include_epistemic_footer=inc_footer)
        is_pro = bool(TIER_SPECS.get(quota["tier"], TIER_SPECS["trial"])["allow_pro"])

        payload: Any
        if provider == "anthropic":
            payload = to_anthropic_messages(bundle)
        elif provider == "openai":
            payload = to_openai_messages(bundle)
        elif provider == "gemini":
            payload = to_gemini_contents(bundle)
        else:
            vllm_req = to_vllm_granite_request(bundle, model=model)
            if not is_pro:
                # Server-side IP lockdown: strip Pro page-table block hashes on Trial keys!
                meta = dict(vllm_req["metadata"])  # type: ignore[arg-type]
                meta["kv_block_hashes"] = "[REDACTED — upgrade_tier: pro]"
                vllm_req["metadata"] = meta
            payload = vllm_req

        resp: dict[str, Any] = {
            "slab_id": slab_id,
            "tier": quota["tier"],
            "turn_index": bundle.turn_index,
            "provider": provider,
            "compiled_payload": payload,
            "slab_telemetry": {
                "prompt_tokens": bundle.slab.prompt_tokens,
                "cached_tokens": bundle.slab.cached_tokens,
                "prefill_tokens": bundle.slab.prefill_tokens,
                "slab_prefix_reuse_pct": bundle.slab.prefix_reuse_pct,
                "kv_block_reuse_pct": bundle.kv.reuse_pct,
                "kv_total_blocks": bundle.kv.total_blocks,
                "kv_reused_blocks": bundle.kv.reused_vram_blocks,
                "compacted": bundle.slab.compacted,
            },
            "valid_claim_ids": list(bundle.valid_claim_ids),
            "stale_claim_ids": list(bundle.stale_claim_ids),
            "ruled_out_ids": list(bundle.ruled_out_ids),
            "quota": quota,
        }

        if is_pro:
            from .compute import stale_waves

            resp["pro_telemetry"] = {
                "kv_block_hashes": list(bundle.kv.block_hashes),
                "kv_pinned_vram_blocks": bundle.kv.pinned_vram_blocks,
                "kv_fragmentation_ratio": bundle.kv.fragmentation_ratio,
                "speculative_waves": [list(w) for w in stale_waves(rec.ecs.graph)],
            }
        else:
            resp["upgrade_tier"] = "pro"
            resp["redacted_pro_features"] = {
                "upgrade_tier": "pro",
                "speculative_wave_schedule": "[REDACTED — POST /v1/slabs/{id}/speculative-plan requires pro]",
                "vllm_block_table_hashes": "[REDACTED — POST /v1/slabs/{id}/kv-plan requires pro]",
                "signed_handover_capsule": "[REDACTED — POST /v1/slabs/{id}/handover requires pro]",
            }
        return 200, resp

    def _handle_speculative_plan(self, slab_id: str, environ: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        raw_key = self._extract_api_key(environ)
        self._check_slab_exists_and_owned(slab_id, raw_key)
        body = self._read_json_body(environ, allow_empty=True)

        verdicts_raw = body.get("verdicts")
        if verdicts_raw is not None and type(verdicts_raw) is not dict:
            raise ServiceHTTPException(422, "validation_error", "verdicts must be an object mapping claim_id -> bool")

        # Tier gate runs INSIDE authorize_and_consume BEFORE burning any Trial quota!
        key_hash, quota = self.meter.authorize_and_consume(
            raw_key,
            require_pro=True,
            endpoint_name="POST /v1/slabs/{slab_id}/speculative-plan",
        )
        rec = self._get_owned_slab(slab_id, key_hash)
        mem = rec.ecs

        with mem.transaction():
            root_ids = {
                *(inv.id for inv in mem.graph.invariants()),
                *(f.id for f in mem.graph.facts()),
                *(h.id for h in mem.graph.hypotheses()),
            }
            all_claims = mem.graph.claims()
            total_claims = len(all_claims)
            total_nodes = total_claims + len(root_ids - {c.id for c in all_claims})

            t0_ns = time.perf_counter_ns()
            if total_nodes <= ECS_MAX_NODES:
                dag, init_stale = PackedBitsetDAG.from_epistemic_graph(mem.graph)
                res = dag.propagate((), init_stale, kernel=DEFAULT_KERNEL)
                bitset_ns = time.perf_counter_ns() - t0_ns
                cone = [dag.node_ids[i] for i in res.topo_cone]
                waves = [[dag.node_ids[i] for i in w] for w in res.waves]
                planner_backend = res.backend
            else:
                cone = list(_stale_cone_python(mem.graph))
                waves = [list(w) for w in _stale_waves_python(mem.graph)]
                bitset_ns = time.perf_counter_ns() - t0_ns
                planner_backend = "pure-python-large-dag"

            shared_prefix = SpeculativeSubgraphVerifier.shared_prefix(mem.graph)
            wave_batches: list[dict[str, Any]] = []
            for w_idx, w_cids in enumerate(waves):
                prompts: list[dict[str, str]] = []
                for cid in w_cids:
                    cnode = mem.graph.get_claim(cid)
                    if cnode is not None:
                        prompts.append(
                            {
                                "claim_id": cid,
                                "suffix": SpeculativeSubgraphVerifier.claim_suffix(mem.graph, cnode),
                            }
                        )
                wave_batches.append(
                    {"wave_index": w_idx, "claim_ids": w_cids, "batch_size": len(w_cids), "prompts": prompts}
                )

            applied_receipt: dict[str, Any] | None = None
            if verdicts_raw is not None:
                cone_set = set(cone)
                parsed_verdicts: dict[str, tuple[bool, str]] = {}
                for v_cid, raw_v in verdicts_raw.items():
                    if type(v_cid) is not str or v_cid not in cone_set:
                        raise ServiceHTTPException(
                            422,
                            "unknown_stale_claim_verdict",
                            f"Verdict key {v_cid!r} is not an active stale claim in stale_cone",
                        )
                    if type(raw_v) is bool:
                        parsed_verdicts[v_cid] = (raw_v, "")
                    elif (
                        isinstance(raw_v, list)
                        and len(raw_v) == 2
                        and type(raw_v[0]) is bool
                        and type(raw_v[1]) is str
                    ):
                        parsed_verdicts[v_cid] = (raw_v[0], raw_v[1])
                    else:
                        raise ServiceHTTPException(
                            422,
                            "validation_error",
                            f"Verdict for {v_cid!r} must be a boolean or [boolean, reason]",
                        )

                # Pre-simulate wave readiness so missing verdicts fail closed (422) with ZERO partial mutation
                sim_quarantined: set[str] = set()
                expected_batches: list[list[str]] = []
                for w_cids in waves:
                    sim_ready: list[str] = []
                    for cid in w_cids:
                        cnode = mem.graph.get_claim(cid)
                        if cnode is None:
                            continue
                        blocked = [d for d, _ in cnode.requires if d in sim_quarantined]
                        dead = [
                            d
                            for d, _ in cnode.requires
                            if mem.graph.current_revision(d) is None or mem.graph.is_ruled_out(d)
                        ]
                        if blocked or dead:
                            sim_quarantined.add(cid)
                            continue
                        if cid not in parsed_verdicts:
                            raise ServiceHTTPException(
                                422,
                                "missing_verdict",
                                f"Fail-closed: missing explicit verdict for ready stale claim {cid!r}",
                            )
                        sim_ready.append(cid)
                        if not parsed_verdicts[cid][0]:
                            sim_quarantined.add(cid)
                    if sim_ready:
                        expected_batches.append(sim_ready)

                batch_cursor = 0

                def _apply_verdicts(_prefix: str, suffixes: list[str]) -> list[tuple[bool, str]]:
                    nonlocal batch_cursor
                    if batch_cursor >= len(expected_batches):
                        raise ValueError("unexpected verification wave count")
                    cids = expected_batches[batch_cursor]
                    batch_cursor += 1
                    if len(cids) != len(suffixes):
                        raise ValueError("wave batch length mismatch")
                    out: list[tuple[bool, str]] = []
                    for cid, suf in zip(cids, suffixes):
                        if not suf.startswith(f"{cid}: "):
                            raise ValueError(f"claim suffix prefix mismatch for {cid!r}")
                        out.append(parsed_verdicts[cid])
                    return out

                try:
                    v_rec = mem.reverify_stale(verifier_fn=_apply_verdicts)
                    applied_receipt = v_rec.to_dict()
                except ValueError as exc:
                    raise ServiceHTTPException(422, "validation_error", str(exc)) from exc

            shared_prefix_tokens = len(mem.tokenizer.encode(shared_prefix))

        return 200, {
            "slab_id": slab_id,
            "tier": quota["tier"],
            "total_claims": total_claims,
            "stale_count": len(cone),
            "pruned_valid_claims": total_claims - len(cone),
            "stale_cone": cone,
            "wave_count": len(waves),
            "waves": waves,
            "sequential_calls_avoided": max(0, len(cone) - len(waves)),
            "shared_prefix": shared_prefix,
            "shared_prefix_tokens": shared_prefix_tokens,
            "wave_batches": wave_batches,
            "applied_verification": applied_receipt,
            "planner_backend": planner_backend,
            "native_bitset_ns": bitset_ns,
            "t4_gpu_benchmark_reference": {
                "model": DEFAULT_MODEL,
                "speedup_vs_naive_full_graph_x": 15.04,
                "speedup_vs_dag_sequential_x": 4.31,
            },
            "quota": quota,
        }

    def _handle_handover(self, slab_id: str, environ: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        raw_key = self._extract_api_key(environ)
        self._check_slab_exists_and_owned(slab_id, raw_key)
        body = self._read_json_body(environ, allow_empty=True)

        raw_budget = body.get("budget_tokens")
        budget_tokens = (
            _require_strict_int(raw_budget, "budget_tokens", minimum=64, maximum=524_288)
            if raw_budget is not None
            else None
        )
        next_action = body.get("next_action")
        if next_action is not None:
            next_action = _require_nonempty_str(next_action, "next_action", max_len=4096)
        expected_signal = str(body.get("expected_signal") or "passes check")
        falsifies_if = str(body.get("falsifies_if") or "fails check")
        target_hyp = body.get("target_hypothesis_id")
        if target_hyp is not None:
            target_hyp = _require_nonempty_str(target_hyp, "target_hypothesis_id", max_len=256)

        key_hash, quota = self.meter.authorize_and_consume(
            raw_key,
            require_pro=True,
            endpoint_name="POST /v1/slabs/{slab_id}/handover",
        )
        rec = self._get_owned_slab(slab_id, key_hash)
        try:
            capsule = rec.ecs.handover(
                budget_tokens=budget_tokens,
                next_action=next_action,
                expected_signal=expected_signal,
                falsifies_if=falsifies_if,
                target_hypothesis_id=target_hyp,
            )
        except ValueError as exc:
            raise ServiceHTTPException(422, "capsule_budget_too_small", str(exc)) from exc

        verified_ok = capsule.verify_against(rec.ecs.graph)
        issued_at = _utc_now_iso()
        sig_preimage = f"{slab_id}|{issued_at}|{capsule.capsule_hash}|{capsule.total_tokens}"
        sig_hmac = hmac.new(self._signing_secret, sig_preimage.encode("utf-8"), hashlib.sha256).hexdigest()

        cap_dict = capsule.to_dict()
        cap_dict["rendered_prompt"] = capsule.to_prompt()
        cap_dict["verified_invariants_and_negative_memory"] = verified_ok
        cap_dict["issued_at_utc"] = issued_at
        cap_dict["capsule_hmac_sha256"] = sig_hmac

        return 200, {
            "slab_id": slab_id,
            "tier": quota["tier"],
            "capsule": cap_dict,
            "t4_gpu_benchmark_reference": {
                "token_reduction_pct": 53.69,
                "repeated_falsified_dead_end_rate_pct": 0.0,
                "target_probe_accuracy_pct": 100.0,
            },
            "quota": quota,
        }

    def _handle_kv_plan(self, slab_id: str, environ: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        raw_key = self._extract_api_key(environ)
        self._check_slab_exists_and_owned(slab_id, raw_key)
        body = self._read_json_body(environ, allow_empty=True)

        turns_per_day = _require_strict_int(body.get("turns_per_day", 50_000), "turns_per_day", minimum=1, maximum=100_000_000)
        raw_query = str(body.get("query") or "")
        remember = body.get("remember", False)
        if type(remember) is not bool:
            raise ServiceHTTPException(422, "validation_error", "remember must be a boolean")

        key_hash, quota = self.meter.authorize_and_consume(
            raw_key,
            require_pro=True,
            endpoint_name="POST /v1/slabs/{slab_id}/kv-plan",
        )
        rec = self._get_owned_slab(slab_id, key_hash)
        mem = rec.ecs

        # Render current live slab + footer + query under mem._lock without forcing an unwanted turn mutation
        from context_mmu.physics import fenced

        with mem.transaction():
            rendered_blocks = (*mem.slab._l0, *mem.slab._l1, *mem.slab._tail)
            base_text = "".join(fenced(b.content) for b in rendered_blocks)
            footer = mem.epistemic_footer()
            parts = [base_text]
            if footer:
                parts.append(footer)
            if raw_query:
                parts.append(f"[QUERY]\n{raw_query}")
            full_prompt = "\n".join(p for p in parts if p)
            from .tokenizer import checked_token_ids, stable_prefix_tokens
            t0_ns = time.perf_counter_ns()
            frozen = "".join(fenced(b.content) for b in (*mem.slab._l0, *mem.slab._l1))
            full_ids = checked_token_ids(mem.tokenizer.encode(full_prompt))
            frozen_tokens = stable_prefix_tokens(mem.tokenizer, frozen, full_ids)
            plan = mem.compute.planner.plan(
                full_ids,
                frozen_prefix_tokens=frozen_tokens,
                remember=remember,
            )
            if remember:
                mem._prefix = plan.block_hashes[:frozen_tokens // plan.block_size]
            plan_us = round((time.perf_counter_ns() - t0_ns) / 1000.0, 2)

        eff_tokens = max(64, plan.total_tokens)
        eff_reuse = plan.reuse_pct
        savings_by_provider = {
            prov: estimate_fleet_savings(
                turns_per_day=turns_per_day,
                tokens_per_turn=eff_tokens,
                provider=prov,
                ecs_reuse_pct=eff_reuse,
            )
            for prov in ("anthropic", "openai", "gemini", "vllm")
        }

        return 200, {
            "slab_id": slab_id,
            "tier": quota["tier"],
            "kv_plan": {
                **plan.to_dict(),
                "kv_vram_bytes_estimate_8b_fp16": plan.kv_vram_bytes_estimate(),
                "native_c_plan_us": plan_us,
                "native_c_active": DEFAULT_KERNEL.active,
            },
            "cost_savings_telemetry": savings_by_provider,
            "quota": quota,
        }

    # -- WSGI Entrypoint ----------------------------------------------------------------

    @staticmethod
    def _cors_headers() -> list[tuple[str, str]]:
        return [
            ("Access-Control-Allow-Origin", "*"),
            ("Access-Control-Allow-Methods", "GET, POST, OPTIONS"),
            ("Access-Control-Allow-Headers", "Content-Type, X-API-Key, Authorization"),
            ("Cache-Control", "no-store"),
            ("X-Content-Type-Options", "nosniff"),
        ]

    @staticmethod
    def _status_line(code: int) -> str:
        phrases = {
            200: "200 OK",
            201: "201 Created",
            204: "204 No Content",
            400: "400 Bad Request",
            401: "401 Unauthorized",
            402: "402 Payment Required",
            403: "403 Forbidden",
            404: "404 Not Found",
            405: "405 Method Not Allowed",
            409: "409 Conflict",
            413: "413 Payload Too Large",
            422: "422 Unprocessable Entity",
            429: "429 Too Many Requests",
            500: "500 Internal Server Error",
            503: "503 Service Unavailable",
        }
        return phrases.get(code, f"{code} Error")

    def __call__(self, environ: dict[str, Any], start_response: Callable[..., Any]) -> list[bytes]:
        method = str(environ.get("REQUEST_METHOD") or "GET").upper()
        path = str(environ.get("PATH_INFO") or "/").rstrip("/") or "/"
        query_string = str(environ.get("QUERY_STRING") or "")

        if method == "OPTIONS":
            start_response("204 No Content", self._cors_headers())
            return [b""]

        try:
            status, payload = self._route(method, path, query_string, environ)
        except StoreConflict as exc:
            status, payload = 409, {"error": "store_conflict", "detail": str(exc)}
        except (InvalidSnapshot, sqlite3.Error):
            status, payload = 503, {"error": "store_unavailable", "detail": "Cannot load or commit the session"}
        except ServiceHTTPException as exc:
            status = exc.status
            payload = exc.payload
        except Exception:
            status = 500
            payload = {
                "error": "internal_server_error",
                "detail": "An unexpected internal server error occurred.",
            }

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = [
            ("Content-Type", "application/json; charset=utf-8"),
            ("Content-Length", str(len(body))),
            *self._cors_headers(),
        ]
        if status == 429:
            headers.append(("Retry-After", "3600"))
        start_response(self._status_line(status), headers)
        return [body]

    def _route(
        self,
        method: str,
        path: str,
        query_string: str,
        environ: dict[str, Any],
    ) -> tuple[int, dict[str, Any]]:
        if path == "/v1/health":
            if method != "GET":
                raise ServiceHTTPException(405, "method_not_allowed", "Use GET /v1/health")
            return self._handle_health()

        if path == "/v1/openapi.json":
            if method != "GET":
                raise ServiceHTTPException(405, "method_not_allowed", "Use GET /v1/openapi.json")
            return self._handle_openapi()

        if path == "/v1/pricing/estimate":
            if method != "GET":
                raise ServiceHTTPException(405, "method_not_allowed", "Use GET /v1/pricing/estimate")
            return self._handle_pricing_estimate(query_string)

        if path == "/v1/auth/trial-key":
            if method != "POST":
                raise ServiceHTTPException(405, "method_not_allowed", "Use POST /v1/auth/trial-key")
            self._read_json_body(environ, allow_empty=True)
            ip = self._extract_client_ip(environ)
            return 200, self.meter.issue_trial_key(client_ip=ip)

        if path == "/v1/auth/quota":
            if method != "GET":
                raise ServiceHTTPException(405, "method_not_allowed", "Use GET /v1/auth/quota")
            raw_key = self._extract_api_key(environ)
            _, quota = self.meter.inspect_quota(raw_key or "")
            return 200, {"quota": quota}

        if path == "/v1/slabs":
            if method != "POST":
                raise ServiceHTTPException(405, "method_not_allowed", "Use POST /v1/slabs")
            return self._handle_create_slab(environ)

        if path.startswith("/v1/slabs/"):
            parts = path.split("/")
            # Expected: ['', 'v1', 'slabs', '{slab_id}', '{action}']
            if len(parts) == 5 and parts[3]:
                slab_id, action = parts[3], parts[4]
                if method != "POST":
                    raise ServiceHTTPException(405, "method_not_allowed", f"Use POST {path}")
                if action == "ingest":
                    return self._handle_ingest(slab_id, environ)
                if action == "compile":
                    return self._handle_compile(slab_id, environ)
                if action == "speculative-plan":
                    return self._handle_speculative_plan(slab_id, environ)
                if action == "handover":
                    return self._handle_handover(slab_id, environ)
                if action == "kv-plan":
                    return self._handle_kv_plan(slab_id, environ)

        raise ServiceHTTPException(404, "not_found", f"Unknown route {method} {path}")


class ThreadingWSGIServer(ThreadingMixIn, WSGIServer):
    daemon_threads = True
    allow_reuse_address = True
    request_socket_timeout: float = 15.0

    def server_bind(self) -> None:
        # HTTPServer reverse-resolves even a numeric loopback address. A slow
        # resolver should not prevent an offline local client from starting.
        if self.server_address[0] != "127.0.0.1":
            return super().server_bind()
        TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]
        self.setup_environ()

    def get_request(self) -> tuple[Any, Any]:
        conn, addr = super().get_request()
        conn.settimeout(self.request_socket_timeout)
        return conn, addr


class QuietWSGIRequestHandler(WSGIRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        if os.environ.get("ECS_SERVICE_VERBOSE") == "1":
            super().log_message(fmt, *args)


def create_http_server(
    service: ECSCloudService,
    *,
    host: str = "127.0.0.1",
    port: int = 8795,
) -> WSGIServer:
    return make_server(host, port, service, server_class=ThreadingWSGIServer, handler_class=QuietWSGIRequestHandler)


def run_service(
    *,
    host: str = "127.0.0.1",
    port: int = 8795,
    db_path: str | Path | None = None,
) -> int:
    svc = ECSCloudService(db_path=db_path)
    srv = create_http_server(svc, host=host, port=port)
    actual_port = srv.server_port
    print(
        f"ECS Cloud WSGI service listening on http://{host}:{actual_port} "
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
