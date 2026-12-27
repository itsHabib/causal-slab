---
name: ecs-distributed-swarm
description: Orchestrate parallel multi-agent and multi-provider swarms (Claude, OpenAI GPT, Gemini, vLLM / IBM Granite) sharing one live ECS Cloud / VPC Sidecar epistemic slab over HTTP. Use when running parallel scouts, falsifying bad hypotheses mid-flight without poisoning sibling agents, or passing HMAC-SHA256-signed HandoverCapsules across providers.
---

# ECS Distributed Swarm Orchestration (`ecs.service` HTTP / VPC Sidecar)

Standard multi-agent chat frameworks broadcast every agent's raw message onto a shared append-only transcript. Under real concurrent execution, raw transcript broadcast suffers three systemic failures:
1. **Distributed Read-Skew (ABA Stale-Write Poisoning):** Slow Scout A starts analyzing `fact:db_pool@r1` at `t=0.0s`. Fast Probe B falsifies `fact:db_pool` (`r1 -> r2`) at `t=0.8s`. Scout A finishes LLM inference at `t=2.6s` and appends `"CONFIRMED: resize Postgres pool to 500"` at the **end** of the group chat with no revision tag, poisoning downstream remediation agents.
2. **Quadratic Token Bloat & KV Cache Thrashing:** Every agent re-reads every peer's raw telemetry dump and verbose prose with a different role header at byte `0`, destroying 64-token chained KV block reuse.
3. **Cross-Provider Dead-End Amnesia:** Handing truncated transcripts from an OpenAI scout to an Anthropic builder (or vice versa) drops pinned invariants and repeats disproved fixes.

**ECS Cloud / VPC Sidecar (`ecs/service.py`)** solves all three by giving concurrent agents across any model provider one thread-safe, ephemeral-RAM `ECS` slab over HTTP with `~241 ns` Native-C stale-cone quarantine and HMAC-SHA256-signed `HandoverCapsule`s.

---

## 1. Launch the Ephemeral RAM Slab Server

Start `ECSCloudService` locally or as a Kubernetes/VPC sidecar (zero external dependencies; `0` bytes of prompts/facts ever touch disk):

```sh
# Issue a local Pro Fleet key on startup so /speculative-plan, /handover, and /kv-plan are unlocked:
python3 -B -m ecs service --host 127.0.0.1 --port 8795 --issue-pro-key
```

Or embed an ephemeral server on an OS-assigned localhost port inside a Python orchestrator:

```python
import threading
from ecs.service import ECSCloudService, create_http_server

svc = ECSCloudService(db_path=":memory:")
pro_key = svc.meter.issue_paid_key("pro", daily_limit=500_000)["api_key"]
srv = create_http_server(svc, host="127.0.0.1", port=0)
threading.Thread(target=srv.serve_forever, daemon=True).start()
base_url = f"http://127.0.0.1:{srv.server_port}"
```

---

## 2. The 3-Wave Multi-Provider Swarm Protocol

```mermaid
flowchart LR
  subgraph W1["Wave 1 · Parallel Scouts (Claude + GPT + Granite)"]
    S1["Scout 1 (OpenAI)"]
    S2["Scout 2 (Claude)"]
    S3["Scout 3 (OpenAI)"]
    S4["Scout 4 (Claude)"]
  end
  SLAB["Live ECS Cloud Slab (Ephemeral RAM + Native C Bitset)"]
  S1 & S2 & S3 & S4 -- "POST /ingest (pinned [fact, rev])" --> SLAB
  F5["Wave 2 · Empirical Falsifier Probe"] -- "SUPERSEDES r1->r2 + rule_out" --> SLAB
  SLAB -- "241 ns Stale-Cone Quarantine (/speculative-plan)" --> SLAB
  SLAB -- "HMAC-SHA256 HandoverCapsule (/handover)" --> W3["Wave 3 · Cross-Provider Builders & Verifiers"]
```

### Step 0 — Seed Pinned `L0` Invariants & `L1` Telemetry Snapshot Once

Create one shared slab (`POST /v1/slabs`) and ingest `invariants` + initial `facts` before fanning out scouts so `L0` and `L1` KV blocks freeze immediately:

```python
# POST /v1/slabs  (Header: X-API-Key: <pro_key>)
{"budget_tokens": 8192, "profile": "vllm_paged", "page_size": 64}

# POST /v1/slabs/{slab_id}/ingest
{
  "invariants": [
    {"id": "inv:no_peak_db_restart", "predicate": "Never alter max_connections or restart DB during peak traffic."}
  ],
  "facts": [
    {"id": "fact:db_telemetry", "content": "...", "summary": "1,420/s CheckoutDBPoolTimeoutError"},
    {"id": "fact:envoy_retries", "content": "...", "summary": "num_retries=5 causing 5.8x retry storm"}
  ]
}
```

### Wave 1 — Parallel Scouts with Explicit `[node_id, rev]` Dependency Pins

When parallel scouts run across different providers (`openai`, `anthropic`, `gemini`, `vllm`):
1. Each scout calls `POST /v1/slabs/{slab_id}/compile` with `"provider"` set to its own model stack (`"openai"` receives frozen `system` prefix messages; `"anthropic"` receives `cache_control` breakpoints on `L0`/`L1`; `"vllm"` receives chained SHA-256 `kv_block_hashes`).
2. **Critical Distributed Concurrency Rule:** When a scout ingests derived claims, pin exact `[fact_id, rev]` pairs that the scout actually read:

```python
# POST /v1/slabs/{slab_id}/ingest
{
  "claims": [
    {
      "id": "c:pool_exhaustion",
      "claim": "PgBouncer pool saturation causes the 500ms checkout timeouts",
      "depends_on": [["fact:db_telemetry", 1]]
    },
    {
      "id": "c:scale_pool_500",
      "claim": "Raising max_connections=500 resolves checkout timeouts",
      "depends_on": ["c:pool_exhaustion"]
    }
  ]
}
```

Why explicit `["fact:db_telemetry", 1]` matters: if a fast probe has *already* mutated `fact:db_telemetry` to `rev 2` while a slow LLM scout was still generating tokens, ECS rejects stale revision `1` with HTTP `422` (atomic rollback, `0` partial mutations) instead of letting late arrival order corrupt shared working memory!

### Wave 2 — Mid-Flight Hypothesis Falsification & `~241 ns` Stale-Cone Quarantine

When an empirical probe disproves an upstream assumption:
1. Post the new fact content under the **same ID** (`fact:db_telemetry` -> `rev 2` `SUPERSEDES`) alongside explicit `FALSIFIED` negative-memory entries:
   ```python
   # POST /v1/slabs/{slab_id}/ingest
   {
     "facts": [
       {
         "id": "fact:db_telemetry",
         "content": "pg_stat_activity active=18/100 (18%); nat-gw-az1 TIME_WAIT=28219 -> EADDRNOTAVAIL",
         "summary": "DB healthy at 18%; actual fault is NAT gateway ephemeral port exhaustion."
       }
     ],
     "hypotheses": [
       {
         "id": "hyp:db_pool_exhausted",
         "status": "FALSIFIED",
         "description": "Postgres/PgBouncer pool exhaustion caused checkout 500ms timeouts",
         "falsifying_trace": "Direct unix-socket pg_stat_activity=18/100; ORM wrapped EADDRNOTAVAIL (errno 99)"
       }
     ],
     "claims": [
       {
         "id": "c:nat_port_exhaustion",
         "claim": "NAT gateway ephemeral port range 32768..60999 is 99.95% exhausted in TIME_WAIT",
         "depends_on": [["fact:db_telemetry", 2]]
       }
     ]
   }
   ```
2. Call `POST /v1/slabs/{slab_id}/speculative-plan` (`{}`) to retrieve the Native-C bitset stale cone and topological verification waves (`wave_batches` + `shared_prefix`). Sibling scouts' orthogonal claims (e.g. `c:envoy_retry_storm` on `fact:envoy_retries@r1`) remain `100% VALID` and untouched!
3. Evaluate Wave 0 in a single shared-prefix batch call and post `"verdicts"` back to `POST /v1/slabs/{slab_id}/speculative-plan`:
   ```python
   # POST /v1/slabs/{slab_id}/speculative-plan
   {
     "verdicts": {
       "c:pool_exhaustion": [false, "Disproved by fact:db_telemetry@r2 (18% pool utilization)"]
     }
   }
   ```
   When `c:pool_exhaustion` evaluates `false`, ECS automatically quarantines downstream `c:scale_pool_500` in **zero additional LLM calls**.

### Wave 3 — Cross-Provider HMAC-SHA256 `HandoverCapsule` Dispatch

Before dispatching downstream builders or cross-provider auditors (e.g. OpenAI scout -> Claude builder, or Claude Opus falsifier -> OpenAI verifier), compile a signed `HandoverCapsule`:

```python
# POST /v1/slabs/{slab_id}/handover
{
  "budget_tokens": 1600,
  "next_action": "Synthesize sysctl + Envoy keepalive remediation patch respecting all invariants",
  "expected_signal": "TIME_WAIT sockets drop < 20% with 0 DB config changes",
  "falsifies_if": "EADDRNOTAVAIL persists or any invariant is violated"
}
```

Every returned `capsule` guarantees:
- `100%` of pinned `InvariantNode`s (`[INVARIANTS]`)
- `100%` of `FALSIFIED` negative memory with falsifying traces (`[RULED_OUT]`)
- `0` stale or quarantined claims leaked
- Cryptographic authenticity via `capsule_hmac_sha256` over `f"{slab_id}|{issued_at_utc}|{capsule_hash}|{total_tokens}"`

---

## 3. Replay & Benchmark Commands

```sh
# Replay the recorded 8-agent live multi-provider swarm trace (or run an offline 8-agent HTTP rehearsal):
python3 -B -m ecs swarm-replay
python3 -B -m ecs swarm-replay --live-rehearsal

# Inspect server-side chained SHA-256 KV block reuse & fleet cost savings:
# POST /v1/slabs/{slab_id}/kv-plan  {"turns_per_day": 50000}
```
