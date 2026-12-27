# ECS Open-Core & Commercial Cloud Strategy (`ECS Cloud` + `Enterprise VPC Sidecar`)

This is a deployment proposal. Prices and projections are examples. See the [current local storage modes](ecs.md#run-the-http-service) before enabling persistence.

> **Core Product Principle — Make the Open-Source Engine Undeniably Great First:**
> The entire **ECS (`Epistemic Causal Slab`)** data structure (`EpistemicGraph`, `PrefixStableSlab`, `HandoverCapsule`), Python & Node/TypeScript SDKs (`import ecs`, `@ecs-sdk/core`), provider adapters, and `clang -O3` Native C acceleration kernel (`ecs/_native_ecs.c` -> `libecs_native.dylib` / `.so`) are **100% MIT Open-Source and completely unrestricted locally**. There is zero local feature crippling, zero telemetry phone-home, and zero paywall in the local SDK.
>
> Commercialization sits strictly at the **Managed Multi-Agent Infrastructure Layer** (`ecs/service.py` + Enterprise VPC Sidecar) for engineering teams running distributed agent fleets across containers, serverless workers, and vLLM GPU clusters who want hosted cross-agent working memory, zero-ops KV prefix routing, and fleet cost telemetry without building stateful memory servers themselves.

---

## 1. Why AI Engineering Teams Pay for ECS

Multi-turn coding, research, and operations agents re-send an 8k–32k token working context on every step. Without ECS, production fleets hit three compounding taxes:

1. **Broken KV-Cache Prefixes (`28.1%` vs `90.4%` KV Reuse):** Naive sorted context repacking overwrites mutated files near the front of the prompt, invalidating downstream chained KV pages (`H_i = sha256(H_{i-1} || block_i)`). ECS freezes `L0`/`L1` pages and appends compact `SUPERSEDES` deltas until exact mathematical break-even compaction, delivering **`90.43%` KV prefix reuse** and **`4.51x` faster median TTFT** (`3,152.3 ms -> 499.8 ms` measured on NVIDIA Tesla T4 with `ibm-granite/granite-4.2-3b`).
2. **Stale Conclusions & Full-Graph Re-Checks (`15.04x` Speculative Speedup):** When one upstream file or tool output changes, flat prompt histories cannot distinguish fresh conclusions from invalidated ones. ECS's 64-bit Native C bitset DAG (`ecs_stale_cone_bitset`) isolates the exact transitive stale cone in **`~1.7 µs`** (272-node DAG) and batches re-verification in topological waves sharing a single frozen KV prefix (`8,822.8 ms -> 586.6 ms`, **`15.04x` speedup** on Tesla T4).
3. **Repeated Dead Ends Across Subagents (`53.7%` Fewer Handover Tokens, `0%` Repeated Dead Ends):** Truncated raw transcripts drop earlier failed attempts, causing downstream agents to repeat falsified fixes `25%` of the time. ECS's `HandoverCapsule` preserves `100%` of pinned invariants and the `RuledOut` negative-memory ledger while cutting handover prompt tokens by **`53.69%`**.

### Fleet Prefill Cost Savings Example (`50,000` 16k-Token Turns / Day · `24.58B` Input Tokens / Month)

| Serving Stack | Stateless Full Re-Prefill | Naive Sorted Arena Repack (`28.1%` hit) | ECS Prefix-Stable Slab (`90.4%` hit) | Monthly Savings with ECS |
|---|---:|---:|---:|---:|
| **Anthropic Claude Prompt Caching** | \$73,728 / mo | \$55,103 / mo | **\$14,342 / mo** | **\$40,761 – \$59,386 / mo (`74.0% – 80.5%`)** |
| **OpenAI GPT Prefix Caching** | \$61,440 / mo | \$48,505 / mo | **\$19,770 / mo** | **\$28,735 – \$41,670 / mo (`59.2% – 67.8%`)** |
| **Google Gemini Context Caching** | \$30,720 / mo | \$24,253 / mo | **\$9,885 / mo** | **\$14,368 – \$20,835 / mo (`59.2% – 67.8%`)** |
| **Self-Hosted vLLM Cluster (GPU Equiv.)** | \$19,661 / mo | \$14,694 / mo | **\$3,742 / mo** | **\$10,952 – \$15,919 / mo (`74.5% – 81.0%`)** |

---

## 2. Two-Pronged Commercial Offering

```mermaid
flowchart LR
  subgraph OSS["MIT Open-Source Core (100% Unrestricted Locally)"]
    SDK["ecs Python & @ecs-sdk/core Node SDKs"]
    C["libecs_native (clang -O3 bitset + SIMD SHA-256)"]
    SDK --> C
  end

  subgraph CLOUD["1. ECS Cloud API ($0 Trial -> $39 Builder -> $299 Fleet)"]
    GW["Fail-Closed SQLite WAL Flat-Cap Gateway"]
    RAM["Ephemeral RAM-Only Slabs (Zero Disk Persistence)"]
    ADP["Anthropic / OpenAI / Gemini Prompt-Cache Router"]
    GW --> RAM --> ADP
  end

  subgraph VPC["2. ECS Native VPC Sidecar ($999+/mo Enterprise Binary)"]
    SC["Zero-Hop Native C/Rust Kubernetes Sidecar"]
    VLLM["vLLM PagedAttention KV Block-Hash Router"]
    HC["HMAC-Signed Multi-Agent HandoverCapsule Bus"]
    SC --> VLLM
    SC --> HC
  end

  OSS -. "powers" .-> CLOUD
  OSS -. "powers" .-> VPC
```

### Offering A: `ECS Cloud API` (Hosted Ephemeral Working-Memory & Prompt-Cache Router)

Drop-in HTTP/OpenAPI 3.1 service (`python3 -m ecs service --port 8795`) sitting between distributed agent workers and Anthropic / OpenAI / Gemini APIs:

- **Storage choice.** By default slab contents live in process memory. `--quota-db` persists quota state only. With `--db`, session state, including facts, prompts and traces, goes to a local plaintext SQLite journal. Do not use that mode for an ephemeral service.
- **Flat Hard Caps (`$0` Uncapped Overage Risk):** Every tier enforces an atomic `BEGIN IMMEDIATE` SQLite quota transaction that refuses traffic past its daily cap with HTTP `429`:
  - **`$0 / mo` Free Developer Trial (`ecs_trl_...`):** `250` slab ops/day flat cap, up to `32` claims/slab, Native-C stale-cone invalidation (`/ingest`), and provider-aligned prompt compilation (`/compile`). Pro endpoints return HTTP `402` without burning Trial quota.
  - **`$39 / mo` Builder (`ecs_pro_...`):** `50,000` slab ops/day flat cap, unlimited claims & causal DAG depth, parallel speculative wave planner (`/speculative-plan`), HMAC-signed cross-agent `HandoverCapsule` compilation (`/handover`), and exact KV block-hash + USD savings telemetry (`/kv-plan`).
  - **`$299 / mo` Agent Fleet (`ecs_pro_...`):** `500,000` slab ops/day flat cap, multi-worker shared tenant prefix forks, and fleet cache-hit observability.

### Offering B: `ECS Native Sidecar` (`$999+ / mo` Enterprise VPC Binary)

For enterprises running self-hosted open-weight models (`ibm-granite/granite-4.2-3b`, Llama, Mistral, etc.) on Kubernetes + vLLM inside private AWS/GCP/on-prem VPCs:

- **Zero-Network-Hop Native C/Rust Sidecar:** Co-located on the vLLM pod (`unix://` or loopback), executing 64-bit bitset stale-cone sweeps in **`~1.7 µs`** and SIMD-widened chained SHA-256 KV block hashing in **`~27 µs`** per 4 KB turn.
- **Direct vLLM PagedAttention Routing:** Emits exact `kv_block_hashes` and `cache_salt` metadata so cluster load balancers route each agent turn to the GPU replica already holding its frozen `L0`/`L1` KV pages in VRAM.
- **Cryptographically Signed Multi-Agent Handover Bus:** Compiles and verifies HMAC-SHA256 `HandoverCapsule` payloads across orchestrator -> coder -> verifier pods with guaranteed `0%` stale claim leakage and `100%` negative-memory preservation.

---

## 3. Running & Verifying Locally

```sh
# 1. Compile the Native C (-O3) acceleration kernel (transparently falls back to Python if absent)
clang -O3 -mcpu=native -shared -fPIC ecs/_native_ecs.c -o ecs/libecs_native.dylib

# 2. Run 20,000-operation Native C vs Pure Python bit-exact parity & speedup benchmark
python3 -B -m ecs bench-native --iterations 10000

# 3. Launch the ECS Cloud microservice on port 8795
python3 -B -m ecs service --host 127.0.0.1 --port 8795
```

Open the IP-lockdown thin commercial console (`engine-client.js <= 4,096 bytes`, zero client-side algorithms) at `lab/ecs/commercial.html` (static read-only fixture by default, or `?api=http://127.0.0.1:8795` for live daemon execution).
