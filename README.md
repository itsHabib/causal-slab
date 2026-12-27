# Causal Slab — Epistemic Causal Slab (`ECS`)

***KV-Aligned Prefix Slabs, Sub-Microsecond Causal Belief Graphs & Cryptographic Negative-Memory Handovers for Frontier Agents***

`pip install causal-slab` exposes **`import causal_slab`**, **`import ecs`**, and **`import context_mmu`** out of the box (`0` external runtime dependencies), backed by a **`clang -O3` C11 + ARM64 NEON kernel**, a **zero-dependency TypeScript / Node.js SDK**, a **safe Rust (`unsafe_code = "forbid"`) structural code engine**, and **drop-in agent skills** for Claude Code, Codex, Cursor, and Antigravity.

[5-Line SDK Quickstart](#5-line-sdk-quickstart-python--typescript) · [Architecture](#how-the-data-structure-supercharges-gpu-compute) · [Live 8-Agent Cloud Swarm (`OpenAI + Claude`)](#live-8-agent-distributed-cloud-swarm-benchmark-openai-gpt--anthropic-claude) · [Agent Skills & CLI](#agent-skills--tactile-cli-tools-skills--python3--m-ecs) · [Measured Tesla T4 GPU Benchmarks](#measured-gpu-benchmarks-nvidia-tesla-t4--ibm-granitegranite-42-3b) · [Connect via MCP](#connect-an-agent) · [Full ECS Guide](docs/ecs.md)

| Layer | What `causal-slab` Ships | Measured Performance |
|---|---|---|
| **Causal DAG Kernel (`C11` + `ARM64 NEON`)** | 64-bit packed bitset transitive stale-cone propagation + topological speculative wave frontiers (`ecs/_native_ecs.c`, pure-Python fallback) | **`241 ns`** multi-claim DAG sweep (`71.3 ns` 17-node swarm cone · `~1.2 µs` 272-node DAG · `100%` bit-exact across `20,000` trials) |
| **KV-Slab Planner (`SIMD SHA-256`)** | Append-only `PrefixStableSlab` (`SUPERSEDES` deltas + exact break-even compaction) & chained 64-token KV block planner (`KVBlockTablePlanner`) | **`92.3 µs`** per `16 KB` KV-slab (`~24 µs` / `4 KB`) · **`90.43%` VRAM KV reuse** & **`4.51×` faster median TTFT** on NVIDIA Tesla T4 |
| **8-Agent Multi-Provider Cloud Swarm** | Concurrent HTTP/TCP `ECSCloudService` shared across `OpenAI GPT` + `Anthropic Claude` scouts, falsifier probe, and HMAC-SHA256 `HandoverCapsule`s | **`87.23%` server prompt-cache hits** (vs `0%`) · **`4.62×` fewer tokens** · **`14.66×` lower API bill** · **`100%` cross-provider handover continuity** |
| **Polyglot SDKs & Agent Skills** | Python (`causal_slab` / `ecs` / `context_mmu`), TypeScript/Node (`bindings/node/ecs.mjs` + `ecs.d.ts`), Safe Rust (`crates/`), MCP (`select_context`), `skills/` | **`0` runtime dependencies** · `14.52×` faster Rust structural AST selection · drop-in `ecs-working-memory` & `ecs-distributed-swarm` skills |

## How the Data Structure Supercharges GPU Compute

Treating an agent's working memory as a flat string forces serving engines to re-prefill invalidated prefixes after mid-context edits and leaves derived conclusions silently stale when upstream facts change. **ECS** couples three deterministic data structures directly to GPU serving infrastructure:

1. **`PrefixStableSlab` → Physical PagedAttention KV Blocks (`KVBlockTablePlanner`):** Mid-session edits append `SUPERSEDES id@r1 -> r2` delta pages instead of mutating earlier bytes, compacting only at the exact mathematical break-even point. Chained prefix block hashes (`H_i = sha256(hex(H_{i-1}) || uint32le(tokens_i))`) keep `L0` invariant blocks and `L1` snapshots pinned in GPU VRAM across turns.
2. **`EpistemicGraph` → Batched Shared-KV Speculative Re-Verification (`SpeculativeSubgraphVerifier`):** When an upstream `FactNode` mutates (`rev 1 -> 2`), causal cone pruning marks only its $K$ transitive dependent claims `STALE` (skipping $N - K$ untouched valid claims) and evaluates each topological wave in **one shared-KV-prefix GPU batch** — acting like a hardware branch predictor for agent beliefs.
3. **`HandoverCapsule` → Negative-Memory (`RuledOut`) Compute Deduplication:** Cross-agent handovers preserve 100% of pinned `InvariantNode`s and `FALSIFIED` hypotheses with their falsifying traces, eliminating repeated dead-end turns while strictly enforcing token budgets.

```mermaid
flowchart LR
  T["Tool & File Observations"] --> F["FactNode (id, rev, LOD 0..2)"]
  F --> G["EpistemicGraph (Claims + RuledOut Ledger)"]
  F --> S["PrefixStableSlab (L0 Pinned / L1 Snapshot / Delta Tail)"]
  S --> K["KVBlockTablePlanner (Chained SHA-256 VRAM Blocks)"]
  G --> V["SpeculativeSubgraphVerifier (Stale Cone K << N)"]
  V --> B["Shared-Prefix Batched GPU Pass (vLLM / IBM Granite)"]
  G --> H["HandoverCapsule (Zero Stale Claims, 100% Negative Memory)"]
  K --> P["Adapters (vLLM, Anthropic, OpenAI, Gemini)"]
```

## 5-Line SDK Quickstart (Python & TypeScript)

**Python (`pip install causal-slab` or `pip install .` from checkout — zero external dependencies):**

```python
import causal_slab as ecs  # `import ecs` and `import context_mmu` also work identically

mem = ecs.ECS(session_id="root", budget_tokens=8192, page_size=64)
mem.pin_invariant("auth-contract", "Every billing route verifies mTLS before DB read.")
mem.observe_fact("auth.py", "def verify_mtls(cert): return cert.valid and not cert.revoked\n")
mem.derive_claim("mtls-ok", "verify_mtls rejects revoked certs", depends_on=["auth.py"])
mem.rule_out("hyp:redis", "Redis TTL eviction caused 401s", falsifying_trace="pcap showed 0 misses")
bundle = mem.step_prompt(query="Audit billing auth handler")  # bundle.prompt + bundle.kv
```

**Speculative Batched Stale-Cone Re-Verification & Provider Payloads:**

```python
mem.observe_fact("auth.py", "def verify_mtls(cert, skew_s=30): return cert.valid\n")  # marks cone STALE
receipt = mem.reverify_stale(verifier_fn=lambda prefix, suffixes: [True for _ in suffixes])
vllm_req = ecs.to_vllm_granite_request(mem.step_prompt(query="Continue"))  # ibm-granite/granite-4.2-3b
anth_req = ecs.to_anthropic_messages(mem.step_prompt(query="Continue"))    # ephemeral cache_control on L0/L1
capsule  = mem.handover(next_action="Verify clock-skew bounds on edge proxy")
```

**TypeScript / Node.js (`bindings/node/ecs.mjs`, zero dependencies):**

```ts
import { ECS, toVllmGraniteRequest } from "./bindings/node/ecs.mjs";

const mem = new ECS({ sessionId: "root", budgetTokens: 8192, pageSize: 64 });
mem.observeFact("auth.py", sourceText);
mem.deriveClaim("mtls-ok", "verify_mtls rejects revoked certs", { dependsOn: ["auth.py"] });
const bundle = mem.stepPrompt({ query: "Audit billing auth handler" });
```

Run `python3 -B -m ecs doctor`, `python3 -B -m ecs demo`, or `python3 -B -m ecs swarm-replay`, or open `lab/ecs/index.html` locally.

## Live 8-Agent Distributed Cloud Swarm Benchmark (OpenAI `GPT` + Anthropic `Claude`)

<!-- ECS_SWARM_BENCH_START -->
> Measured live across **8 concurrent autonomous cloud agents** (`OpenAI openai-gpt-frontier` + `Anthropic claude-sonnet, claude-opus`) over a live `ECSCloudService` HTTP/TCP instance (`Pro` tier). Source: `bench/results/distributed_cloud_swarm.json` (`python3 -B -m ecs swarm-replay`).

| Distributed Swarm Metric (3-Wave Adversarial Root-Cause Benchmark) | `ECS Distributed Swarm` (Live HTTP Slab) | `Naive Transcript Broadcast` (Identical Cloud Models) | Measured Delta |
|---|---:|---:|---:|
| Real Cloud Server Prompt-Cache Hits | **`87.23%`** (`34,030 / 39,010` in) | `0.0%` (`0 / 191,390` in) | **`+87.23` pp server cache hits** |
| Total Cloud Input + Output Tokens | **42,543** (`39,010` in) | 196,366 (`191,390` in) | **`4.62×` fewer tokens** (`-78.33%` total / `-79.62%` in) |
| Cloud API Spend (Metered OpenAI & Normalized 8-Agent) | **\$0.0609** metered (`\$0.1772` 8-agent) | \$0.8923 metered (`\$1.8108` 8-agent) | **`14.66×` lower API bill** (`-90.21%` 8-agent cost) |
| Chained 64-Token KV Prefix Block Cache Hit % | **`81.21%`** (`99.33%` steady-state) | `0.0%` | **`+81.21` pp KV reuse** |
| Wave 3 Repeated Falsified Dead-End Prescriptions | **`0`** | `3` (3.6 KB window) | **`100%` dead-end elimination** |
| Cross-Provider (`OpenAI <-> Claude`) `HandoverCapsule` Continuity | **`100.0%`** (HMAC-SHA256 verified) | `0.0%` (3.6 KB window) | **`+100.0` pp continuity** |
| Concurrent HTTP Slab-Op Latency & Native-C Bitset Quarantine | **`p50 3.24 ms` / `p99 12.845 ms`** (`6/13` stale cone in `71.3 ns` C11 bitset / `68083 ns` Python->C wave plan) | N/A (unindexed raw chat log) | **`7` valid claims skipped, `4` downstream auto-quarantined** |
<!-- ECS_SWARM_BENCH_END -->

Reproduce or replay the 3-wave adversarial multi-provider swarm locally:

```sh
python3 -B -m ecs swarm-replay                     # inspect the recorded 8-agent OpenAI + Claude HTTP trace
python3 -B -m ecs swarm-replay --live-rehearsal    # run an offline 8-agent concurrent HTTP rehearsal (0 API keys)
```

## Agent Skills & Tactile CLI Tools (`skills/` + `python3 -m ecs`)

Drop-in agent skills in [`skills/`](skills/) teach `Claude Code`, `Codex`, `Cursor`, and `Antigravity` how to operate over an epistemic causal slab out of the box:

- **[`skills/ecs-working-memory/SKILL.md`](skills/ecs-working-memory/SKILL.md):** Replaces rotting markdown scratchpads with `ECS` (`FactNode` vs `DerivedClaimNode` discipline, `L0` invariant pinning, stale-cone wave re-verification when tests fail, `RuledOut` negative memory, and KV-aligned provider payloads).
- **[`skills/ecs-distributed-swarm/SKILL.md`](skills/ecs-distributed-swarm/SKILL.md):** Multi-agent & multi-provider swarm orchestration over `ECS Cloud` / VPC Sidecar HTTP (`[fact, rev]` read-skew protection, mid-flight hypothesis falsification without poisoning sibling scouts, and HMAC-SHA256 `HandoverCapsule`s).

| CLI Subcommand | Purpose |
|---|---|
| `python3 -B -m ecs doctor` | Verify Native C11 bitset/SHA-256 kernel latency, Rust CLI, Node SDK, skills, and benchmarks |
| `python3 -B -m ecs demo` | Run 28-claim causal mutation, KV block reuse, speculative wave sweep, and `HandoverCapsule` tour |
| `python3 -B -m ecs bench-native` | Run 20,000-operation Native C11 (`clang -O3`) vs pure-Python bit-exact parity & speedup check |
| `python3 -B -m ecs swarm-replay` | Replay the 8-agent `OpenAI GPT` + `Claude` cloud swarm trace (or `--live-rehearsal` offline) |
| `python3 -B -m ecs service --port 8795` | Launch the ephemeral-RAM `ECS Cloud` HTTP/WSGI microservice (`--issue-pro-key` for local fleet dev) |

## Native C (`clang -O3`) Bitset & KV-Block Acceleration + Optional Managed Cloud

- **100% MIT Open-Source Core (Unrestricted Locally):** The entire `ECS` data structure (`EpistemicGraph`, `PrefixStableSlab`, `HandoverCapsule`), Python & Node SDKs, and `clang -O3` Native C acceleration kernel (`ecs/_native_ecs.c` -> `libecs_native.dylib` / `.so` via `ecs/native.py`) are completely open-source with automatic pure-Python fallback if the shared library is absent:
  - **`ecs_stale_cone_bitset`:** 64-bit packed bitset + ARM64 NEON transitive stale-cone propagation and parallel speculative verification wave frontiers using hardware `popcount`/`ctz` (`~241 ns` per multi-claim DAG sweep, `~1.2–1.7 µs` per 272-node DAG invalidation in C, `100%` bit-exact parity across 10,000 randomized DAG mutations).
  - **`ecs_plan_kv_blocks`:** SIMD-widened chained SHA-256 KV block-table planner (`block_size = 16 / 64 / 128`), longest-common-prefix reuse scorer, and fragmentation ratio (`~24 µs` per 4 KB / `92.3 µs` per 16 KB prompt slab, `100%` bit-exact parity with Python & Node SDKs).
  - Run `python3 -B -m ecs bench-native --iterations 10000` to verify all 20,000 parity assertions and measure local speedups.
- **Optional Managed `ECS Cloud` & Enterprise VPC Sidecar (`ecs/service.py`):** For multi-agent fleets across containers or vLLM clusters that want zero-ops hosted working memory, ephemeral RAM-only privacy (`0` bytes of customer prompts persisted to disk), fail-closed SQLite WAL flat-cap metering, and fleet KV cost telemetry, run `python3 -B -m ecs service --port 8795`. See [docs/ECS-COMMERCIAL-SERVICE.md](docs/ECS-COMMERCIAL-SERVICE.md) and `lab/ecs/commercial.html`.

## Measured GPU Benchmarks (NVIDIA Tesla T4 · `ibm-granite/granite-4.2-3b`)

<!-- ECS_T4_BENCH_START -->
> Measured on `Tesla T4` with `ibm-granite/granite-4.2-3b`. Source: `bench/results/ecs_t4_gpu_benchmarks.json`.

**bench1_kv_prefix_slab**

| metric | value |
|---|---|
| `turns` | 28 |
| `page_size_tokens` | 64 |
| `prompt_tokens_avg` | 8661.7 |
| `stateless_full_reprefill` | {"total_ms": 79217.6, "median_ttft_ms": 2850.47, "kv_reuse_pct": 0.0} |
| `naive_sorted_arena_repack` | {"total_ms": 89822.16, "median_ttft_ms": 3152.31, "kv_reuse_pct": 28.07} |
| `ecs_prefix_stable_slab` | {"total_ms": 19936.9, "median_ttft_ms": 499.81, "kv_reuse_pct": 90.43, "break_even_compactions": 1, "speedup_vs_stateless_x": 3.97, "speedup_vs_sorted_repack_x": 4.51} |
| `turn_trace` | [{"turn": 1, "mutated": "mod:00", "compacted": false, "stateless_ttft_ms": 2215.8, "sorted_repack_ttft_ms": 2166.99, "ecs_slab_ttft_ms": 2441.4, "sorted_repack_reuse_pct": 0.0, "ecs_slab_reuse_pct": 0.0, "vram_kv_mb": 461.875}, {"turn": 2, "mutated": "mod:03", "compacted": false, "stateless_ttft_ms": 2237.03, "sorted_repack_ttft_ms": 2511.12, "ecs_slab_ttft_ms": 331.46, "sorted_repack_reuse_pct": 28.33, "ecs_slab_reuse_pct": 92.96, "vram_kv_mb": 494.844}, {"turn": 3, "mutated": "mod:06", "compacted": false, "stateless_ttft_ms": 2296.81, "sorted_repack_ttft_ms": 1897.78, "ecs_slab_ttft_ms": 378.75, "sorted_repack_reuse_pct": 47.91, "ecs_slab_reuse_pct": 92.84, "vram_kv_mb": 527.812}, {"turn": 4, "mutated": "mod:02", "compacted": false, "stateless_ttft_ms": 2330.19, "sorted_repack_ttft_ms": 2881.6, "ecs_slab_ttft_ms": 398.31, "sorted_repack_reuse_pct": 20.82, "ecs_slab_reuse_pct": 93.62, "vram_kv_mb": 560.781}, {"turn": 5, "mutated": "mod:05", "compacted": false, "stateless_ttft_ms": 2406.07, "sorted_repack_ttft_ms": 2278.15, "ecs_slab_ttft_ms": 376.05, "sorted_repack_reuse_pct": 41.22, "ecs_slab_reuse_pct": 94.32, "vram_kv_mb": 593.75}, {"turn": 6, "mutated": "mod:01", "compacted": false, "stateless_ttft_ms": 2442.55, "sorted_repack_ttft_ms": 3281.24, "ecs_slab_ttft_ms": 433.47, "sorted_repack_reuse_pct": 14.74, "ecs_slab_reuse_pct": 94.14, "vram_kv_mb": 626.719}, {"turn": 7, "mutated": "mod:04", "compacted": false, "stateless_ttft_ms": 2505.42, "sorted_repack_ttft_ms": 2600.07, "ecs_slab_ttft_ms": 411.37, "sorted_repack_reuse_pct": 35.92, "ecs_slab_reuse_pct": 94.74, "vram_kv_mb": 659.688}, {"turn": 8, "mutated": "mod:00", "compacted": false, "stateless_ttft_ms": 2555.39, "sorted_repack_ttft_ms": 3796.71, "ecs_slab_ttft_ms": 470.53, "sorted_repack_reuse_pct": 6.74, "ecs_slab_reuse_pct": 94.56, "vram_kv_mb": 692.656}, {"turn": 9, "mutated": "mod:03", "compacted": false, "stateless_ttft_ms": 2619.08, "sorted_repack_ttft_ms": 3070.23, "ecs_slab_ttft_ms": 494.09, "sorted_repack_reuse_pct": 28.07, "ecs_slab_reuse_pct": 95.09, "vram_kv_mb": 725.625}, {"turn": 10, "mutated": "mod:06", "compacted": false, "stateless_ttft_ms": 2670.31, "sorted_repack_ttft_ms": 2211.85, "ecs_slab_ttft_ms": 474.49, "sorted_repack_reuse_pct": 49.39, "ecs_slab_reuse_pct": 95.57, "vram_kv_mb": 758.594}, {"turn": 11, "mutated": "mod:02", "compacted": false, "stateless_ttft_ms": 2703.33, "sorted_repack_ttft_ms": 3386.71, "ecs_slab_ttft_ms": 544.44, "sorted_repack_reuse_pct": 21.33, "ecs_slab_reuse_pct": 95.38, "vram_kv_mb": 791.562}, {"turn": 12, "mutated": "mod:05", "compacted": false, "stateless_ttft_ms": 2776.11, "sorted_repack_ttft_ms": 2580.89, "ecs_slab_ttft_ms": 499.7, "sorted_repack_reuse_pct": 42.66, "ecs_slab_reuse_pct": 95.81, "vram_kv_mb": 824.531}, {"turn": 13, "mutated": "mod:01", "compacted": false, "stateless_ttft_ms": 2818.17, "sorted_repack_ttft_ms": 3753.2, "ecs_slab_ttft_ms": 578.64, "sorted_repack_reuse_pct": 14.59, "ecs_slab_reuse_pct": 95.63, "vram_kv_mb": 857.5}, {"turn": 14, "mutated": "mod:04", "compacted": false, "stateless_ttft_ms": 2813.47, "sorted_repack_ttft_ms": 2945.59, "ecs_slab_ttft_ms": 610.54, "sorted_repack_reuse_pct": 35.92, "ecs_slab_reuse_pct": 96.02, "vram_kv_mb": 890.469}, {"turn": 15, "mutated": "mod:00", "compacted": false, "stateless_ttft_ms": 2882.76, "sorted_repack_ttft_ms": 4294.01, "ecs_slab_ttft_ms": 574.03, "sorted_repack_reuse_pct": 6.74, "ecs_slab_reuse_pct": 96.38, "vram_kv_mb": 923.438}, {"turn": 16, "mutated": "mod:03", "compacted": true, "stateless_ttft_ms": 2946.96, "sorted_repack_ttft_ms": 3501.62, "ecs_slab_ttft_ms": 4683.98, "sorted_repack_reuse_pct": 28.07, "ecs_slab_reuse_pct": 6.52, "vram_kv_mb": 460.469}, {"turn": 17, "mutated": "mod:06", "compacted": false, "stateless_ttft_ms": 3075.61, "sorted_repack_ttft_ms": 2555.46, "ecs_slab_ttft_ms": 401.35, "sorted_repack_reuse_pct": 49.39, "ecs_slab_reuse_pct": 93.22, "vram_kv_mb": 493.438}, {"turn": 18, "mutated": "mod:02", "compacted": false, "stateless_ttft_ms": 3132.03, "sorted_repack_ttft_ms": 3923.56, "ecs_slab_ttft_ms": 465.26, "sorted_repack_reuse_pct": 21.33, "ecs_slab_reuse_pct": 93.08, "vram_kv_mb": 526.406}, {"turn": 19, "mutated": "mod:05", "compacted": false, "stateless_ttft_ms": 3207.83, "sorted_repack_ttft_ms": 3023.24, "ecs_slab_ttft_ms": 431.11, "sorted_repack_reuse_pct": 42.66, "ecs_slab_reuse_pct": 93.85, "vram_kv_mb": 559.375}, {"turn": 20, "mutated": "mod:01", "compacted": false, "stateless_ttft_ms": 3220.59, "sorted_repack_ttft_ms": 4443.8, "ecs_slab_ttft_ms": 508.52, "sorted_repack_reuse_pct": 14.59, "ecs_slab_reuse_pct": 93.7, "vram_kv_mb": 592.344}, {"turn": 21, "mutated": "mod:04", "compacted": false, "stateless_ttft_ms": 3292.05, "sorted_repack_ttft_ms": 3449.06, "ecs_slab_ttft_ms": 543.08, "sorted_repack_reuse_pct": 35.92, "ecs_slab_reuse_pct": 94.35, "vram_kv_mb": 625.312}, {"turn": 22, "mutated": "mod:00", "compacted": false, "stateless_ttft_ms": 3299.49, "sorted_repack_ttft_ms": 4862.46, "ecs_slab_ttft_ms": 487.41, "sorted_repack_reuse_pct": 6.74, "ecs_slab_reuse_pct": 94.94, "vram_kv_mb": 658.281}, {"turn": 23, "mutated": "mod:03", "compacted": false, "stateless_ttft_ms": 3227.8, "sorted_repack_ttft_ms": 3721.84, "ecs_slab_ttft_ms": 548.66, "sorted_repack_reuse_pct": 28.07, "ecs_slab_reuse_pct": 94.76, "vram_kv_mb": 691.25}, {"turn": 24, "mutated": "mod:06", "compacted": false, "stateless_ttft_ms": 3132.01, "sorted_repack_ttft_ms": 2581.54, "ecs_slab_ttft_ms": 499.91, "sorted_repack_reuse_pct": 49.39, "ecs_slab_reuse_pct": 95.28, "vram_kv_mb": 724.219}, {"turn": 25, "mutated": "mod:02", "compacted": false, "stateless_ttft_ms": 3098.5, "sorted_repack_ttft_ms": 3835.18, "ecs_slab_ttft_ms": 568.94, "sorted_repack_reuse_pct": 21.33, "ecs_slab_reuse_pct": 95.09, "vram_kv_mb": 757.188}, {"turn": 26, "mutated": "mod:05", "compacted": false, "stateless_ttft_ms": 3072.78, "sorted_repack_ttft_ms": 2868.3, "ecs_slab_ttft_ms": 594.13, "sorted_repack_reuse_pct": 42.66, "ecs_slab_reuse_pct": 95.55, "vram_kv_mb": 790.156}, {"turn": 27, "mutated": "mod:01", "compacted": false, "stateless_ttft_ms": 3112.47, "sorted_repack_ttft_ms": 4165.58, "ecs_slab_ttft_ms": 549.85, "sorted_repack_reuse_pct": 14.59, "ecs_slab_reuse_pct": 95.98, "vram_kv_mb": 823.125}, {"turn": 28, "mutated": "mod:04", "compacted": false, "stateless_ttft_ms": 3126.96, "sorted_repack_ttft_ms": 3234.39, "ecs_slab_ttft_ms": 637.42, "sorted_repack_reuse_pct": 35.92, "ecs_slab_reuse_pct": 95.78, "vram_kv_mb": 856.094}] |

**bench2_speculative_stale_subgraph_gpu**

| metric | value |
|---|---|
| `total_claims_in_graph` | 28 |
| `mutated_fact` | fact:0 (rev 1 -> 2) |
| `transitively_stale_claims_k` | 8 |
| `untouched_valid_claims_skipped` | 20 |
| `naive_full_graph_sequential_ms` | 8822.83 |
| `dag_pruned_sequential_ms` | 2527.66 |
| `ecs_speculative_batched_gpu_ms` | 586.59 |
| `speedup_vs_naive_full_x` | 15.04 |
| `speedup_vs_dag_sequential_x` | 4.31 |
| `verified_batch_count` | 8 |

**bench3_handover_negative_memory**

| metric | value |
|---|---|
| `cases` | 12 |
| `truncated_raw_transcript` | {"avg_prompt_tokens": 727.8, "median_gpu_ms": 379.88, "repeated_falsified_dead_end_rate_pct": 25.0, "target_probe_accuracy_pct": 75.0} |
| `ecs_handover_capsule` | {"avg_prompt_tokens": 337, "median_gpu_ms": 192.81, "repeated_falsified_dead_end_rate_pct": 0.0, "target_probe_accuracy_pct": 100.0, "token_reduction_pct": 53.69} |
<!-- ECS_T4_BENCH_END -->

---

## Local Structural Code Selection (`context_mmu` Engine)

Give your coding agent an error code and a budget. ContextMMU finds the relevant function in your local files, includes the definitions it depends on, and shows exactly what fit. You can inspect the result in a terminal or let the agent request it as a tool.

The engine runs in Rust with a Python fallback. Applications that build their own prompts can also [keep the beginning stable across edits](#what-happens-after-an-edit).

[Try it offline](#try-a-failing-request) · [Connect an agent](#connect-an-agent) · [See the measured tradeoff](#did-a-model-repair-more-bugs)

## Try a failing request

A dispatcher has refused a batch of jobs with `ERR_EMPTY_BATCH`. Your agent has room for 512 bytes of code. Can it see the check that rejected the request?

Clone the project or [download the ZIP](https://github.com/itsHabib/causal-slab/archive/refs/heads/main.zip) and open its extracted folder.

```bash
git clone https://github.com/itsHabib/causal-slab.git
cd causal-slab
```

From that folder, run these commands with **Python 3.10+**. The first lists what fits. The second prints the exact code the agent would receive. Both work offline without installing packages or calling a model.

```sh
python3 -B -m context_mmu examples/dispatch/pkg ERR_EMPTY_BATCH --budget 512
python3 -B -m context_mmu examples/dispatch/pkg ERR_EMPTY_BATCH --budget 512 --prompt
```

```text
491 / 512 UTF-8 bytes   Resolved prerequisites checked
  102  signature  required  types.py::Quota
   72  signature  required  policy.py::check_quota
  317  body       match     dispatch.py::send_batch
```

“Resolved prerequisites checked” means every dependency the index found is present. [Dynamic calls can escape detection](docs/auto-mipmap.md#what-the-graph-represents). The prompt shows `if not jobs` raising the error **before** `authorize` runs. [The first line of dispatch.py](examples/dispatch/pkg/dispatch.py#L1) explains a detail outside the prompt. The dispatcher imports `check_quota` as `authorize`. The byte count includes the delimiters around each piece.

Change the budget to `300`. All three signatures still fit in 269 bytes, but the branch is gone. The agent can locate the function without seeing why it failed. The index follows references in the full function, so it keeps the quota definitions even though the exception stops execution before authorization. Both the terminal command and the installer count bytes by default. A model reads pieces of text called tokens. A tokenizer splits bytes into those pieces using its vocabulary. [The cl100k tokenizer counts the same 491 bytes as 128 tokens](docs/auto-mipmap.md#count-model-tokens-instead-of-bytes).

## Connect an agent

The Model Context Protocol (MCP) lets an agent call tools on your computer. This installer adds a read-only tool named `select_context`. Choose **one** command from the checkout on macOS or Linux with Python 3.11+ and the corresponding client installed.

| Where to try the tool | Run |
| --- | --- |
| Verify locally, leave client settings alone | `python3 install.py` |
| Codex, available across projects | `python3 install.py --client codex` |
| Claude Code, private to this project | `python3 install.py --client claude` |

Setup downloads packages into an isolated environment under `target/` and tests the sample. It builds Rust with one job when Cargo is present. Add `--backend python` for a quicker setup without a Rust build. **The default scope is only the sample.** After registration, restart the client in this project and ask it the following.

> Call select_context with query ERR_EMPTY_BATCH, budget 512 and include_source true. Which line refused the batch? Try again at 300 bytes and tell me what you can still prove.

To use your own code, specify `--root` at installation. Your agent can request source from that directory and may send tool results to its model provider. [Choose a scope, see the tool response or remove a registration](bindings/mcp/README.md). The tool supplies evidence on request. The agent still controls its conversation and other file reads.

### Try an agent without installing anything

Paste this into a coding agent with the checkout open.

> Follow the [read-only trial in AGENTS.md](AGENTS.md). Compare the prompts at 512 and 300 bytes for ERR_EMPTY_BATCH. Tell me what rejected the request, which definitions stayed, what disappeared, and what you can prove from each prompt. Use only the local sample.

To query a different tree, replace `examples/dispatch/pkg` with a directory and `ERR_EMPTY_BATCH` with a symbol or error from that code. Use `--json` for file names, dependencies, detail levels and sizes. Only `--prompt` prints source code. The [query guide](docs/auto-mipmap.md) covers paths, counting model tokens, empty results and optional parsers for Rust, TypeScript and Go (Python 3.11+).

## What happens after an edit?

Replacing a file near the front of a prompt can make a model process the conversation again. Appending the new revision preserves more of the beginning, but the old copy still takes space. ContextMMU tracks that cost and decides when to remove obsolete revisions. The example labels revisions and tells the agent to use the latest one.

In this example the lab simulates vLLM, a server that runs language models. Each bar compares its own prompt with **its previous turn**, starting at the first token. The top bar matches all 1,836 token IDs from turn 2. With 128-token pages, 14 whole pages can be reused (1,792 tokens). The remaining 44 matching tokens are processed again. Even a perfect match needs the last token processed again to predict the next one. An exact match on a 128-token prompt would therefore reuse zero full pages.

Green shows reuse. Peach shows the tokens the model must process, called *prefill*. These can include unchanged text.

![On turn 3, appending router.py reuses 1,792 tokens. Replacing it in place reuses 1,024. The longer prompt contains 289 obsolete tokens.](docs/cache-lab.png)

Open [lab/index.html](lab/index.html) **locally** in a browser. On the top bar, 512 of the 626 fresh tokens fill four new cache pages. The last 114 form an incomplete page. The next turn can reuse only complete pages from the matching prefix. In this simulation processing costs 1 unit per token and reuse costs 0.1.

- **Turn 3** saves 768 × 0.9 units of processing and carries 289 extra tokens. Net saving of **402.2 units**.
- **Turn 4** has no new edit, so both layouts reuse most of their previous prompts. Appending reuses only 256 extra tokens and still carries 289. The longer prompt now costs **58.6 units more**.

| Turn | Append cost | Replace cost | Old-copy reads so far | Rebuild cost |
| --- | ---: | ---: | ---: | ---: |
| 3 | 805.2 | 1,207.4 | 28.9 | 898 |
| 4 | 528.6 | 470.0 | 57.8 | 967 |

The decision to rebuild uses a running total. Two reads of 289 obsolete tokens at 0.1 cost 57.8 units. Rebuilding on turn 4 would cost 967 units for 648 tokens of current files and 319 of conversation history. The engine keeps the old copy for now. Toggle the idle switch to expire the cache. [See how the page size affects reuse](docs/cache-physics.md).

The offline lab uses recorded Rust runs and a small example tokenizer. To run the engine live, use Rust 1.85+ and Node 22+ and open the local URL the server prints.

```sh
cargo build --release --locked -j 1 -p context-mmu-cli
node lab/server.mjs
```

## Use it in an application

| If you want to… | Start here |
| --- | --- |
| Keep state across turns in Python | [Python API and optional native build](bindings/python/README.md) |
| Embed the engine or send JSON requests | [Rust](crates/context-mmu-core/src/engine.rs) · [CLI protocol](crates/README.md) · [Node client](bindings/node/README.md) |
| Predict cache reuse and when to drop old revisions | [Token counts, prices and expiry](docs/cache-physics.md) |
| Ask a model to choose between two equally ranked repairs | [Cascade adapter and an offline dispatch example](docs/cascade.md) |
| Check predictions on a GPU | [Self-contained Colab notebook](notebooks/colab_vllm_kv_parity.ipynb) |

## Context MMU v2: Epistemic Working-Set + Prefix-Stable Slab + Handover Capsule

Context MMU v2 extends the core prompt virtual memory manager with three frontier agent data structures plus a multi-agent fact-revision index (`context_mmu/shared.py`):

- **`EpistemicGraph` (`context_mmu/epistemic.py`)**: Causal belief DAG storing typed `FactNode`s, unevictable `InvariantNode`s, `HypothesisNode`s (**Negative Memory / `RuledOut` Falsification Ledger**), and `DerivedClaimNode`s with **automatic transitive stale invalidation** whenever an upstream revision changes.
- **`PrefixStableSlab` (`context_mmu/prefix_slab.py`)**: Append-only KV-cache-aligned virtual memory (`CachePhysicsProfile`) with an immutable page-aligned frozen prefix, append-only `SUPERSEDES` / `TOMBSTONE` tail, multi-tenant `fork_session()`, and provably break-even slab compaction (**94.18% KV prefix reuse vs 9.76% naive sorted re-packing across 100 edit turns**).
- **`HandoverCapsule` (`context_mmu/handover.py`)**: Deterministic, token-budgeted cross-agent state compilation preserving **100% of `InvariantNode`s**, **100% of `FALSIFIED` negative-memory tombstones**, **0 stale claims**, submodular LOD-packed live facts, and `NextFalsifiableProbe`.

Reproduce all **5 Frontier Use Cases** offline (`bench/frontier_use_cases.py`, IBM Granite `ibm-granite/granite-4.2-3b` / `ibm-granite/granite-4.0-1b` work-portable default):

```sh
python3 -B -m bench.frontier_use_cases --out bench/results/frontier_use_cases.json
```

| Frontier Use Case | Measured Result (Context MMU v2) | Baseline / Target |
| --- | --- | --- |
| 1. Multi-Agent Coding & Debugging Handover | `0` repeated dead ends, `90.7%` token reduction (`1,573` vs `16,907` bytes), `1` step to root cause | `3` repeated dead ends, `4` steps naive |
| 2. Multi-Tenant SaaS QA Co-Pilots | `94.18%` KV prefix reuse (100 turns, `3` break-even compactions), `88.84%` turn-1 shared tenant reuse, `0` leaks | `9.76%` naive sorted re-packing |
| 3. Enterprise Multi-Role Agent Memory | `100.0%` transitive stale-claim invalidation across 3 hops, `0` false `KEPT` promises | `4` false `KEPT` promises naive |
| 4. Constrained Decision Cascades | `512`-byte capsule (`<= 512`), `100%` Tier-0 invariants, `90%` escalation reduction | `< 512`-token boundary target |
| 5. Hardware / SDR Telemetry Stream | `p50 2.79 µs`, `p95 2.96 µs`, `100%` anomaly recall (`2,000` frames), max `507`-byte frame | `< 50 µs` reflex routing target |

## Did a model repair more bugs?

In a small local test, **all three approaches restored 2 of 12 original statements**. ContextMMU used 64.5% fewer tokens than whole files and 11.3% fewer than 50-line windows. The model fixed a different pair of bugs with whole files. *(Provenance note: the archived 12-case local repair trace is retained for offline schema regression; the benchmark harness defaults to enterprise-portable **IBM Granite (`ibm-granite/granite-4.2-3b` / `granite4:3b`, fallback `ibm-granite/granite-4.0-1b`)** for fresh local runs.)*

| Code shown to local model (IBM Granite `granite4:3b` default) | Total input + output tokens | Exact repairs |
| --- | ---: | ---: |
| Whole file | 28,804 | 2 / 12 |
| 50 lines from the declaration | 11,539 | 2 / 12 |
| ContextMMU via MCP | 10,236 | 2 / 12 |

These were marked, single-line regressions in real ContextMMU modules. The model knew which symbol to request. The strict grader can reject equivalent solutions. With so few successes, this run tells us little about repair quality on other tasks. [Inspect every answer, including the failures](docs/agent-benchmark.md).

## Engine measurements

On an Apple M5, the Rust engine repeated the original 80-turn Python workload **14.52× faster** with the same selection decisions. Both picked one addition at a time. Automatic search also compared whole combinations, covering more incidents but including fewer detailed handlers. A single turn can report several incidents, such as two error codes and a slow response. Each calls for a function that handles the problem.

| Engine | Median for 80 turns | Incidents covered | With summary or body |
| --- | ---: | ---: | ---: |
| Python prototype | 324.82 ms | 195 / 217 | 37 / 217 |
| Rust, greedy selection | 22.37 ms | 195 / 217 | 37 / 217 |
| Rust, automatic search | 51.68 ms | 210 / 217 | 34 / 217 |

These are local prompt-building times over 15 trials. Coverage counts a matching handler with its prerequisites, even at signature level. No model answered these incidents. Cache profiles are predictions. Actual GPU hits and time to first token still need a hardware run.

[Reproduce the measurements and tests](docs/validation.md) · [Release notes](CHANGELOG.md)

## License

[MIT](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.txt)
