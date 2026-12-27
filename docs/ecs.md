# ECS — Epistemic Causal Slab

***Versioned facts, causal claims, negative memory and a KV-stable prompt layout for agents.*** ECS is a Python and Node SDK over ContextMMU's `EpistemicGraph`, `PrefixStableSlab` and `HandoverCapsule`. `import context_mmu` keeps working unchanged.

## The problem it solves

An agent reads `auth.py`, concludes three things from it, and builds two more conclusions on top of those. Then `auth.py` changes. A flat prompt string cannot tell which conclusions are now wrong, so the agent either re-derives everything or keeps using stale beliefs. Re-sending the whole re-rendered context also moves bytes near the start of the prompt, so the serving stack recomputes KV cache it already had.

ECS keeps three structures and maps each onto the compute it saves:

1. **`PrefixStableSlab` → KV blocks.** Edits append `SUPERSEDES id@r1 -> r2` records instead of rewriting the prefix, and compaction runs only at the break-even point. `KVBlockTablePlanner` hashes the token IDs in fixed blocks (`H_i = sha256(H_{i-1} || block_i)`, the chained scheme prefix caches use) and reports which blocks a server could keep.
2. **`EpistemicGraph` → minimal re-verification.** A fact mutation marks only its transitive dependents `STALE`. `SpeculativeSubgraphVerifier` sends that cone as one shared fact/invariant prefix plus one short suffix per claim, one batch per topological wave, and re-pins verified claims to the new revisions.
3. **`HandoverCapsule` → no repeated dead ends.** Ruled-out hypotheses travel with their falsifying trace, so the next agent does not spend calls re-trying them.

```mermaid
flowchart LR
  T["Tool output (files, tests, queries)"] --> F["FactNode (id, rev)"]
  F --> G["EpistemicGraph (claims, hypotheses, ruled-out)"]
  F --> S["PrefixStableSlab (L0 / L1 / delta tail)"]
  S --> K["KVBlockTablePlanner (chained SHA-256 blocks)"]
  G --> V["SpeculativeSubgraphVerifier (stale cone, shared prefix)"]
  V --> B["Batch backend (vLLM, local, custom)"]
  G --> H["HandoverCapsule (next agent)"]
  K --> P["Provider adapters (vLLM, Anthropic, OpenAI, Gemini)"]
```

## Python quickstart

```python
import ecs
mem = ecs.ECS(session_id="root", budget_tokens=8192, page_size=64)
mem.observe_fact("auth.py", open("auth.py").read())
mem.derive_claim("claim:tokens", "check() rejects unsigned tokens", depends_on=["auth.py"])
bundle = mem.step_prompt(query="Why does login return 401?")
```

`bundle.prompt` is the text to send; `bundle.kv` holds the block hashes and reuse counts. Run `python3 -m ecs demo` for an end-to-end example with 28 claims.

## TypeScript quickstart

```ts
import { ECS } from "@ecs-sdk/core";
const mem = new ECS({ sessionId: "root", budgetTokens: 8192, pageSize: 64 });
mem.observeFact("auth.py", source);
mem.deriveClaim("claim:tokens", "check() rejects unsigned tokens", { dependsOn: ["auth.py"] });
const bundle = mem.stepPrompt({ query: "Why does login return 401?" });
```

The Node SDK lives in `bindings/node/ecs.mjs` with types in `ecs.d.ts`. It has no dependencies.

## Re-verifying only what changed

```python
mem.observe_fact("fact:0", new_text)          # marks K dependent claims STALE
receipt = mem.reverify_stale(
    verifier_fn=lambda shared_prefix, suffixes: [my_check(shared_prefix + s) for s in suffixes]
)
receipt.stale_cone, receipt.waves, receipt.batch_calls, receipt.pruned_valid_claims
```

The verifier returns `bool` or `(bool, reason)` per suffix. A falsified claim stays `STALE` and every claim that depends on it is quarantined without a model call. For a vLLM server, pass `ecs.VLLMOpenAIBatchBackend(base_url=..., model="ibm-granite/granite-4.2-3b")`; it sends the K prompts in one completions request so the server's prefix cache can share the prefix.

## Provider adapters

```python
ecs.to_vllm_granite_request(bundle)   # completions body + kv_block_hashes metadata
ecs.to_anthropic_messages(bundle)     # cache_control breakpoints at the L0 and L1 boundaries
ecs.to_openai_messages(bundle)        # frozen prefix first for automatic prefix caching
ecs.to_gemini_contents(bundle)        # cached_content_prefix + delta_tail_contents
```

The adapters build payloads only; they make no network calls.

## MCP server

`python3 -m ecs mcp` starts the existing ContextMMU MCP server (needs the `mcp` extra). See [bindings/mcp/README.md](../bindings/mcp/README.md) for client setup.

## What is measured and what is not

`KVBlockTablePlanner` and `SpeculativeSubgraphVerifier` produce exact counts: blocks reused, blocks computed, stale claims, batch calls. They do not measure time. Latency and VRAM on a GPU depend on the serving stack and are reported only from real runs.

## Measured GPU benchmarks (NVIDIA Tesla T4 · ibm-granite/granite-4.2-3b)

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
