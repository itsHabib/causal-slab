# Earlier measurements

These are the provider and device results archived with v0.2. Their token counts, prompts, models and timing conditions belong to those runs. **No new provider or GPU run is implied by v0.3.** The [current local trials](DOGFOODING.md) use a different tokenizer and report planned prefix matches. They cannot establish a cost saving on your service.

## Live 8-Agent Distributed Cloud Swarm Benchmark (OpenAI `GPT` + Anthropic `Claude`)

Continuity measures how often a recipient addressed its assigned problem, kept the rules and avoided rejected actions. Both third-wave groups had a 3,600-byte limit. The capsule group used a mix of models and role-specific checks. The transcript group received the last 3,600 bytes and every recipient had to address both causes. The recorded scores reflect these differences in models, roles and grading as well as the handover format.

The token and cost totals use the full transcript broadcast as their baseline. The metered amounts cover OpenAI charges. The eight-agent dollar amounts estimate both providers at the list prices recorded in the [benchmark script](../bench/distributed_cloud_swarm.py).

<!-- ECS_SWARM_BENCH_START -->
> Measured live across **8 concurrent autonomous cloud agents** (`OpenAI openai-gpt-frontier` + `Anthropic claude-sonnet, claude-opus`) over a live `ECSCloudService` HTTP/TCP instance (`Pro` tier). Source: `bench/results/distributed_cloud_swarm.json` (`python3 -B -m ecs swarm-replay`).

| Distributed Swarm Metric (3-Wave Adversarial Root-Cause Benchmark) | `ECS Distributed Swarm` (Live HTTP Slab) | `Transcript` (full broadcast or indicated window) | Recorded comparison |
|---|---:|---:|---:|
| Real Cloud Server Prompt-Cache Hits | **`87.23%`** (`34,030 / 39,010` in) | `0.0%` (`0 / 191,390` in) | **`+87.23` pp server cache hits** |
| Total Cloud Input + Output Tokens | **42,543** (`39,010` in) | 196,366 (`191,390` in) | **`4.62×` fewer tokens** (`-78.33%` total / `-79.62%` in) |
| Cloud API Spend (Metered OpenAI & Normalized 8-Agent) | **\$0.0609** metered (`\$0.1772` 8-agent) | \$0.8923 metered (`\$1.8108` 8-agent) | **`14.66×` lower metered OpenAI spend** (`-90.21%` 8-agent cost) |
| Chained 64-Token KV Prefix Block Cache Hit % | **`81.21%`** (`99.33%` steady-state) | `0.0%` | **`+81.21` pp KV reuse** |
| Wave 3 Repeated Falsified Dead-End Prescriptions | **`0`** | `3` (3.6 KB window) | Three fewer repeated recommendations in this run |
| Cross-Provider (`OpenAI <-> Claude`) `HandoverCapsule` Continuity | **`100.0%`** (HMAC-SHA256 verified) | `0.0%` (3.6 KB window) | Different grading criteria in each group |
| Concurrent HTTP Slab-Op Latency & Native-C Bitset Quarantine | **`p50 3.24 ms` / `p99 12.845 ms`** (`6/13` stale cone in `71.3 ns` C11 bitset / `68083 ns` Python->C wave plan) | N/A (unindexed raw chat log) | **`7` valid claims skipped, `4` downstream auto-quarantined** |
<!-- ECS_SWARM_BENCH_END -->

Reproduce or replay the 3-wave adversarial multi-provider swarm locally:

```sh
python3 -B -m ecs swarm-replay                     # inspect the recorded 8-agent OpenAI + Claude HTTP trace
python3 -B -m ecs swarm-replay --live-rehearsal    # run an offline 8-agent concurrent HTTP rehearsal (0 API keys)
```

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
