# Causal Slab

An agent reads `GET /orders` and concludes that an existing client can list orders. The route changes to `POST /orders/search`. Which conclusions should the agent check again, and how much of the next prompt can a model server reuse?

Causal Slab (ECS) records what the agent read and which conclusions depend on each revision. It keeps stable text at the start of a prompt, where a server can reuse attention keys and values (the **KV cache**). A handover carries the evidence for rejected explanations to the next agent.

Try `python3 -B -m ecs demo` from a checkout with Python 3.10+. It reports how many prompt blocks match, changes one route and shows why the next agent can still use 20 of 28 claims. This works offline without installing packages or calling a model.

[Go quickstart](#go-sdk-quickstart) · [Python and TypeScript](#python-and-typescript-quickstart) · [MCP tools](#ecs-tools-over-mcp-stdio) · [8-worker simulation](#distributed-8-gpu-cluster-benchmark) · [Local code search](#try-a-failing-request) · [Validation](docs/validation.md)

## Go SDK quickstart

With Go 1.22 or newer, run the [example](sdk/go/examples/route/main.go) from the repository root. The module `github.com/itsHabib/causal-slab/sdk/go` uses only the standard library. The example compares two local prompts and picks a destination for each. It makes no network requests.

```sh
(cd sdk/go && go run ./examples/route)
```

```text
gpu-a  0 matching blocks  "Which endpoint?"
gpu-a  4 matching blocks  "Can the client list orders?"
Recheck in order [[endpoint] [client]]
```

The instructions and route snapshot fill two 64-byte blocks. The two claims take another 124 bytes, and the query header takes eight. The first different byte is at offset 260. That gives the planner four complete matching blocks. Actual reuse depends on which blocks the worker still holds. After the route edit, check the endpoint before the client.

The arguments to `NewSlab` are the prompt budget in UTF-8 bytes, the block size in bytes and the cache salt. A dependency pin pairs an ID with its revision. Here `file.Ref()` pins the first claim to revision 1 of `routes`.

```go
mem, err := ecs.NewSlab(4096, 64, "project-a")
if err != nil {
    log.Fatal(err)
}
file, err := mem.ObserveFact("routes", "GET /orders")
if err != nil {
    log.Fatal(err)
}
route, err := mem.DeriveClaim("endpoint", "GET lists orders", file.Ref())
if err != nil {
    log.Fatal(err)
}
if _, err := mem.DeriveClaim("client", "The client can list orders", route.Ref()); err != nil {
    log.Fatal(err)
}
```

- After `ObserveFact` changes an input, `StaleCone()` lists the affected claims. Recheck them in `SpeculativeWaves()` order. A claim derived from an obsolete pin is rejected.
- `RuleOut` stores a rejected explanation and its trace. `PinInvariant` records a rule the next agent must keep. `Handover` includes both kinds of records or returns `ErrBudgetExceeded`.
- You can sign and verify a handover locally. `Sign` and `Verify` take a shared secret and the expected slab ID. They use the HMAC-SHA256 format of the optional HTTP service (ECS Cloud). The recipient still needs a current graph from the writer to compare `FactRevisions` and each claim's `Requires` with `CurrentRevision`. Also check `Claim` status, since a dependency can go stale without changing its own revision.
- `KVBlockTablePlanner` accepts UTF-8 text or model token IDs. Each full block hashes the previous lowercase hex digest and little-endian 32-bit token IDs. The initial digest covers `ecs-kv-root` plus the cache salt. Keep the salt, tokenizer and page size consistent across workers.

Run `(cd sdk/go && go test -race -v ./...)` with Python 3.10+, Node 20+ and a race-enabled Go toolchain. The [golden test](sdk/go/interop_test.go) replays 128 graphs and checks every digest and signature. It checks the Python service's prompt and revision metadata and the Node SDK's prompt-only hashes separately. Node's standard crypto library supplies the HMAC for the test.

## Python and TypeScript quickstart

Run the two Python snippets in the same session. The default tokenizer counts one UTF-8 byte per token, so `budget_tokens=8192` allows 8,192 bytes for a handover. Use your serving model's tokenizer to estimate its actual token count. Start by recording what the client depends on and why a cached error has already been ruled out.

```python
import causal_slab as ecs  # import ecs also works

mem = ecs.ECS(session_id="root", budget_tokens=8192, page_size=64)
mem.observe_fact("routes", "GET /orders")
mem.derive_claim("endpoint", "GET lists orders", depends_on=[("routes", 1)])
mem.derive_claim("client", "The client can list orders", depends_on=["endpoint"])
mem.rule_out("cache", "Cached error", falsifying_trace="Cold request also failed")
before = mem.handover()
```

Now replace the route. The verifier receives the current facts once and a list of claim prompts for the next wave. Return one verdict per prompt in the same order. This small check compares the known route with the exact line in the example. In an application, use the relevant test or other independent evidence.

```python
mem.observe_fact("routes", "POST /orders/search")
assert dict(before.fact_revisions)["routes"] == 1
assert mem.graph.current_revision("routes") == 2
assert not before.verify_against(mem.graph)

def check_route(facts, claims):
    still_listed = "FACT routes@r2: GET /orders" in facts.splitlines()
    assert len(claims) == 1 and claims[0].startswith("endpoint:")
    return [(still_listed, "compared GET /orders with revision 2")]

receipt = mem.reverify_stale(verifier_fn=check_route)
assert receipt.falsified == ("endpoint", "client")
assert receipt.batch_calls == 1
assert receipt.reasons["client"] == "upstream falsified: endpoint"
capsule = mem.handover(next_action="Read the new API contract")
assert not capsule.valid_claims
print(capsule.to_prompt())
```

Here the recipient can check the old handover directly against the writer's graph. Only the endpoint was tested. The `falsified` list also contains the untested client claim because its prerequisite failed. The `reasons` field records the distinction. Review the cold request trace if its assumptions change. Recording a rejection preserves what was tested at the time. The next agent sees the new route, `[STALE_INVALIDATED] client,endpoint` and the cold request trace. To prepare a provider request locally, call `ecs.to_vllm_granite_request(bundle)` or `ecs.to_anthropic_messages(bundle)` after setting `bundle = mem.step_prompt()`.

The Node SDK accepts the same revision pair. Its handover can omit rejected explanations that exceed the budget. Check the returned `ruledOut` entries before forwarding it. Run this as an ES module from the repository root.

```ts
import { ECS, toVllmGraniteRequest } from "./bindings/node/ecs.mjs";

const mem = new ECS({ sessionId: "root", budgetTokens: 8192, pageSize: 64 });
mem.observeFact("routes", "GET /orders");
mem.deriveClaim("endpoint", "GET lists orders", { dependsOn: [["routes", 1]] });
const bundle = mem.stepPrompt({ query: "Which endpoint?" });
console.log(toVllmGraniteRequest(bundle).prompt);
```

Run `python3 -B -m ecs doctor`, `python3 -B -m ecs demo`, or `python3 -B -m ecs swarm-replay`, or open `lab/ecs/index.html` locally.

## ECS tools over MCP stdio

Run `python3 -m ecs mcp` from the checkout, or use a Python environment with this version of `causal-slab` installed. The [Model Context Protocol](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports#stdio) lets a client launch the process and exchange one JSON-RPC message per line. A quiet terminal means the server is waiting for input. Run `python3 -m ecs mcp --self-test` for a one-shot check.

For clients with an `mcpServers` configuration, use the interpreter that can import `ecs`.

```json
{
  "mcpServers": {
    "causal-slab": {
      "command": "python3",
      "args": ["-m", "ecs", "mcp"]
    }
  }
}
```

Ask the client to call these tools in order. The first pack freezes the instructions and first set of observations at the start of the prompt. Later edits follow that prefix until compaction rebuilds it. Each server process holds one private slab in memory. It forgets the slab on exit. Inputs come from the client and results can enter its model context. The server needs no filesystem access to a project, API account or listening port.

| Tool | Example arguments | Result |
| --- | --- | --- |
| `slab_pack` | `{"facts":[{"id":"route","content":"GET /orders"}],"claims":[{"id":"client","claim":"GET works","depends_on":[["route",1]]}]}` | The prompt, revisions, full block digests and frozen prefix |
| `prefix_route` | `{"workers":["gpu-a","gpu-b"],"loads":{"gpu-a":2}}` | A worker for the last packed prefix, using the supplied in-flight counts |
| `belief_invalidate` | `{"fact_id":"route","content":"POST /orders/search","expected_rev":1}` | Revision 2 and a wave containing `client` |
| `handover_capsule` | `{"ruled_out":[{"id":"cache","description":"cached error","falsifying_trace":"cold request also failed"}],"budget_tokens":1024}` | The failed explanation and trace, with the old conclusion withheld |

If a prompt exceeds its budget, packing retries with only current records and no optional snapshot padding. A failed call rolls back its changes. The local capsule includes a content hash. ECS Cloud adds a signed envelope. Use the [separate read-only ContextMMU server](bindings/mcp/README.md) for the `select_context` source lookup.

## Distributed 8-GPU cluster benchmark

**Simulation only.** Each agent revisits a private project snapshot for 16 turns. Prefix affinity tries to return each project to the worker that holds its cached pages. Round-robin assigns workers in rotation. Both policies get the same shuffled arrivals, concurrent batches and finite caches. Live vLLM and SGLang hit rates, latency and throughput require measurements on the target hardware.

```sh
python3 bench/distributed_multigpu_cluster_bench.py --check
python3 bench/distributed_multigpu_cluster_bench.py --agents 64 --check
```

The [benchmark](bench/distributed_multigpu_cluster_bench.py) runs eight trials from cold caches with seed `2026122701`. Each worker gets an equal share of the batch. The table shows hits divided by all requested pages, including cold starts.

| Agents | Requests | Pages per worker | Prefix affinity | Round-robin | Peak requests per worker |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 4,096 | 272 | 257,280 / 278,528 (92.37%) | 31,155 / 278,528 (11.19%) | 4 |
| 64 | 8,192 | 544 | 514,560 / 557,056 (92.37%) | 62,578 / 557,056 (11.23%) | 8 |

Each prompt has 67 full 64-token pages and one changing partial query page. A token here is one UTF-8 byte. Only a contiguous prefix of complete pages already resident at admission counts as a hit. The cache evicts the least recently used pages to make space. Affinity kept every project on its first worker, giving `15/16 × 67/68 = 92.37%`. A fresh shuffle gives round-robin a 1/8 chance of the same worker, so the expected overall hit rate is about 11.55%.

Add `--capacity-factor 1.25 --trials 1` to either command to try the SDK's default headroom on the first shuffle sequence. This lets each worker serve five or ten requests at once, with 68 pages of cache per slot. The extra space can retain older copies. Affinity still reached 92.37%. Round-robin reached 14.43% for 32 agents and 12.41% for 64. The reference checks assume this workload. Extra slots, fewer turns or a different number of workers can move the measured rates outside the reference range.

### Routing and replica reads

A slab starts with stable instructions (L0) and a compacted snapshot (L1). Later edits and the current query follow. Pass **only complete L0/L1 block hashes** to `PrefixAffinityRouter`. The last digest commits to the whole prefix. For a new prefix, the router walks a consistent hash ring to the first worker with room. It remembers the first placement for each recent prefix, up to the number of ring points. A full worker always causes a new ring search. With a fixed batch, each worker can accept at most `ceil(capacity_factor × agents / workers)` requests at a time.

```python
import ecs

mem = ecs.ECS(page_size=64)
mem.observe_fact("routes", "GET /orders")
mem.slab.commit_turn(force_compact=True)  # establish the shared L1 snapshot
turn = mem.step_prompt(query="Which endpoint lists orders?")
prefix = turn.kv.block_hashes[:turn.slab.frozen_prefix_tokens // turn.kv.block_size]
pool = ecs.PrefixAffinityRouter(["gpu-a", "gpu-b"], concurrent_agents=32)
worker = pool.reserve(prefix)
try:
    print(worker, turn.prompt)  # replace with your inference client's completion call
finally:
    pool.release(worker)
```

Reuse one router per worker pool. In Go use `cluster.NewPrefixAffinityRouter`, `Reserve(turn.PrefixHashes)` and `Release(worker)`. Worker names can represent vLLM or SGLang endpoints. Keep model and tenant cache namespaces separate. The router chooses a destination and leaves inference to the caller.

For replicas, create one `ShardReplica` writer and readers from the same graph and a unique slab ID. When a fact changes, call `writer.invalidate(fact_id)`. The packet contains an epoch (a version that only increases) and a bitmap of invalidated facts and claims. Send the new epoch to callers in the write acknowledgment, before delivering the larger bitmap. Pass `min_epoch=packet.epoch` on every read or call `reader.fence(packet.epoch)` on each reader before allowing reads. The fence sets the oldest acceptable version. A lagging reader raises `StaleEpochError` until `reader.apply(packet)` catches it up. It then raises `StaleClaimError` for affected claims while unrelated ones remain available. Without the epoch or a fence, an isolated reader cannot know about an update. Reverified claims require a new snapshot and slab ID.

The benchmark exercises one writer and seven readers through WSGI in memory. All 14 reads attempted before delivery were rejected. After delivery, all seven readers withheld the invalidated claim and returned the independent claim. No stale claim was served.

The Python replica's WSGI adapter is for **trusted internal links**. It has no built-in authentication. Go's `CloudClient.ReadClaim(ctx, slabID, claimID, minEpoch)` sends `X-ECS-Min-Epoch` and rechecks the response against any newer fence. `Post(ctx, slabID, "gossip", packet)` delivers the bitmap. The existing ECS Cloud service accepts revision-pinned writes through `Ingest`. Its legacy responses lack replica epochs, so a fenced client rejects them.

## Build the Python package offline

With Python 3.11+ in a checkout, the built-in backend can build version `0.2.0` without downloads. Python 3.10 needs `tomli` for the build. The wheel includes `causal_slab`, `ecs`, `context_mmu` and the console entry points.

```sh
mkdir -p dist
ECS_SKIP_NATIVE_BUILD=1 python3 -B -c 'import _pep517_backend as b; print(b.build_wheel("dist"))'
python3 -m pip install --no-index --no-deps dist/causal_slab-0.2.0-py3-none-any.whl
python3 -m ecs mcp --self-test
```

Omit `ECS_SKIP_NATIVE_BUILD` to try the optional C11 kernel. The test suite uses in-process WSGI by default. Set `ECS_TEST_LIVE_HTTP=1` to exercise the existing loopback HTTP tests on a host that permits sockets.

## Architecture and earlier measurements

These earlier experiments use different workloads. In the T4 comparison, sorted repacking rebuilds the prompt from current records in sorted order after each edit. The distributed cloud run measures provider usage and handovers. Neither experiment measures the eight-worker simulation above.

| Layer | What `causal-slab` Ships | Measured Performance |
|---|---|---|
| **Causal DAG Kernel (`C11` + `ARM64 NEON`)** | 64-bit packed bitset transitive stale-cone propagation + topological speculative wave frontiers (`ecs/_native_ecs.c`, pure-Python fallback) | **`241 ns`** multi-claim DAG sweep (`71.3 ns` 17-node swarm cone · `~1.2 µs` 272-node DAG · `100%` bit-exact across `20,000` trials) |
| **KV-Slab Planner (`SIMD SHA-256`)** | Append-only `PrefixStableSlab` (`SUPERSEDES` deltas + exact break-even compaction) & chained 64-token KV block planner (`KVBlockTablePlanner`) | **`92.3 µs`** per `16 KB` KV-slab (`~24 µs` / `4 KB`) · **`90.43%` VRAM KV reuse** & **`4.51×` speedup in total time** versus sorted repacking on NVIDIA Tesla T4 |
| **8-Agent Multi-Provider Cloud Swarm** | Concurrent HTTP/TCP `ECSCloudService` shared across `OpenAI GPT` + `Anthropic Claude` scouts, falsifier probe, and HMAC-SHA256 `HandoverCapsule`s | **`87.23%` server prompt-cache hits** (vs `0%`) · **`4.62×` fewer tokens** · **`14.66×` lower metered OpenAI spend** · **`100%` of recipients passed their assigned checks** |
| **Polyglot SDKs & Agent Skills** | Python (`causal_slab` / `ecs` / `context_mmu`), Go (`sdk/go/`), TypeScript/Node (`bindings/node/ecs.mjs` + `ecs.d.ts`), Safe Rust (`crates/`), MCP (ECS tools and `select_context`), `skills/` | **`0` runtime dependencies** · `14.52×` faster Rust structural AST selection · drop-in `ecs-working-memory` & `ecs-distributed-swarm` skills |

### How the data structures work

1. **Prompt layout.** `PrefixStableSlab` appends a `SUPERSEDES` record for each edit. The original text stays in place until compaction. Chained block hashes let `KVBlockTablePlanner` identify pages that could be reused. The serving engine controls residency and eviction.
2. **Claim dependencies.** `EpistemicGraph` tracks revisions. If a fact changes, dependent claims become stale, including those reached through other claims. `SpeculativeSubgraphVerifier` can check independent claims together. If a check fails, it withholds downstream claims without asking the verifier to check them.
3. **Handover.** In Python and Go, a `HandoverCapsule` includes pinned rules and rejected explanations with their traces. If those records alone exceed the budget, packing fails. Python can select a level of detail (LOD) for each fact, from a short summary through an optional excerpt to the full text. A short fact may have just one level.

```mermaid
flowchart LR
  T["Tool & File Observations"] --> F["FactNode (id, rev, LOD 0..2)"]
  F --> G["EpistemicGraph (Claims + RuledOut Ledger)"]
  F --> S["PrefixStableSlab (L0 Pinned / L1 Snapshot / Delta Tail)"]
  S --> K["KVBlockTablePlanner (Chained SHA-256 VRAM Blocks)"]
  G --> V["SpeculativeSubgraphVerifier (Affected claims only)"]
  V --> B["Shared-Prefix Batched GPU Pass (vLLM / IBM Granite)"]
  G --> H["HandoverCapsule (Stale claim IDs and failed explanations)"]
  K --> P["Adapters (vLLM, Anthropic, OpenAI, Gemini)"]
```

## Live 8-Agent Distributed Cloud Swarm Benchmark (OpenAI `GPT` + Anthropic `Claude`)

Continuity measures how often a recipient addressed its assigned problem, kept the rules and avoided rejected actions. Both third-wave groups had a 3,600-byte limit. The capsule group used a mix of models and role-specific checks. The transcript group received the last 3,600 bytes and every recipient had to address both causes. The recorded scores reflect these differences in models, roles and grading as well as the handover format.

The token and cost totals use the full transcript broadcast as their baseline. The metered amounts cover OpenAI charges. The eight-agent dollar amounts estimate both providers at the list prices recorded in the [benchmark script](bench/distributed_cloud_swarm.py).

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

## Agent Skills & Tactile CLI Tools (`skills/` + `python3 -m ecs`)

Drop-in agent skills in [`skills/`](skills/) teach `Claude Code`, `Codex`, `Cursor`, and `Antigravity` how to operate over an epistemic causal slab out of the box:

- **[`skills/ecs-working-memory/SKILL.md`](skills/ecs-working-memory/SKILL.md):** Replaces rotting markdown scratchpads with `ECS` (`FactNode` vs `DerivedClaimNode` discipline, `L0` invariant pinning, stale-cone wave re-verification when tests fail, `RuledOut` negative memory, and KV-aligned provider payloads).
- **[`skills/ecs-distributed-swarm/SKILL.md`](skills/ecs-distributed-swarm/SKILL.md):** Multi-agent & multi-provider swarm orchestration over `ECS Cloud` / VPC Sidecar HTTP (`[fact, rev]` read-skew protection, mid-flight hypothesis falsification without poisoning sibling scouts, and HMAC-SHA256 `HandoverCapsule`s).

| CLI Subcommand | Purpose |
|---|---|
| `python3 -B -m ecs mcp` | Serve the four in-memory ECS tools over standard input and output |
| `python3 -B -m ecs doctor` | Verify Native C11 bitset/SHA-256 kernel latency, Rust CLI, Node SDK, skills, and benchmarks |
| `python3 -B -m ecs demo` | Run 28-claim causal mutation, KV block reuse, speculative wave sweep, and `HandoverCapsule` tour |
| `python3 -B -m ecs bench-native` | Run 20,000-operation Native C11 (`clang -O3`) vs pure-Python bit-exact parity & speedup check |
| `python3 -B -m ecs swarm-replay` | Replay the 8-agent `OpenAI GPT` + `Claude` cloud swarm trace (or `--live-rehearsal` offline) |
| `python3 -B -m ecs service --port 8795` | Launch the ephemeral-RAM `ECS Cloud` HTTP/WSGI microservice (`--issue-pro-key` for local fleet dev) |

## Native C (`clang -O3`) Bitset & KV-Block Acceleration + Optional Managed Cloud

- **100% MIT Open-Source Core (Unrestricted Locally):** The entire `ECS` data structure (`EpistemicGraph`, `PrefixStableSlab`, `HandoverCapsule`), Python, Go and Node SDKs, and `clang -O3` Native C acceleration kernel (`ecs/_native_ecs.c` -> `libecs_native.dylib` / `.so` via `ecs/native.py`) are completely open-source with automatic pure-Python fallback if the shared library is absent:
  - **`ecs_stale_cone_bitset`:** 64-bit packed bitset + ARM64 NEON transitive stale-cone propagation and parallel speculative verification wave frontiers using hardware `popcount`/`ctz` (`~241 ns` per multi-claim DAG sweep, `~1.2–1.7 µs` per 272-node DAG invalidation in C, `100%` bit-exact parity across 10,000 randomized DAG mutations).
  - **`ecs_plan_kv_blocks`:** SIMD-widened chained SHA-256 KV block-table planner (`block_size = 16 / 64 / 128`), longest-common-prefix reuse scorer, and fragmentation ratio (`~24 µs` per 4 KB / `92.3 µs` per 16 KB prompt slab, `100%` bit-exact parity with Python & Node SDKs).
  - Run `python3 -B -m ecs bench-native --iterations 10000` to verify all 20,000 parity assertions and measure local speedups.
- **Optional Managed `ECS Cloud` & Enterprise VPC Sidecar (`ecs/service.py`):** For multi-agent fleets across containers or vLLM clusters that want zero-ops hosted working memory, ephemeral RAM-only privacy (`0` bytes of customer prompts persisted to disk), fail-closed SQLite WAL flat-cap metering, and fleet KV cost telemetry, run `python3 -B -m ecs service --port 8795`. See [docs/ECS-COMMERCIAL-SERVICE.md](docs/ECS-COMMERCIAL-SERVICE.md) and `lab/ecs/commercial.html`.

## Measured GPU Benchmarks (NVIDIA Tesla T4 · `ibm-granite/granite-4.2-3b`)

Across 28 turns, sorted repacking took 89,822.16 ms in total and the slab took 19,936.90 ms (4.51×). Median time to first token fell from 3,152.31 ms to 499.81 ms (6.31×). The [full turn trace](bench/results/ecs_t4_gpu_benchmarks.json) includes a compaction on turn 16. The verification results record eight stale claims without a breakdown of how many ran together.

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

**bench3_handover_negative_memory**

The target probe is the intended next diagnostic check. Its accuracy is the fraction of cases where the agent selected it.

| metric | value |
|---|---|
| `cases` | 12 |
| `truncated_raw_transcript` | {"avg_prompt_tokens": 727.8, "median_gpu_ms": 379.88, "repeated_falsified_dead_end_rate_pct": 25.0, "target_probe_accuracy_pct": 75.0} |
| `ecs_handover_capsule` | {"avg_prompt_tokens": 337, "median_gpu_ms": 192.81, "repeated_falsified_dead_end_rate_pct": 0.0, "target_probe_accuracy_pct": 100.0, "token_reduction_pct": 53.69} |
<!-- ECS_T4_BENCH_END -->

---

## Local Structural Code Selection (`context_mmu` Engine)

Give your coding agent an error code and a budget. ContextMMU finds the relevant function in your local files, includes the definitions it depends on, and shows exactly what fit. You can inspect the result in a terminal or let the agent request it as a tool.

Selection leaves your ECS session unchanged. To track a result, pass its source text to `mem.observe_fact(symbol_id, source)` and pin claims to the returned revision.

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

The rebuild decision counts the cost of rereading obsolete tokens. Comparing the two layouts also includes how many live tokens each layout can reuse, which changes with page boundaries. Two reads of 289 obsolete tokens at 0.1 cost 57.8 units. Rebuilding on turn 4 would cost 967 units for 648 tokens of current files and 319 of conversation history. The engine keeps the old copy for now. Toggle the idle switch to expire the cache. [See how the page size affects reuse](docs/cache-physics.md).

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
- [`HandoverCapsule`](context_mmu/handover.py) carries the rules, rejected hypotheses and their traces, selected facts and a next step. Stale claims appear only as IDs.

Run the [five offline examples](bench/frontier_use_cases.py) without a model download. The fourth example resolves nine decisions locally and sends one uncertain choice to a simulated model.

```sh
python3 -B -m bench.frontier_use_cases --out bench/results/frontier_use_cases.json
```

| Frontier Use Case | Measured Result (Context MMU v2) | Baseline / Target |
| --- | --- | --- |
| 1. Multi-Agent Coding & Debugging Handover | `0` repeated dead ends, `90.7%` token reduction (`1,573` vs `16,907` bytes), `1` step to root cause | `3` repeated dead ends, `4` steps naive |
| 2. Multi-Tenant SaaS QA Co-Pilots | `94.18%` KV prefix reuse (100 turns, `3` break-even compactions), `88.84%` turn-1 shared tenant reuse, `0` leaks | `9.76%` naive sorted re-packing |
| 3. Enterprise Multi-Role Agent Memory | `100.0%` transitive stale-claim invalidation across 3 hops, `0` promises still marked fulfilled after their evidence changed | `4` incorrectly marked fulfilled |
| 4. Constrained Decision Cascades | `512`-byte capsule (`<= 512`), `100%` mandatory rules, `1` simulated model call | `10` calls if every decision went to the model |
| 5. Hardware / SDR Telemetry Stream | `p50 2.79 µs`, `p95 2.96 µs`, `100%` anomaly recall (`2,000` frames), max `507`-byte frame | `< 50 µs` reflex routing target |

## Did a model repair more bugs?

In a small local test, **all three approaches restored 2 of 12 original statements**. ContextMMU used 64.5% fewer tokens than whole files and 11.3% fewer than 50-line windows. The model fixed a different pair of bugs with whole files. The [stored metadata](bench/results/agent.json) describes a historical 7B run without reliably identifying the original model. Fresh runs default to IBM Granite (`granite4:3b`).

| Code shown to local model | Total input + output tokens | Exact repairs |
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
