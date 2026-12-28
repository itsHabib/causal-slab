# Causal Slab changes

## Causal Slab 1.0.0 (unreleased)

- [Autograph](docs/autograph.md) resolves local Go, Python, JavaScript and TypeScript declarations, tests and named agent claims from either SDK. Edits invalidate dependent evidence while preserving untouched siblings.
- [slabd](docs/slabd.md) exchanges multi-writer revision vectors and permanent failed-fix records. Its router reserves current workers using complete 64-token prefix blocks.
- [Flight Recorder](docs/studio.md) exports a private HTML timeline from native or SQLite history. Go, Python and Node journal writes can record invalidation durations and frozen block counts. Older rows remain readable.
- The shared journal schema and explicit dependency APIs remain at their existing versions.

## Causal Slab 0.3.0

- Open a shared local SQLite WAL journal from Go, Python, Node, MCP or the HTTP service. Each write checks the previous revision. Related changes can commit together.
- Track file and symbol digests, test evidence, rejected fixes and explicit invariants. [Follow two real applications across process restarts](docs/DOGFOODING.md).
- Plan KV blocks with `code-v1` subwords by default. [Choose the legacy byte codec or a model tokenizer](docs/packaging.md) when comparing plans. Existing signed envelope bytes are unchanged.
- Choose source with `python3 -m causal_slab select`. The receipt identifies the active Python or Rust backend.

## Causal Slab 0.2.0

- Added the standard-library [Go SDK](sdk/go/) with revision-pinned claims, packed stale sets, verification waves, signed handovers and a context-aware HTTP client.
- Added Python and Go prefix routing with load limits and single-writer snapshot replication with cumulative invalidations and epoch fences. The [eight-worker benchmark](bench/distributed_multigpu_cluster_bench.py) models per-worker KV residency in memory.
- `python3 -m ecs mcp` now serves four local ECS tools over stdio with no optional dependencies. The read-only `select_context` server remains available via [its original entry point](bindings/mcp/README.md).
- Aligned Python distribution metadata and `ecs.__version__` with the Causal Slab version. The following history uses ContextMMU's original version numbers.

# ContextMMU changes

## Unreleased

- Added a [read-only MCP tool and installer](bindings/mcp/README.md) for Codex and Claude Code. The tool refreshes edited source before each selection.
- Compared whole files, fixed windows and the MCP tool on [12 local repair tasks](docs/agent-benchmark.md).

## 1.0.0

- Added a safe Rust engine, a stateful JSON command line, an in-process Python binding and a Node client. The Python implementation remains available without a build.
- Added bounded exact selection for up to 64 active candidates. Plans show when the faster greedy algorithm takes over. When an optimum is known, plans show how far the greedy selection fell below the best score.
- Added token-ID prefix comparison, delimiter checks, cache pages, expiry and selection of up to four places to cache a prompt with Anthropic. The original count-based API remains available.
- Added source indexing and a [read-only trial](AGENTS.md) that fits code and its resolved prerequisites into a budget.
- Added the Cascade adapter, a browser lab and a standalone Colab experiment. [Validation](docs/validation.md) separates local measurements from the GPU experiment.

## 0.1 prototype

The Python prototype introduced routing, dependency-aware selection and a prompt history with a hard cap. The original [replay of five prompt strategies](bench/results/replay_bakeoff.json) and [four-language kernel comparison](bench/results/polyglot_bench.json) remain available.
