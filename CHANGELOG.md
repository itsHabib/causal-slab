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
