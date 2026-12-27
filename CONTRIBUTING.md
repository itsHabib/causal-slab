# Contributing to ECS (`Epistemic Causal Slab`) & `ContextMMU`

Thank you for contributing! The core SDKs (`ecs/`, `context_mmu/`, and `bindings/node/`) are designed to stay **zero-dependency at runtime**, deterministic across architectures, and bit-exact across C11, Rust, Python, and Node.js.

## Repository Layout

| Directory | Purpose |
|---|---|
| `sdk/go/` | Go SDK, native and SQLite journals, Git adapter and agent handoff example |
| `ecs/` | Python `ECS` SDK, provider adapters, optional `ECS Cloud` WSGI microservice (`service.py`), and C11 acceleration kernel (`_native_ecs.c`) |
| `bindings/node/` | Zero-dependency ESM + TypeScript SDK (`ecs.mjs`, `ecs.d.ts`) and JSON-RPC `ContextMMU` client (`index.mjs`) |
| `context_mmu/` | Pure-Python virtual memory arena, `EpistemicGraph`, `PrefixStableSlab`, `HandoverCapsule`, and structural AST/symbol selector |
| `crates/` | Safe Rust (`unsafe_code = "forbid"`) core engine, CLI (`context-mmu-cli`), JSON-RPC server, and optional PyO3 extension |
| `contracts/` | Sealed property-based behavioral contract and escape-hatch verifier (`lock.py`) |
| `lab/` | Offline browser visualizers for KV block tables, causal stale-cone waves, and T4 GPU benchmark traces |

## Local Verification Quickstart

### Cross-runtime handoffs

Use Go 1.22+, a C compiler with SQLite development headers, Python 3.10+ with SQLite and Node 24+. Keep all three runtimes on `PATH` so integration tests exercise every writer.

```sh
(cd sdk/go && CGO_ENABLED=0 go test -count=1 ./...)
(cd sdk/go && go test -race -count=1 ./...)
python3 -B scripts/check_quickstarts.py
python3 -B examples/multi_agent_wal_dogfood.py
```

The [dogfooding guide](docs/DOGFOODING.md) separates physical cache hits from planner estimates.

### 1. Python SDK & Native C11 Kernel

requires **Python 3.10+** (no external packages needed):

```sh
# Run the full Python test suite (compiles libecs_native automatically if clang/gcc is available)
python3 -B -m unittest discover -s tests -v

# Verify 20,000 randomized DAG + KV-block parity assertions against pure Python
python3 -B -m ecs bench-native --iterations 10000
```

### 2. C11 Undefined-Behavior Sanitizer (`-fsanitize=undefined`) Check

Whenever modifying `ecs/_native_ecs.c` or `ecs/native.py`, compile under UBSan with strict warnings:

```sh
# macOS (.dylib) or Linux (.so)
EXT=$(python3 -c 'import sys; print(".dylib" if sys.platform == "darwin" else ".so")')
clang -std=c11 -O2 -g -fsanitize=undefined -fno-sanitize-recover=undefined \
  -Wall -Wextra -Werror -shared -fPIC ecs/_native_ecs.c -o "ecs/libecs_native${EXT}"
UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
  python3 -B -m unittest tests/test_ecs_native_and_service.py -v
```

### 3. Packaging Smoke Check (`pip install .` with & without a C compiler)

`pip install .` must always succeed even on machines without Xcode Command Line Tools, `clang`, `gcc`, or `cargo`:

```sh
python3 -m venv /tmp/ecs-venv
/tmp/ecs-venv/bin/pip install --no-build-isolation .
ECS_SKIP_NATIVE_BUILD=1 /tmp/ecs-venv/bin/pip install --no-build-isolation --force-reinstall .
```

### 4. Rust Workspace & Node.js SDK

Requires **Rust 1.85+** and **Node.js 24+** for the full suite, including `node:sqlite`:

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -j 1 -- -D warnings
cargo test --workspace --locked -j 1
cargo build --locked -j 1 -p context-mmu-cli

(cd bindings/node && npm test)
node --test lab/lab.test.mjs
```

### 5. Sealed Behavioral Contract

Do not modify `contracts/contract.py`, `contracts/lock.py`, or `contracts/.contract-lock.json`. Run the full workspace check before opening a pull request:

```sh
python3 scripts/check.py
```

## Pull Request Checklist

- Keep core Python (`ecs`, `context_mmu`) and Node (`bindings/node`) runtime dependencies at **zero**.
- Maintain bit-exact chained SHA-256 KV block-hash parity (`PARITY_VECTOR = "a73a3823d1df40de8f94087087da56d04f60c5d47a429294bcb8378ffa0a0693"`) across C11, Python, and Node.
- Never swallow exceptions silently (`except ...: pass`) or commit machine-specific paths, credentials, or compiled `.dylib`/`.so` binaries.
- By submitting a contribution, you agree that it is licensed under the repository's [MIT License](LICENSE).
