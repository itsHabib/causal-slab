# What changed from the Python prototype?

An application that already uses ContextMMU can keep the original packing choices or spend more CPU time searching for higher-utility context. The replay below measures both choices through the Python API. The notebook separately tests whether a model actually reuses the predicted token prefix.

## Full-engine replay

The [version benchmark](../bench/version_benchmark.py) loads the Python package from local Git commit **bf9ffc4ef48ea183d47cd183751f87786bbb7376**, verifies that the original [workload](../bench/replay_bakeoff.py) is unchanged, and feeds the same events to the release PyO3 extension. Each of 80 turns has room for 240 tokens of temporary evidence, separate from the permanent instructions, file revisions and conversation. The 38 selectable items (atoms) are 32 error handlers and six types. This synthetic workload assigns costs to labels such as `stub handler_c4_v0` in place of actual source. A cached read costs 10% of a fresh one. For real source and model answers, see the [agent comparison](agent-benchmark.md).

### How to read one turn

The second turn reports `ERR_STAGE_7` and `ERR_STAGE_4`. A matching handler needs two type signatures. Stage 7 needs types 1 and 3, and stage 4 needs types 4 and 0. The search rewards relevant handlers and coverage of distinct topics. Its score ranks selections. A separate check counts how many reported incidents have a matching handler.

| Selection method | Matching signatures | Other handler signatures | Score |
| --- | --- | --- | ---: |
| Greedy (CELF), one addition at a time | `c7_v0`, `c4_v0`, `c4_v1` | `c0_v0`, `c6_v0`, `c2_v0` | 22.58 |
| Automatic (auto), comparing combinations | `c7_v0`, `c4_v0` | `c1_v3`, `c2_v3`, `c3_v3`, `c5_v3` | 22.92 |

The names above omit the common `handler_` prefix. Both plans include six type signatures at 18 tokens each and six handler signatures at 22 tokens each. They spend all 240 tokens and cover both incidents. Automatic search trades the extra stage 4 match for one more distinct topic. The workload assigns 5 points to a new topic and 4.15 to the extra matching handler. A signature earns 40% of either weight. The net gain is (5 − 4.15) × 0.4 = 0.34. Neither plan provides a function body on this turn.

### All 80 turns

| Implementation | Median turn | p95 turn | Median 80 turns | Replay speedup | Topics covered | Summary or body |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v0.1 Python CELF | 4.112 ms | 5.830 ms | 324.82 ms | 1.00× | 195/217 | 37/217 |
| v1.0 Rust CELF | 0.274 ms | 0.477 ms | 22.37 ms | 14.52× | 195/217 | 37/217 |
| v1.0 Rust auto | 0.690 ms | 1.417 ms | 51.68 ms | 6.29× | 210/217 | 34/217 |

[Raw trial times and counts](../bench/results/v1.json) were collected on an Apple M5 with CPython 3.14.6 for the engine at commit **d71fc9e**. The later single-query command and packaging metadata are outside this timing run. After one warm-up per arm, 15 runs rotated execution order. Sessions started empty. Timing covers staged writes, matching events, selecting evidence, saving the updated prompt and conversion to Python objects. The search includes its own scoring. Constructing indexes and independently grading the final selections are outside the timer. Turn percentiles pool 1,200 samples per arm. Speedup divides the median whole-replay times. Machine load and the chosen trace affect timings.

**Reading coverage.** A topic counts when at least one matching handler and all its type prerequisites appear. This includes a signature alone. The last column requires a summary or full body. The objective rewards relevance and distinct topic coverage, so a higher objective can select more signatures and fewer detailed handlers. No model answered these incidents. All three arms satisfied 479 of 479 prerequisite checks. Effective input cost was 74,205.1 token equivalents in both CELF modes and 74,208.1 in auto.

**Checking optimality.** Every common CELF output field matched on all 80 turns. Rust and the current Python reference returned identical automatic plans and search diagnostics. Only the Rust implementation of automatic search was timed. A separate [integer dynamic program](../bench/replay_optimum.py) verified all 80 optimal values from the workload's raw edges and weights. It tries every selection in each group of four related handlers, then charges for each required type once even if several groups share it. The gap is the percentage by which the greedy score falls short of the best attainable score. The mean gap was 1.11%, the maximum was 7.85%, and 42 turns improved by more than numerical noise. The largest search in this replay visited 20,016 nodes. The search limit is 200,000. When that limit is reached, or when the request has more than 64 active candidates or 4,096 detail choices, automatic search returns the greedy result and reports the reason. Active candidates are items that could add value within the budget plus their prerequisites.

**Historical benchmark.** The public repository starts with a clean snapshot. Only the original development checkout contains the baseline commit needed to rerun this comparison. For checks available from a public clone, see [Correctness and integration](#correctness-and-integration). Benchmarking requires the native release build. A source archive without Git history can run the engine and correctness tests independently.

~~~sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install maturin
CARGO_BUILD_JOBS=1 maturin develop --release --locked
PYTHONHASHSEED=0 python -B bench/version_benchmark.py --trials 15
~~~

The [five-way replay](../bench/results/replay_bakeoff.json) and [four-language kernel experiment](../bench/results/polyglot_bench.json) preserve the original prototype evidence. The kernel experiment times a smaller, different operation. The speedups above use the whole agent turn.

## Correctness and integration

From the checkout with Python 3.10+, Rust 1.85+ and Node 22+, run **python3 scripts/check.py --differential**. Cargo runs one build job at a time. This verifies that the original behavioral contract and its test harness match their pinned fingerprints. It also checks Rust formatting and Clippy, the workspace, Python tests, JS syntax, Node bridge, recorded replays, token accounting, notebook source freshness and both differential modes. The optional diff scanner checks changed lines for hidden errors, disabled tests and warning suppressions. If you have one locally, append **--breaker /path/to/scanner.py --base bf9ffc4** to scan the release diff.

The harness compares each turn, including the physical prompt, token counts, packed slices, solver diagnostics, reasons why a matching rule fired and stream state outputs. [CELF](../bench/results/differential.json) and [automatic search](../bench/results/differential-auto.json) each replay the same 5,000 sequences of requests and edits. The mulberry32 pseudorandom generator uses seed 20261221 to reproduce all 32,477 turns in each mode. The [sealed contract](../contracts/.contract-lock.json) retains pin **01ce0631e2408205935fcec9d37256d45dadcdf107292c93b7cb5056858ec4be**.

### Check Causal Slab without listening sockets

Use the following commands from the repository root in a restricted build environment. The offline transport switch runs the service assertions through local pipes and direct HTTP handlers. The daemon tests always use in-memory clients and listeners. For offline Rust builds the locked crates must already be cached.

```sh
export ECS_TEST_OFFLINE=1 ECS_TEST_LIVE_HTTP=0 CARGO_NET_OFFLINE=true GOPROXY=off
python3 -B scripts/check.py
python3 -B scripts/check_quickstarts.py
(cd sdk/go && CGO_ENABLED=0 go test -count=1 ./...)
(cd sdk/go && CGO_ENABLED=1 go test -race -count=1 ./...)
(cd sdk/go && CGO_ENABLED=0 go test -count=1 -v ./cluster -run 'TestPrefixBlockHitRate|TestSubMillisecondLocalFailover')
```

The last command reports page hits on a deterministic workload and local failover time after a health change. It excludes failure detection and network time. Use the [cluster guide](slabd.md) for workload details and the [recorder example](studio.md) for a local end-to-end replay.

### Optional integrations

For the full optional checks, use **Python 3.11+** for the pinned Tree-sitter grammars. Start with the virtual environment and release build above. The explicit fetch commands download public model vocabularies. These tests need no model weights.

~~~sh
python -m pip install -r requirements-compiler.txt mcp==2.4.0
python -m pip install tiktoken nbformat tokenizers==0.22.2 huggingface-hub==0.36.0 playwright
python scripts/fetch_ranks.py target/ranks
GRANITE=$(python -c 'from bench.gpu_replay import MODEL, REVISION; from huggingface_hub import hf_hub_download; print(hf_hub_download(MODEL, "tokenizer.json", revision=REVISION))')
python scripts/check.py --compiler --native --mcp --differential --ranks-dir target/ranks --granite-tokenizer "$GRANITE"
python scripts/verify_bpe.py --ranks-dir target/ranks --stock
python bench/compiler.py
python -m playwright install chromium
python scripts/check_lab.py
~~~

- The [byte pair encoding (BPE) test collection](../bench/results/bpe.json) covers 530 texts per vocabulary, including long repetitions, Unicode, punctuation, whitespace and special-looking literal text. The [360 priced turns](../bench/results/physics.json) cover four tokenizers and six profile settings.
- The [compiler report](../bench/results/compiler.json) records every audited atom and detail level, all ten query results and measured cl100k savings against the same selected atoms at full detail. The guarantee covers resolved edges. See [linker limits](auto-mipmap.md).
- Browser tests drive both file and live lab modes at 1,300 and 390 CSS pixels. They exercise late replies, profiles, cache expiry, evidence budgets, keyboard block navigation and cases where a tokenizer joins text across a block boundary. A phone viewport is a browser simulation.

## Agent integration

`--mcp` starts a real Python MCP client and a local server subprocess. It checks the fixed source directory, edits, input limits, failed parses, read-only discovery and both sample budgets. Installer tests simulate the registration commands. The [setup guide](../bindings/mcp/README.md) shows how to verify a real client in your own environment.

The standard Python tests replay the [recorded agent benchmark](agent-benchmark.md) offline. They check input hashes, per-case ordering, source selection, repair grades and totals. Running the model is a separate, optional step.

## Colab GPU experiment

Upload [the notebook](../notebooks/colab_vllm_kv_parity.ipynb) alone to a fresh free T4 runtime. The pinned environment and Python sources are inside it. The hardware step runs two page-alignment probes, clears vLLM's prefix cache between arms and compares each measured cached-token count with its prediction. A mismatch, missing counter or invalid time to first token raises an error. Preserve the CSV even if the run stops early.

The checked-in [CPU preflight](../bench/results/gpu_preflight.json) preserves the offline CPU prefix-tree baseline (with the GPU replay harness migrated to enterprise-portable **IBM Granite `ibm-granite/granite-4.2-3b`** / `ibm-granite/granite-4.0-1b`). It predicts 5,110 prefill tokens for ContextMMU and 13,848 for in-place updates. An independent tree of every earlier prompt agrees on all 120 prefixes. These are CPU predictions only. GPU equality and observed TTFT require a CUDA run. The notebook writes measured results separately.

After changing a bundled source file, run **python scripts/build_notebook.py**. Verify the regenerated artifact with **python scripts/check_notebook.py --tokenizer "$GRANITE"**. This runs the embedded CPU cells in an empty directory using a local tokenizer cache.
