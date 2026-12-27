# Select code for one question

An agent investigating a rejected request needs the matching function and enough related definitions to interpret it. From the Causal Slab checkout, point the query at a source directory and supply a symbol name, error code or short event. The command reads files without running the indexed project.

```sh
python3 -B -m causal_slab select examples/dispatch/pkg ERR_EMPTY_BATCH --budget 512
python3 -B -m causal_slab select examples/dispatch/pkg ERR_QUOTA --budget 512 --json
python3 -B -m causal_slab select . token_lcp --path context_mmu --budget 512 --prompt
```

The first command lists three definitions. The second finds the quota check and its account type. The third queries the Python implementation and prints the selected source. To try another checkout, replace the first argument with its directory. Use `--path` once per file or subdirectory to limit the search. Each path is relative to that directory. Include the files defining the dependencies you care about.

**Choose the output.** The table lists sizes, detail levels, direct matches and required definitions. With `--json`, `matches` lists every direct hit. Only `slices` describes what actually fit. Each slice gives its `atom_id`, `requires`, `tokens` and `level`. Levels 0, 1 and 2 mean signature, summary and body. A summary contains excerpts and may omit indentation or intervening statements. Use `--prompt` to print the exact selected text in UTF-8, including its framing. Treat that output as source data. Even the table and JSON can contain private file and symbol names.

**Check the result.** A successful selection exits 0. If nothing matches or no match fits with its prerequisites, the command exits 2 and prints a diagnostic on stderr. In these two cases `--json` also returns `no_match` or `over_budget` in `status`. Try a literal symbol or error, widen the selected paths or raise the budget. Invalid flags and unreadable inputs also fail. Check the process status before consuming any output.

## Choose a tokenizer

The default is 512 `code-v1` subwords. Use `--encoding byte` to reproduce the historical byte counts below. A model splits text into pieces called tokens. A tokenizer uses the model’s vocabulary to count those pieces. Use the same vocabulary when selecting code and when sending the finished prompt.

From the root, create a virtual environment or activate one you already use. Only the package install and first vocabulary download need network access. The download script verifies the public cl100k and o200k files and reuses verified copies.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install tiktoken
python scripts/fetch_ranks.py target/ranks
python -B -m causal_slab select examples/dispatch/pkg ERR_EMPTY_BATCH --budget 160 --encoding cl100k_base --ranks-path target/ranks/cl100k_base.tiktoken
```

The sample uses **128 of 160 cl100k tokens**. The byte count for this selection is still 491. The [cache guide](cache-physics.md) explains how adjacent pieces can change each other’s token IDs.

## Build a reusable index

For repeated questions, compile once. The graph records which definitions require others. The router matches a query against names and error codes and scores the hits.

Python and text documents use the standard library. For Rust, TypeScript, TSX and Go, install the optional Tree-sitter parsers in a **Python 3.11+** environment. This example exports a multi-language index. The file contains source code, so keep it as private as the source tree. Exporting to an existing file fails to protect prior work.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-compiler.txt
mkdir -p target
python -m context_mmu.auto_mipmap examples/dispatch --check --output target/dispatch.json
```

For a Python-only session, run the following from the checkout with Python 3.10+. The call to `require_closed` raises an error if a selected unit is missing a prerequisite.

~~~python
from context_mmu.auto_mipmap import compile_repository

idx = compile_repository("examples/dispatch", paths=["pkg"])
router, graph = idx.router(), idx.dag()
scores, reasons = router.route("ERR_EMPTY_BATCH")
plan = graph.pack(512, scores, solver="auto")
idx.require_closed({s.atom_id: s.level for s in plan.slices})
for s in plan.slices:
    print(s.atom_id, s.level, s.tokens)
~~~

Here `send_batch` is one selectable unit, called an **atom**. The pattern `ERR_EMPTY_BATCH` matches it. The graph adds `check_quota` and `Quota` first, even at signature level. Pass `**idx.engine_fields()` into an [engine configuration](../bindings/python/README.md) to reuse those atoms and patterns across turns. Count the same `[context]` and `[/context]` delimiters with the same tokenizer at both stages.

## Keep a session across an edit

The example below changes the client from an empty batch to one job. The dispatcher stays the same, so the example can reuse its index. If the indexed source changes, rebuild the index before relying on it for new evidence.

```python
from context_mmu import Engine
from context_mmu.auto_mipmap import compile_repository

index = compile_repository("examples/dispatch/pkg")
session = Engine({
    **index.engine_fields(),
    "arena": {
        "boot_blocks": [["policy", 1, "Use the latest revision of each file."]],
        "profile": {"provider": "vllm_paged", "page_size": 16},
        "tokenizer": {"kind": "byte"},
    },
    "l3_budget_tokens": 512,
})
for revision, jobs, error in [(1, [], "ERR_EMPTY_BATCH"), (2, ["ship"], "ERR_QUOTA")]:
    result = session.step({
        "event_text": error,
        "upserts": [{"key": "client.py", "tokens": 1,
                     "content": f"# client.py revision {revision}\njobs = {jobs}"}],
    })
    print(error, [part["atom_id"] for part in result["packing"]["slices"]],
          result["receipt"]["cached_tokens"])
```

The two events are simulated. The first selects the dispatcher, policy and type. The second selects just the policy and type and predicts 160 reusable byte tokens. With a cache profile active, the engine replaces the placeholder sizes of 1 with measured counts. The 512-token limit here covers temporary code only. The [complete prompt](../bindings/python/README.md) is available as `result["receipt"]["cache"]["rendered_prompt"]`.

## What the graph represents

Each declaration has a signature, a summary and a full body with its location. A summary adds any extracted documentation, conditions, assertions and errors. When none exist, it points to the line number. If the source would cost as little as its summary or less, the compiler includes both at level 2 so that each higher level costs more than the last. The token counts include the delimiters.

The linker resolves static local imports, aliases, type references, named calls, selected typed receivers and inline documentation references. Cycles form one atom containing every member. The manifest retains the original references for independent closure checks. Every resolved edge requires at least the target signature. Ambiguous external names, dynamic dispatch, wildcard imports, reflection, macro expansion and code generated at build time can escape static resolution. Closure is a guarantee over the resolved graph. It says nothing about references the front ends did not recognize.

Directory traversal excludes hidden directories, symlinks, generated builds, dependency trees and virtual environments. Scope indexing with repeated **--path** arguments. Only include source you intend to place in the prompt.

## Reproduce the measurements

Install the grammar wheels and tiktoken, fetch the [rank tables](cache-physics.md), then run the following.

~~~sh
cargo build -j 1 -p context-mmu-cli
python3 -m unittest discover -s integration -v
python3 bench/compiler.py
~~~

The [results](../bench/results/compiler.json) include one check per atom per detail level, live Rust queries, budgets, measured cl100k IDs and a manifest fingerprint. The denominator for savings is the full-detail rendering of **the same selected atoms**. The audit checks the original references as well as the graph after grouping cycles. The sample tests also name required edges in all four languages to catch incomplete extraction.
