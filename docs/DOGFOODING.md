# What survived a handoff?

A green test stops being evidence for a release when someone edits the implementation it covered. The person picking up the change needs three things from the prior run. Which conclusions depend on those bytes? What already failed? Which check should run next?

We deliberately introduced regressions into disposable copies of working applications. The tests, source edits, process boundaries, Git scans and journal writes were real. The roles followed scripted decisions so we could count attempts. No language model chose a fix. We did not measure engineer time or GPU latency.

## Reproduce two cases from this checkout

```sh
(cd sdk/go && CGO_ENABLED=0 go run ./examples/agent_handoff_cli)
python3 -B examples/multi_agent_wal_dogfood.py
```

The [Go command](../sdk/go/examples/agent_handoff_cli/) needs Git and Go 1.22+. The static and SQLite builds produced the same four turns. The [Python replay](../examples/multi_agent_wal_dogfood.py) needs Python 3.10+. Both use temporary directories. They refuse to patch a different source expression or count an unrelated test failure as evidence.

### Go · a changed hash in a caller’s slice

1. The first process staged 15 files of the Go SDK in a new Git repository. The candidate used `slices.Clip` to keep the planner’s previous block hashes. It pinned a claim about that implementation, a claim about the test, and a third claim linking them.
2. `TestKVChainAndTail` modified a hash in the returned slice. Clipping capacity still shares the backing array. The planner reported zero reusable blocks on the next call. The bridge saved the failing assertion and ruled out `hyp:clip-capacity`.
3. Restoring `slices.Clone` copied the slice. One scan advanced `kv.go` to revision 2. The implementation and coverage claims went stale. The independent claim that the test exists stayed valid. The process signed a handover capsule with HMAC-SHA256 and flushed it to disk. The capsule summarizes usable claims, stale IDs and rejected fixes. The journal holds the graph and prior prompt state needed to check it.
4. A new process received a one-use key over stdin and reopened the database. It verified the signature, rebuilt the capsule and checked the working tree. It skipped the queued `Clip` candidate, ran seven package tests and rechecked both conclusions. Zero repeated attempts, zero stale claims left. The old failure still points to test revision 1.

The receiving process also rejects a valid signature if the graph or files have moved since signing. A rejected check does not change the journal. These are local processes sharing a secret. The signature alone cannot prove a test was honest.

### Go · the separate course CLI trial

```sh
# From sdk/go, use an absolute path to a trusted compatible checkout.
go run ./examples/agent_handoff_cli --course-root "$COURSE_CLI"
```

The optional adapter copied `go.mod` and four files under `internal/catalog` (`catalog.go`, `directory.go`, `seal.go` and `seal_test.go`). It added a [two-course fixture](../sdk/go/examples/agent_handoff_cli/testdata/course_test.go) to the copy. The original five files hashed identically before and after. Only use a trusted checkout. Copied tests execute on your machine.

The altered lookup trimmed whitespace. An exact lookup passed, but a mixed-case name failed. Restoring lowercase normalization advanced the catalog file from revision 1 to 2. Two of three claims went stale. The next process verified the capsule and skipped the trim-only attempt. Both the lookup regression and the existing catalog test passed. This exercises the real loader with synthetic input. It does not run the entire course CLI or require its private content. The public checkout includes the adapter, not the external project.

### Python · a partial write passed as complete

Three separate MCP server processes opened one named session with `--db`. We repeated the exercise in a second session in the same file for a manual baseline.

| Role | Observation | Decision |
|---|---|---|
| Lead architect | A short output write raises an error. The existing regression passes. | Record `detect-short`, `safe-output` and `coverage`. |
| Builder, before running tests | The guard changes to accept any positive count. | The file edit alone invalidates `detect-short` and its dependent `safe-output`. The unchanged test still covers short writes. |
| Builder, after running tests | The test simulates writing only five bytes. The expected error never arrives. | Rule out `truthy-write` with the assertion from test result revision 2. The test file stays at revision 1. |
| Verifier | The first queued idea is already in the handover. | Skip it, compare the write count with the requested length, rerun the test, and re-derive the two claims. |

The implementation file revisions were `1 → 2 → 2 → 3`. Test outcomes were `pass → fail → pass`. The verifier attempted one repair and avoided **one scheduled retry**. The failure remained retrievable after the pass. We counted a skipped entry in a scripted queue. A human might have chosen differently.

### Read the two prompts and the handoff

```sh
python3 -B examples/multi_agent_wal_dogfood.py --explain
```

Under `bridge_kv_plan`, compare `before_edit.prompt` with `after_edit.prompt`. Both start with the same file digest at `r1`. Here are the relevant lines, with intervening text omitted.

```text
Before
ATOM repo:file:context_mmu/__main__.py@r1
[VALID_CLAIMS]
CLAIM detect-short@r1 [requires=repo:file:context_mmu/__main__.py@r1]: Short writes raise OSError

After
ATOM repo:file:context_mmu/__main__.py@r1
SUPERSEDES repo:file:context_mmu/__main__.py@r1 -> r2
[VALID_CLAIMS]
CLAIM coverage@r1 [requires=repo:file:tests/test_query_cli.py@r1]: The suite exercises partial writes
[STALE — re-verify before use] detect-short, safe-output
```

The new digest follows `SUPERSEDES`. Only `coverage` remains in the list of valid claims. In this checkout the first five `full_blocks` hashes match. The sixth starts with `ab3a0e4` before the edit and `9970622` after it. Each block depends on the previous one, so reusing the prefix can save 5 × 64 = 320 tokens of work if those blocks are still in cache. The new prompt has seven full blocks and 29 extra tokens. Its full-block hit rate is 5/7.

The next test fails. In `verifier_input.ruled_out` the record has `id` equal to `truthy-write`, a trace containing `written=5` and `OSError not raised`, and a reference to result revision 2. Here is the dispatch decision with the patch bodies left out.

```python
ruled = {item["id"] for item in handoff["ruled_out"]}
next_try = next(name for name in ["truthy-write", "exact-count"] if name not in ruled)
assert next_try == "exact-count"
```

### How much code went away?

In the Python example, `manual` has 15 nonblank, noncomment lines and `bridge` has 2. The count includes both function declarations. The **13 lines saved** cover file hashing, fact construction, result mapping and the second call to record a rejected fix. It excludes process management, file reads, running tests and deciding which hypothesis the assertion disproves. Both adapters produced identical decisions. The manual version takes two calls on failure and lacks the bridge’s atomic pin to the exact failed test revision.

## What the cache numbers mean

Each cell counts the contiguous, matching prefix of complete 64-token blocks divided by all complete blocks in that prompt. The first turn starts cold. The examples independently recount matches. Any final partial page is allocated but cannot earn a hit.

| Check | Turn 1 | Turn 2 | Turn 3 | Turn 4 | Total | Tail tokens by turn |
|---|---:|---:|---:|---:|---:|---|
| SDK slice | 0/16 | 13/19 | 14/19 | 15/21 | 42/75 (56.00%) | 24, 63, 48, 28 |
| Catalog | 0/9 | 6/11 | 7/11 | 8/13 | 21/44 (47.73%) | 59, 40, 15, 16 |
| Short write | 0/7 | 5/7 | 6/11 | 7/14 | 18/39 (46.15%) | 28, 29, 7, 16 |

Counting every allocation including the tails changes the denominators to 79, 48 and 43. These plans use `code-v1`, the local subword estimator, with Python 3.14 and Go 1.26. Different source bytes or test messages can change the counts. Reopening the journal restores a description of the previous prompt. A real inference server also has to retain the corresponding keys and values for reuse to occur.

### The separate multi-GPU routing experiment

```sh
python3 -B bench/distributed_multigpu_cluster_bench.py --check
```

The [simulator](../bench/distributed_multigpu_cluster_bench.py) shuffles 32 agents across eight workers for 16 turns in each of eight cold trials (seed `2026122701`). Each worker has 92 pages and serves at most four simultaneous requests. In-flight pages cannot satisfy another request in the same batch. Prefix affinity hit 84,480 of 94,208 requested pages. Round robin hit 10,230. The deliberately repetitive inputs favor locality. Neither result is a hardware throughput measurement.

A separate check copied the graph to other workers and asked for claims before and after an edit. It refused 14 lagging reads and 7 invalidated reads, served 7 unaffected reads and returned zero stale results. This checks those specific interleavings. The local SQLite journal is a single-host store.

## What hurt and what changed in v0.3

- **A rescan that changes nothing should cost no revision.** `sync_repo` and `SyncRepo` reconcile tracked working bytes with the graph. Repeating a scan is a no-op. File maps support editors and CI. Deleted files keep a tombstone so a returning file cannot accidentally reuse revision 1.
- **The whole project did not fit.** Scanning this checkout with Python symbols exceeded the 8,192-token default. The rejected request left the store at revision 0. With `--path ecs/repo_bridge.py --path tests/test_repo_bridge.py` we recorded 32 roots in 2,624 tokens. The next process found no edits and matched 41/41 blocks. Use [scoped Git scans](ecs.md#share-a-session-over-mcp) for a small task. Include dependencies outside the folder if they can change the answer.
- **A file can contain several unrelated functions.** The optional Python and Go scanners hash declarations separately. Pin the file too if imports or other module state affect your conclusion. Extracting a function does not infer its dependencies.
- **Saving after each observation left awkward failure windows.** Use a single transaction for related writes. MCP can now pack files, tests and claims in one call. A conflict means someone else committed. Reread the evidence before submitting revised work.
- **A crash used to lose the prompt and the reason a fix failed.** Local `open` and `--db` persist the graph and planner. Each mutation writes a whole snapshot. Long-running, high-churn sessions can use considerable disk space. Batch related observations.
- **A turn counter in the prompt broke an otherwise identical prefix.** It now lives in the receipt. A portable local subword codec replaces byte estimates for planning. The serving model’s own IDs remain the best choice for deployment decisions.

## When I would keep HANDOFF.md

For a single decision, a log link and a next step, write the note. It is smaller, reviewable in Git and easy to skim. Use a slab when one edit can invalidate a chain of decisions, several workers need to resume independently, or a failed approach keeps coming back. You still have to explain the dependency and choose the right test. A missing edge stays missing.

## Stale-cone timings

Which claims need another check after one fact changes? In this 17-node graph, changing fact 13 reaches seven of the 13 claims. Both implementations returned the same bit mask, `0x103f` (claims 0–5 and 12). The [C11 kernel](../ecs/_native_ecs.c) also orders them into two verification waves, first 0, 3 and 12, then 1, 2, 4 and 5.

| Timed operation | Five batch means in ns per sweep | Median |
|---|---|---:|
| [C11](../bench/distributed_cloud_swarm.py) mask, topological order and waves | 72.6, 83.0, 80.5, 72.9, 78.4 | **78.4 ns** |
| [Go](../sdk/go/stale_benchmark_test.go) `PackedDAG.Descendants` returning a `[]uint64` mask | 150.5, 163.3, 152.7, 154.1, 148.2 | **152.7 ns** |

Each batch repeated the same lookup 200,000 times on an Apple M5. Apple Clang 21 (`-O3 -mcpu=native`) emitted ARM64 NEON instructions for population counts. Go 1.26.5 included four allocations per call (232 bytes). Both timers exclude graph construction, Python overhead, journal writes and network calls.

The [v0.2 report](https://github.com/itsHabib/causal-slab/blob/110641fdf9e3a50b4cc14e4baaa1c0ee24c9e68b/README.md) listed **241 ns** for a multi-claim C sweep. That figure has no matching raw sample in the repository. It also appears as a [fallback in the report generator](../scripts/hydrate_ecs_swarm.py). The [saved 17-node run](../bench/results/distributed_cloud_swarm.json) records **71.3 ns** for the C kernel. Use the paired runs above to reproduce the current figures. The older sweep and the 17-node replay do not establish a speedup.

Run these checks offline from the repository root with a C compiler, Python 3.10+ and Go 1.22+. The first command builds the shared library in `ecs/`. The second calls only the local timing function.

```sh
python3 -B -c 'from ecs.native import compile_native_library; compile_native_library()'
python3 -B - <<'PYTHON'
from statistics import median
from bench.distributed_cloud_swarm import measure_pure_c_17node_swarm_ns
samples = [measure_pure_c_17node_swarm_ns(200_000) for _ in range(5)]
if None in samples:
    raise SystemExit("C kernel unavailable or timing failed")
print(samples, "median ns", median(samples))
PYTHON
(cd sdk/go && CGO_ENABLED=0 go test -run '^$' -bench '^BenchmarkStaleCone17$' -benchtime=200000x -count=5 -cpu=1)
```

[Storage, conflict handling and SDK examples](ecs.md) · [Back to the quickstart](../README.md)
