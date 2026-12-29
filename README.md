# Causal Slab

**Keep slow workers from publishing stale results.** Your service must accept 32-byte uploads. A worker builds a test binary with the 32-byte limit compiled in. Someone accidentally lowers the limit to 31 bytes. A second worker tests the new code and reports a failure. Then the old binary finishes and overwrites that failure with a pass.

Causal Slab gives those workers a shared dependency graph. Register what each result depends on, observe its versions before doing the work, then ask the Go daemon `slabd` to publish the result only if those versions still match. Changing the upload limit invalidates the checks that depend on it. Unrelated checks keep their results.

Python and Go clients use the same protocol. With a [write-ahead log](docs/epoch-wal.md), a restart restores the graph and rejects work from the previous process, even when the inputs happen to look identical. The local Python library also has an optional C11 accelerator.

## Try the same race in Python and Go

From the repository root, build the daemon with Go 1.22 or newer. The Python example needs Python 3.10+. Neither example needs a server running in another terminal.

```sh
(cd sdk/go && CGO_ENABLED=0 go build -o ../../slabd ./cmd/slabd)
```

Save either column in the repository root. Each starts a temporary daemon over pipes and plays both workers. The new worker stores `FAIL` before the old worker tries to store `PASS`.

<table>
<thead><tr><th>Python · guard.py</th><th>Go · guard.go</th></tr></thead>
<tbody><tr>
<td valign="top"><pre lang="python">from causal_slab import Client, StaleObservation

with Client.start("./slabd") as c:
    c.register("limit")
    c.register("test", "limit")

    old = c.observe("test")
    c.invalidate("limit")
    current = c.observe("test")
    c.commit_if_fresh(current, "FAIL")

    try:
        c.commit_if_fresh(old, "PASS")
    except StaleObservation:
        print("Blocked stale PASS")
    else:
        raise RuntimeError("stale result accepted")

    print(c.observe("test").value)</pre></td>
<td valign="top"><pre lang="go">package main

import (
    "context"
    "errors"
    "fmt"
    slab "github.com/itsHabib/causal-slab/sdk/go/causalslab"
)

func check(err error) {
    if err != nil { panic(err) }
}

func main() {
    ctx := context.Background()
    c, err := slab.Start(ctx, "../../slabd")
    check(err)
    defer c.Close()
    _, err = c.Register(ctx, "limit")
    check(err)
    _, err = c.Register(ctx, "test", "limit")
    check(err)

    old, err := c.Observe(ctx, "test")
    check(err)
    _, err = c.Invalidate(ctx, "limit")
    check(err)
    now, err := c.Observe(ctx, "test")
    check(err)
    _, err = c.CommitIfFresh(ctx, now, "FAIL")
    check(err)

    _, err = c.CommitIfFresh(ctx, old, "PASS")
    if !errors.Is(err, slab.ErrStale) {
        panic(fmt.Sprint("expected stale, got ", err))
    }
    fmt.Println("Blocked stale PASS")

    result, err := c.Observe(ctx, "test")
    check(err)
    fmt.Println(result.Value)
}</pre></td>
</tr></tbody>
</table>

```sh
python3 -B guard.py
(cd sdk/go && CGO_ENABLED=0 go run ../../guard.go)
```

Both print `Blocked stale PASS` and then `FAIL`. The second line reads back the failure that survived the late write. The verdicts here stand in for actual test runs. After a rejection, recompute from current inputs. Never attach a new observation to the old result. Run both snippets without saving files with `python3 -B scripts/check_quickstarts.py --epochs-only`.

## Keep the verdict through failover

A second daemon can mirror the graph and its results. [Try a primary and standby](docs/replication-failover.md) over pipes. Promotion uses a shared durable fence so restarting the old primary cannot restore its authority. Multi-endpoint clients reject a shorter history even when the term advances.

```sh
python3 -B examples/python/distributed_experiment_dag/main.py
python3 -B benchmarks/failover_chaos_swarm.py --race
```

The [six-worker experiment](examples/python/distributed_experiment_dag/) corrects one feature while two results are in flight, kills the primary and compares the repaired decision with a cold rebuild. The second command verifies 3,200 committed results across four promotions using four Go and four Python workers. Both commands start their own daemons.

## See what the guard changes

| Run from the checkout | What to watch |
|---|---|
| [Go incremental CI](examples/go/incremental_ci_orchestrator) · `(cd examples/go/incremental_ci_orchestrator && CGO_ENABLED=0 go run .)` | Four workers compile and test packages. A real edit invalidates a passing binary. In a local run the rejection took **130 µs** over pipes and the next pass skipped **14 of 16 jobs**. |
| [Python quote guard](examples/python/live_risk_quote_guard) · `python3 -B examples/python/live_risk_quote_guard/main.py` | Synthetic ticks overtake a slow model and a queued quote. Only quotes for the latest tick enter the simulated book. |
| [Crash test](docs/epoch-wal.md#reproduce-the-crash-test) · `python3 -B benchmarks/crash_torture_swarm.py` | Four Go and four Python processes make 3,200 decisions across five hard kills. Check stale writes, acknowledged mutations, torn tails and recovery times separately. |

The timing measures one stale commit round trip on a local machine. It excludes compilation, network travel and syncing a successful write. Run the Go example with `go run . -max-rejection=1ms` to check that threshold on your machine. [How to share a daemon, compact its log and handle uncertain writes](docs/epoch-wal.md).

## Replay a short write

Run this from a checkout with Python 3.10+ and open `flight-recorder.html` locally. The demo changes a disposable copy, runs both tests before and after the edit, repairs the rule and verifies it again.

```sh
python3 -B examples/flight_recorder.py
```

At revision 3, press **Replay**. Follow `complete` through `accept` to `TestGate.test_short_reply` and `save-complete`. Open **RuledOut** to see the failure. The independent retry check stays valid. At revision 4 the source is repaired, but the agent's conclusion still needs a check. Revision 5 records that check.

| To do this | Start here |
|---|---|
| Track a local Go, Python or JS/TS project without a hand-written dependency list | [Autograph and the two SDKs](docs/autograph.md) |
| Share facts and failed fixes across workers, then route a request to a current replica | [The pure Go slabd daemon](docs/slabd.md) |
| Inspect a private SQLite or native journal in one offline file | [Flight Recorder](docs/studio.md) |

## Evidence and performance

| Inside the slab | Result |
|---|---|
| [Stale-cone sweep](docs/DOGFOODING.md#stale-cone-timings) · Apple M5 | **78.4 ns** C11 with ARM64 NEON for the affected claims and their recheck order. **152.7 ns** Go `uint64` bitsets for the same seven claims on a 17-node graph. The [v0.2 report](https://github.com/itsHabib/causal-slab/blob/110641fdf9e3a50b4cc14e4baaa1c0ee24c9e68b/README.md) listed **241 ns** per C sweep. |
| [Multi-GPU prefix affinity](docs/DOGFOODING.md#the-separate-multi-gpu-routing-experiment) | **89.67%** cache hits versus **10.86%** round robin on 4,096 requests across eight simulated GPUs. |
| [Zero-dependency SDKs](docs/packaging.md) | **Go · Python · TypeScript/Node**. Static Go persists with `CGO_ENABLED=0`. SQLite shares a journal across languages. |

**Run a handoff** from the checkout. Each demo starts a fresh process. It reads the journal and skips a fix the previous process ruled out.

```sh
(cd sdk/go && CGO_ENABLED=0 go run ./examples/agent_handoff_cli)
python3 -B examples/multi_agent_wal_dogfood.py
```

## One handoff in three languages

Run `python3 -B scripts/check_quickstarts.py` to try all three columns in a temporary directory. They share a fresh SQLite file. When TypeScript changes the rule, the two claims Python derived from it need another check. Those claims form the **stale cone**. This example uses explicit pins for an in-memory rule. [Autograph](docs/autograph.md) infers the links for source declarations and named tests.

<table>
<thead><tr><th>Go · observe the rule</th><th>Python · derive two claims</th><th>TypeScript · change the rule</th></tr></thead>
<tbody><tr>
<td valign="top"><pre lang="go">package main
import "fmt"
import slab "github.com/itsHabib/causal-slab/sdk/go"
import repo "github.com/itsHabib/causal-slab/sdk/go/repobridge"
func main() {
    m, err := slab.Open("../../writer.db")
    if err != nil { panic(err) }
    defer m.Close()
    r, err := repo.SyncFiles(m, map[string][]byte{"rule": []byte("exact")}, repo.Options{})
    if err != nil { panic(err) }
    fmt.Println(r.Changed)
}</pre></td>
<td valign="top"><pre lang="python">from causal_slab import ECS
with ECS.open("writer.db") as m:
    with m.transaction():
        m.sync_files({"rule": "exact"})
        m.derive_claim(
            "detect", "Reject partial writes",
            depends_on=["repo:file:rule"])
        m.derive_claim(
            "safe", "Output is complete on success",
            depends_on=["detect"])
    print(m.store_revision)
    print(m.stale_cone())</pre></td>
<td valign="top"><pre lang="typescript">import { ECS } from "./bindings/node/ecs.mjs"
const m = ECS.open("writer.db")
try {
  const edit = m.syncFiles({ rule: "positive" })
  console.log(edit.stale_cone)
  m.recordTest("short-write", {
    passed: false,
    hypothesisId: "positive",
    trace: "Accepted 5 of 20 bytes"
  })
  console.log(m.storeRevision)
} finally { m.close() }</pre></td>
</tr></tbody>
</table>

**Go only** · Use `CGO_ENABLED=0` with Go 1.22+ and a new file path. `slab.Open` uses the [pure Go journal](docs/ecs.md#static-go-journals) with no C compiler or SQLite headers. If Python or Node will join later, start with SQLite.

**All three** · Use Go with cgo and SQLite development headers, Python 3.10+ and Node 24+. Save the columns as `observe.go`, `derive.py` and `edit.mts` in the repository root and start with a new `writer.db`.

```sh
(cd sdk/go && go run ../../observe.go)
python3 -B derive.py
node edit.mts
```

Go records `repo:file:rule` at revision 1. Python sees identical bytes, so it adds two claims without bumping that file revision. TypeScript changes the rule to revision 2. Both `detect` and `safe` become stale. A later pass can supersede a test result without erasing why the first fix failed.

For Git, start with one directory. Use `m.sync_repo(".", paths=["src"], auto_symbols=True)` for Python or `repobridge.SyncRepoWithOptions(m, ".", repobridge.Options{Paths: []string{"src"}, AutoSymbols: true})` for Go. Replace `src` with a tracked directory under the project root. [How to track one function, batch a test result and handle competing writers](docs/ecs.md).

## Mount in 10 seconds via MCP

The Model Context Protocol (MCP) server speaks JSON over standard input and output. Try it from the checkout with `python3 -m ecs mcp --db .causal-slab.db`. It waits silently for requests. For a quick diagnostic, run `python3 -m ecs mcp --self-test` instead.

Choose **one** command for a Python environment that can import this checkout. Both use the current folder for the database. [Claude Code setup](https://code.claude.com/docs/en/mcp) · [Codex setup](https://developers.openai.com/codex/mcp)

```sh
claude mcp add --transport stdio causal-slab -- python3 -m ecs mcp --db "$PWD/.causal-slab.db"
codex mcp add causal-slab -- python3 -m ecs mcp --db "$PWD/.causal-slab.db"
```

For [Cursor](https://cursor.com/guides/coding-agent-mcp) (`.cursor/mcp.json`) or [Antigravity](https://antigravity.google/docs/mcp/) (`.agents/mcp_config.json`), merge this entry into the workspace configuration. Replace the relative path with the same absolute database path in every client sharing a session.

```json
{
  "mcpServers": {
    "causal-slab": {
      "command": "python3",
      "args": ["-m", "ecs", "mcp", "--db", ".causal-slab.db"]
    }
  }
}
```

Ask the agent to call `slab_pack` with `{"files":{"rule":"exact"}}`. It records the digest and returns a prompt. Restart the client and call `slab_pack` with `{}`. Look for `repo:file:rule` under `fact_revisions` at the same revision. [All four tools and Git access](docs/ecs.md#share-a-session-over-mcp).

**Keep the database private.** It stores paths, user-supplied evidence and prompt state in plaintext. Share it only between trusted processes on one machine. Leave out `--db` for in-memory use.

## What changed in practice

| Controlled regression | What the next process did | Reusable full blocks |
|---|---|---:|
| Go SDK returned an aliased slice | Skipped the failed capacity-only fix and tested a copy | 42 / 75 |
| Go course catalog missed mixed-case names | Skipped trimming alone and retested case normalization | 21 / 44 |
| Python selector accepted a short write | Skipped the positive-count check and tested exact length | 18 / 39 |

Each fraction counts reusable 64-token blocks at the start of the prompt out of all full blocks across four turns, including the cold start. [Run the examples and see the limits](docs/DOGFOODING.md). A short `HANDOFF.md` is enough for one independent task. Use a slab when edits invalidate several conclusions or workers keep repeating failed fixes.

### Multi-GPU routing · simulation

On 4,096 requests across eight simulated workers, routing to a worker with matching prefix blocks reused **84,480 / 94,208** pages (89.67%). Round robin reused **10,230 / 94,208** (10.86%). Both peaked at four requests per worker. [Workload and method](docs/DOGFOODING.md#the-separate-multi-gpu-routing-experiment). [Earlier provider and T4 measurements](docs/legacy-benchmarks.md) used a different workload.

```sh
python3 -B bench/distributed_multigpu_cluster_bench.py --check
```

## Optional code selection

`select` finds a symbol or error in a local syntax tree and packs its prerequisites into a token budget you set. The Rust packer runs when the native extension is available. The Python fallback uses the same checks. The JSON receipt tells you which ran.

```sh
python3 -m causal_slab select examples/dispatch/pkg ERR_EMPTY_BATCH --budget 512 --json
python3 -m causal_slab select examples/dispatch/pkg ERR_EMPTY_BATCH --budget 140 --prompt
```

The smaller budget leaves only signatures. [Inspect the full check and choose a tokenizer](docs/auto-mipmap.md).

[SDK guide](docs/ecs.md) · [Packaging and migration](docs/packaging.md) · [Verification](CONTRIBUTING.md) · [MIT license](LICENSE)
