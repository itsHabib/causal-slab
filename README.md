# Causal Slab

Yesterday a command correctly failed when it wrote only part of its output. Today an agent changes the success check to “wrote at least one byte.” The same test now reports that five bytes of a longer reply were accepted as a complete answer.

Which conclusions should the next agent still trust? And how do you correct a long prompt without throwing away the GPU’s cached work on the unchanged beginning?

```text
writer changed  → detects short writes → safe output    RECHECK BOTH
test unchanged  → covers short writes                  STILL VALID
failed attempt  → accept any positive byte count       SKIP THIS TRY
```

Causal Slab ties conclusions to file and test revisions in a local SQLite database. It appends corrections after stable prompt text and hands the failed test to the next process.

**Try the three-worker replay** from this checkout with Python 3.10+. Watch the verifier skip the failed approach and compare bytes written with bytes requested. A model can reuse the work stored in its key/value (KV) cache up to the first changed block of prompt tokens. The replay counts matching blocks locally. It uses no GPU or model.

```sh
python3 -B examples/multi_agent_wal_dogfood.py
```

## One handoff in three languages

Run all three columns in a temporary directory with `python3 -B scripts/check_quickstarts.py`, or run left to right with a fresh `writer.db` in this checkout. Each process opens the same file. The snippets use a file map so your source stays untouched. The stale cone is the set of all claims still awaiting recheck. Python also works on its own.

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

Save the columns as `observe.go`, `derive.py` and `edit.mts` in the repository root. Use Go 1.22+ with cgo and SQLite development headers, Python 3.10+ and Node 24+.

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
| Go SDK returned an aliased slice | Skipped the failed capacity-only fix and tested a copy | 33 / 63 |
| Go course catalog missed mixed-case names | Skipped trimming alone and retested case normalization | 21 / 44 |
| Python selector accepted a short write | Skipped the positive-count check and tested exact length | 18 / 39 |

These are local plans over four turns, including the cold start. [Run the examples and see the limits](docs/DOGFOODING.md). A short `HANDOFF.md` is enough for one independent task. Use a slab when edits invalidate several conclusions or workers keep repeating failed fixes.

### Multi-GPU routing · simulation

On 4,096 requests across eight simulated workers, routing to a worker with matching prefix blocks reused **84,480 / 94,208** pages (89.67%). Round robin reused **10,230 / 94,208** (10.86%). Both peaked at four requests per worker. Measure on your serving stack before predicting latency or cost. [Earlier provider and T4 measurements](docs/legacy-benchmarks.md) used a different workload.

```sh
python3 -B bench/distributed_multigpu_cluster_bench.py --check
```

## Optional code selection

`select` finds a symbol or error in a local syntax tree and fits its prerequisites into the same budget. The Rust packer runs when the native extension is available. The Python fallback uses the same checks. The JSON receipt tells you which ran.

```sh
python3 -m causal_slab select examples/dispatch/pkg ERR_EMPTY_BATCH --budget 512 --json
python3 -m causal_slab select examples/dispatch/pkg ERR_EMPTY_BATCH --budget 140 --prompt
```

The smaller budget leaves only signatures. [Inspect the full check and choose a tokenizer](docs/auto-mipmap.md).

[SDK guide](docs/ecs.md) · [Packaging and migration](docs/packaging.md) · [Verification](CONTRIBUTING.md) · [MIT license](LICENSE)
