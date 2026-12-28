# Which claims need another test?

You change one function in a file containing two checks. A claim about the other function still has evidence. A claim about the changed function needs another look, as does anything derived from it. For a source tree, start with [Autograph](autograph.md) to infer dependencies and [Flight Recorder](studio.md) to follow the resulting changes. The example below uses explicit links for an in-memory snippet. Try it in an empty directory with the [Python package](packaging.md) available.

```python
from causal_slab import ECS

code = "def complete(n, total): return n == total\ndef retries(): return 2\n"
with ECS.open("checks.db") as m:
    with m.transaction():
        m.sync_files({"out.py": code}, auto_symbols=True)
        m.derive_claim("exact", "Reject short writes",
                       depends_on=["repo:symbol:out.py#complete"])
        m.derive_claim("safe", "Success means the whole reply was written",
                       depends_on=["exact"])
        m.derive_claim("limit", "Retry twice", depends_on=["repo:symbol:out.py#retries"])

with ECS.open("checks.db") as m:
    edit = m.sync_files({"out.py": code.replace("== total", "> 0")}, auto_symbols=True)
    assert edit["stale_cone"] == ["exact", "safe"]
    m.record_test("short-write", passed=False, trace="accepted 5 of 20 bytes",
                  hypothesis_id="positive", description="Any progress is enough",
                  invariants={"reply": "Report success only after writing the whole reply"})
```

The claim `limit` stays current. Recheck `exact` first. If it fails, the old proof for `safe` is unusable too. Fix the implementation, scan again, run the test and derive any warranted claims against the new evidence. A green test revises `test:short-write`. It does not remove the old counterexample.

## What to observe

| Input | Python | Go (`repobridge`) | Node |
|---|---|---|---|
| Git working tree | `m.sync_repo(root)` | `SyncRepo(m, root, nil)` | Supply a file map |
| Changed paths | `m.sync_files(files)` | `SyncFiles(m, files, Options{})` | `m.syncFiles(files)` |
| Removed path | `None` | `nil` slice | `null` |
| Existing test result | `m.record_test(name, passed=...)` | `RecordTest(m, TestReceipt{...})` | `m.recordTest(name, {passed: ...})` |

Call the bridge after a checkout, edit or test. There is no background watcher. It never runs your tests. An unchanged digest keeps its revision. A scan returns changed IDs and revisions plus the **entire current** stale cone, including earlier unresolved claims. Only explicitly declared dependencies participate. A hash cannot infer that one function consults a global variable. Pin that dependency as well.

- **Git** reads tracked regular files from the project root, including unstaged edits. Untracked files, symlinks, submodules, common scratch files, SQLite databases and sidecars are excluded. A path missing from a full scan becomes a tombstone. Keep one project per session. Pause writers or rescan after edits if you need a consistent tree.
- **Size the task.** Pass `paths=["src", "tests/check.py"]` in Python or `Paths: []string{"src", "tests/check.py"}` in Go's `Options`. These are literal paths. Deletions count only inside the selected trees. An edit outside them is invisible until you scan that path again. Include all files supporting the decision.
- **Maps** use relative paths with forward slashes. Omitted paths stay unchanged unless you request a full snapshot. Empty content is a real file. `repo:file:` prefixes escaped paths. `repo:symbol:` adds `#` and the escaped declaration name.
- **Symbols** are opt-in. Python `auto_symbols=True` tracks top-level Python functions, classes and methods. Go `Options{AutoSymbols: true}` tracks Go functions and methods. Both parse syntax locally. Check `unparsed` for ambiguous, invalid or oversized sources (limit 1 MiB). The file digest still updates and the old symbol inventory is retired. Pass an explicit complete map of symbol names to source bytes per file to override discovery, including in Node. Updating a file without a fresh inventory invalidates old symbols for that file.
- **Test receipts** store a result fact. For failures supply a trace and, only if the trace rules out a specific explanation, a hypothesis ID. The bridge calls `RuleOut` for that ID. Give a permanent rule a name and its text in `invariants`. The rule stays at the front of the prompt as a pin. A failing suite alone cannot tell you which proposed fix failed. Remove sensitive values from traces before recording them.

## One local database, multiple processes

Use `ECS.open(path, session_id="reply")`, Go `slab.OpenWithOptions(path, slab.StoreOptions{SessionID: "reply"})` or Node `ECS.open(path, {sessionId: "reply"})`. The default session is `root`. Close handles when finished. New sessions start at store revision 0. Each successful change commits one checksummed JSON snapshot. SQLite stores it in the `slab_journal` table. The store revision covers the whole session. Each fact or claim also has its own independent revision.

| Step | Python | Go | Node |
|---|---|---|---|
| Batch changes | `with m.transaction():` | `m.Update(func(tx *slab.Slab) error { … })` | `m.transaction(tx => { … })` |
| Check revision | `m.store_revision` | `m.StoreRevision()` | `m.storeRevision` |
| Writer conflict | `StoreConflict` | `errors.Is(err, slab.ErrStoreConflict)` | `StoreConflict` |
| Adopt winning state | `m.refresh()` | `m.Refresh()` | `m.refresh()` |

In Go and Node operate only on the supplied transaction handle. Return the Go error or throw on failure. Await the transaction if a Node callback returns a promise. Until it settles the original handle is busy. Use the SDK mutation methods so changes are journaled. Keep file edits, test execution and other side effects outside transactions.

If two writers observe revision 4, only one can append revision 5. The losing transaction rolls back. Refresh and examine the changed evidence before recomputing the losing claim. Pin `[id, revision]` instead of a bare ID when passing work between processes. A blind retry could attach yesterday’s conclusion to today’s test.

Try a race using the database from the first example. The second handle sees the same symbol revision. It cannot commit its conclusion once the first handle has repaired the code.

```python
from causal_slab import ECS, StoreConflict

key = "repo:symbol:out.py#complete"
with ECS.open("checks.db") as editor, ECS.open("checks.db") as reviewer:
    seen = reviewer.graph.get_fact(key).rev
    editor.sync_files({"out.py": code}, auto_symbols=True)
    try:
        reviewer.derive_claim("broken", "Accepts partial writes", depends_on=[(key, seen)])
    except StoreConflict:
        reviewer.refresh()
        assert reviewer.graph.get_fact(key).rev > seen
        assert reviewer.graph.get_claim("broken") is None
        print("Run the short-write test again")
    else:
        raise AssertionError("A stale review was committed")
```

Here `code` is the original definition above. The reviewer needs a new test against the edited file. Changing the pin alone would lose the link between evidence and conclusion.

SQLite’s write-ahead log (WAL) with full synchronization protects commits. The journal compares the latest revision and checksum inside a write transaction. A new handle seeks to the newest row and validates its checksum without replaying earlier turns. A bad head is an error. Recovery cost scales with the current snapshot size. Each append writes the full state. SQLite checkpoints can recycle the `-wal` file while all committed rows remain. There is no automatic pruning.

Keep this plaintext file on a trusted local filesystem with working SQLite locks. Keep the directory and its sidecars private. Use a SQLite-aware backup or close every writer before copying. A checksum detects accidental damage. Anyone with write access can replace data and recompute it. Signed handovers require a separate trusted key. [Example with a fresh verifier process](../sdk/go/examples/agent_handoff_cli/).

### Static Go journals

Set `CGO_ENABLED=0` and call `slab.Open("agent.db")` on a **new path**. Go uses a single private file. File extensions do not select the format. The same transaction, session, conflict and refresh APIs work in both builds.

| File on disk | Go with cgo disabled | Go with cgo enabled | Python, Node, MCP |
|---|---|---|---|
| New path | Creates a Go journal | Creates SQLite WAL | Creates SQLite WAL |
| Go journal | Reads and appends | Reads and appends in place | Unsupported |
| SQLite database | Returns `ErrStoreUnavailable` | Reads and appends | Reads and appends |

Keep separate paths for Go-only and shared work. Choose the first writer before starting other processes. Go serializes initialization of new paths and existing empty files. An empty file takes the format of the first writer. There is no automatic format conversion.

The native writer takes an operating system lock, compares the session revision and checksum, appends one full snapshot with a SHA-256 digest and commit footer, then syncs the file before returning success. The next opener seeks backwards to validate the two latest revisions of the requested session. With interleaved sessions it may read intervening records. A partial final append triggers a forward scan. Readers ignore that suffix. The next successful writer replaces it under lock. A damaged complete head raises `ErrStoreCorrupt`.

Use a trusted local disk with reliable file locks and sync. The Go journal uses `flock` on Linux, macOS and the supported BSDs, and `LockFileEx` on Windows. Other ports fail closed. Windows has no directory sync here. The journal contains plaintext, grows by one snapshot per commit and has no automatic pruning. Close all handles before moving or backing up the file. Recovery tests cover process exit, competing writers and interrupted appends. They do not simulate a drive losing power or detect removal of whole committed records from the end of a file.

## Share a session over MCP

Try this from the Causal Slab checkout. The server will read only the two named files from the Git working tree. Omit `--repo` and both `--path` flags to allow only caller-supplied evidence. The server accepts newline-delimited JSON-RPC on standard input.

```sh
python3 -m ecs mcp --db .causal-slab.db --session bridge --repo . \
  --path ecs/repo_bridge.py --path tests/test_repo_bridge.py
```

After connecting a [client](../README.md#mount-in-10-seconds-via-mcp), call `slab_pack` with `{"sync_repo":true,"auto_symbols":true}` to scan the selected files. Repeat `--path` for each relevant file or directory. Without it the server scans the whole checkout, which can exceed the default 8,192 tokens. For a smaller task start a new session with narrower paths. Reducing the scope in an existing session preserves earlier observations outside the scope.

For a self-contained example, use the following arguments **instead**, in a fresh session without Git access.

```json
{
  "files": {"rule": "positive"},
  "tests": [{"name": "short-write", "passed": false, "trace": "accepted 5 of 20 bytes",
             "hypothesis_id": "positive", "description": "Any progress is enough"}],
  "claims": [{"id": "broken", "claim": "Partial replies pass",
              "depends_on": ["repo:file:rule", "test:short-write"]}],
  "query": "Which fix have we already tried?"
}
```

1. Save `store_revision` from the result. Restart with the same path and session. Call `handover_capsule` with `{}` to recover the counterexample.
2. Call `slab_pack` with `{"files":{"rule":"exact"}}` to invalidate `broken`. Use `belief_invalidate` for ordinary non-file facts.
3. Call `prefix_route` with `{"workers":["one","two"]}` to select a worker. The tool makes a routing decision locally. It sends no prompt.

Each call refreshes the handle. Pass `expected_revision` with a previous store revision to reject intervening edits. `expected_rev` on `belief_invalidate` checks only the named fact. Even a successful pack can advance the store revision by updating the previous prefix. Over-budget batches fail atomically. Keep requests and session contents small (1 MiB limits). Clients can pass the returned data on to their model provider.

## Run the HTTP service

Use `python3 -m ecs service --host 127.0.0.1 --port 8795` for a local process. Without storage configuration everything is in memory. `--quota-db PATH` persists quota state only. `--db PATH` persists quota, ownership and slab contents. For the Python service constructor, `db_path=path` alone keeps the quota-only behavior. Add `persist_slabs=True` to opt in.

Use a separate private database for this service. Only HTTP sessions registered to the original owner can resume via the API. A local SDK with filesystem access bypasses HTTP authorization. The service generates its signing secret in memory unless configured with `ECS_CLOUD_HMAC_SECRET`. Verifying signatures across restarts requires the same secret. No secret belongs in a snapshot, prompt or source file.

## What a prefix match means

`m.step_prompt(query=...)` packs the Python prompt. Compare only full blocks with the prior packed turn. Given identical UTF-8 prompt text, token IDs, page size and cache salt (a string that separates plans for different models), all three planners produce identical block digests. Whole prompts can differ between renderers. Switching SDKs restores evidence and may require a cold plan. The [dogfood report](DOGFOODING.md) shows what actually matched.

Python payload helpers `to_vllm_granite_request`, `to_anthropic_messages`, `to_openai_messages` and `to_gemini_contents` build requests locally. A provider must actually retain and reuse the corresponding prefix for a plan to save work.
