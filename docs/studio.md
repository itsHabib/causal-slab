# Inspect a failed save after the agent has stopped

A test rejected a partial write, the implementation has since changed, and the previous agent is offline. Open the local Flight Recorder to see which revision made the test's conclusion stale, why the proposed fix failed and which evidence the next reviewer can still use.

## Export a session

Run either command in a directory with a journal. Use `--session` for a named session. Both defaults are `root`. No web server, model or network access is needed to open the HTML.

```sh
ecs studio --out flight-recorder.html
python3 -B -m ecs studio --db checks.db --session root --out checks.html
```

Python supports SQLite and the append-only native Go journal. It also exposes `from causal_slab import export_studio` and `export_studio("checks.db", "checks.html", session="root")`. The Go SDK has the same UI embedded in the binary.

```go
err := ecs.ExportStudio("checks.db", "checks.html", ecs.StudioOptions{SessionID: "root"})
```

From `sdk/go`, run `CGO_ENABLED=0 go run ./cmd/slab-studio --db local.db --out local.html`. Native input needs only the compiled binary. For SQLite input a static build uses Python's standard `sqlite3` module in an isolated read-only process. A cgo build reads SQLite directly. This export option does not enable SQLite writes in the static SDK.

## Read the timeline

Generate a five-revision example from the repository root. Choose a new database name. The fixture and tests run in a disposable directory.

```sh
python3 -B examples/flight_recorder.py --db demonstration.db --out flight-recorder.html
```

| Revision | Look for |
|---|---|
| 1 | The initial declarations and two passing tests. No user conclusions yet. |
| 2 | `save-complete` and `retry-bound` cite separate tests. |
| 3 | The rule accepts five bytes out of twenty. Press **Replay** on the preselected `limits/rules.py`. The edited body, declaration, caller, test and its two conclusions appear in order. Open **RuledOut** and select the failed fix to read the assertion. |
| 4 | The stricter rule returns and both tests pass. Find `save-complete` under **Still stale**. The test has new evidence and the conclusion still cites the old revision. |
| 5 | The reviewer records the supported conclusion. The failed fix is still available. |

The recording starts at the last invalidation when possible. Scrub the revision slider or use the arrow buttons. **Test results** lists changed outcomes recorded with `record_test`. A **Test** in the graph represents the test declaration in source. It can appear without a run. Search for a symbol even if it did not change. Select a node in the cone to see its path and its pinned revisions. Step through the hops with the second slider, **−** and **+**. Playback respects reduced-motion preferences.

A file connects visually to the bodies edited alongside it. Those membership links help you navigate. Actual invalidation follows pinned revisions. Badges show the measured time of the local graph update for the affected root. The file badge covers only that file observation. Playback speed is illustrative. Older rows without timing data have no invented measurements.

## Read the cache lanes

Why did a request miss even though another worker had the entire prefix? Run this example from `sdk/go`. It uses two local nodes, a temporary journal and synthetic token IDs. It opens no sockets.

```sh
CGO_ENABLED=0 go run ./examples/worker_replay --out workers.html
```

The reviewer warms twelve pages. The writer then edits the save rule while the reviewer is disconnected. The next identical request goes to the cold writer because the reviewer has missed the edit. Step back to revision 5 to see both cold starts. At revision 6 the peers share the failed test under **RuledOut**. At revision 7 the two workers reuse ten and eight pages after different suffix edits.

`step_prompt` in Python, `Pack` in Go and `stepPrompt` in Node record block plans. Each lane shows the latest recorded observation at or before the selected revision. The standard page size is 64 tokens. Green marks are complete frozen pages. Other current pages appear separately from the striped pages invalidated from the preceding plan. Larger plans group several blocks per mark and always show exact counts.

Local reuse compares consecutive plans from the same SDK. The [cluster daemon](slabd.md) periodically flushes its latest completed prefix per worker. Its estimate can include pages retained from older requests. An empty lane means no sample has been recorded. A missing frozen boundary is labeled as unavailable. These are cache plans and router observations. Hardware counters and request latency require separate instrumentation.

## Privacy and integrity

The exporter checks row checksums and session revision order, ignores an incomplete final native append and replaces the destination only after the full replay succeeds. Use a separate HTML path. SQLite may create its standard WAL sidecars during a read.

The file includes identifiers, paths, claim text, revision links and failure traces. Treat it as private, particularly when a trace quotes tool output. Raw facts, prompts, token IDs, cache salts and block hashes stay out of the recording. The browser receives escaped JSON, embedded styles and a local script with a hash-based content security policy. It makes no external requests.
