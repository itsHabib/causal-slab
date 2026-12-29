# Publish a result only while its inputs are current

Suppose one worker tests a change and another updates the source while the test runs. The first worker needs to know whether it can still post its verdict. Give both workers the **same** `slabd` address. The writer reports the edit. The test worker sends back the observation it took before compiling. The daemon checks and stores the result as one operation.

## Run a durable authority

Use Go 1.22+ on Linux, macOS or a supported BSD. From the repository root, choose a new dedicated file pair in a private directory. Keep the same ID, cluster, WAL and snapshot paths on restart.

```sh
(cd sdk/go && CGO_ENABLED=0 go build -o ../../slabd ./cmd/slabd)
./slabd --id ci --listen 127.0.0.1:8796 --wal ci.wal --snapshot ci.snap --sync batch
```

In a second terminal at the repository root, try this with Python 3.10+.

```python
from causal_slab import Client, StaleObservation

with Client("http://127.0.0.1:8796") as c:
    c.register("limit")
    c.register("build", "limit")
    c.register("test", "build")
    old = c.observe("test")
    c.invalidate("limit")
    try:
        c.commit_if_fresh(old, "PASS")
    except StaleObservation:
        print("Run the test again")
    print(c.info())
    print(c.compact())
```

Restart the daemon with the same flags. Read `c.batch_observe("limit", "build", "test")` on a new connection. The node epochs and edges survived. The boot generation advanced, so even a previously current observation will fail if you submit it now.

For Go, import `github.com/itsHabib/causal-slab/sdk/go/causalslab` and connect with `causalslab.NewClient("http://127.0.0.1:8796", nil)`. The [README](../README.md#try-the-same-race-in-python-and-go) uses a private `--stdio` subprocess instead. Both transports call the same JSON-RPC dispatcher. Standard input takes one request per line and has no peer polling.

**Keep this service private.** It trusts callers. Anyone who can reach it can read, modify or compact the graph. Files contain plaintext IDs and values. Use protected transport between machines. The file lock excludes competing writers on the same WAL. Never run independent authorities against copies of the files and assume they coordinate.

## What a worker must do

1. Register inputs before consumers. Registering the same definition is idempotent. Adding a new edge invalidates that consumer and its descendants. Cycles and missing inputs fail.
2. Observe a target **before** reading external inputs. For data already held in the graph, read the inputs and target together with `BatchObserve`. Only use a cached `value` when `fresh` is true. A worker can also compute a new result directly from the sources.
3. Tell the daemon about every source change. Committing a new value advances that node, clears downstream values and increments each affected epoch once. `Invalidate` does the same without publishing a replacement. An edit that the daemon never sees cannot invalidate anything. Coordinate external source changes and reads in the application.
4. Submit the original observation and computed result. The server compares the instance ID, boot generation, target epoch and exact direct parent epoch map under the write lock. Each parent epoch includes transitive upstream changes. The first successful commit consumes its observation. Independent branches stay valid.
5. Handle `ErrStale` or `StaleObservation` by discarding the work. A disconnect during a write is different. For `ErrUnknownOutcome` or `UnknownOutcome`, inspect the target again. Include a unique operation ID in the value if you need to recognize it. A later edit can already have superseded that value. Keep an application ledger if you need historical proof. HTTP reads can reconnect automatically. Neither SDK retries a mutation or swaps in a new observation.

The atomic boundary is publication **inside this daemon**. An external database or queue needs its own conditional write or a common serialization point. The [simulated quote book](../examples/python/live_risk_quote_guard/main.py) holds one lock across feed updates and final check plus insertion.

## JSON-RPC methods

Use `POST /rpc` with `Content-Type: application/json` and a JSON-RPC 2.0 request ID. The normal framing, trust and size rules are in the [daemon guide](slabd.md#wire-and-embedding-reference).

| Method | Parameters | Result |
|---|---|---|
| `epoch_register` | `id`, optional `parents` array | Mutation receipt |
| `epoch_link` | `id`, `parent` | Mutation receipt |
| `epoch_observe` | Nonempty `ids` array | Observations in request order from one consistent cut |
| `epoch_invalidate` | `observation` | Mutation receipt |
| `epoch_commit` | `observation`, `value` string | Mutation receipt |
| `epoch_info` | Empty object | Instance, generation, frontier, node count, recovery nanoseconds and discarded tail bytes |
| `epoch_compact` | Empty object | Current info after publishing the snapshot and rotating the segment |

An observation has `id`, `instance_id`, `boot_gen`, `causal_epoch`, `inputs`, `commits`, `fresh` and `value`. A receipt has `server_instance_epoch` (the graph mutation count) and `causal_epoch` (the target version). A boot advances `boot_gen` separately. A random `instance_id` also fences a different process with an equal generation. Error `-32004` rejects a stale guard. Storage errors use `-32005` and stop the epoch store until recovery.

A graph holds up to 4,096 nodes with up to 32 direct inputs each. IDs use the cluster's accepted syntax and at most 128 UTF-8 bytes. Results are at most 4,096 UTF-8 bytes. Split large observation batches to stay within the 8 MiB wire limit.

The original `observe`, `rule_out` and `gossip` methods keep their original meanings. With `--wal`, the replicated state and vector also survive restart. A change to a winning record invalidates a matching registered input and its dependents. Graphs and conditional results stay local to their authority. Cache estimates and routing leases start cold. The older `--journal` supports the fact journal and recorder and cannot be combined with `--wal`. Without `--wal` the epoch graph is in memory.

## What is on disk

A write-ahead log (WAL) records changes in order. The little-endian frame header holds `CSW1`, a 32-bit payload length and its complement, a 64-bit sequence, a 16-byte log identity, a one-byte kind and CRC32C over the preceding fields and payload. The segment header also binds the writer and cluster. Sequence is the boot count plus the mutation count.

A transaction contains operations followed by a matching count and sequence barrier. `--sync always` syncs each transaction individually. `--sync batch` groups up to 64 queued requests under one barrier and one sync. Both wait for the sync before publishing results or acknowledging writes. A complete group can survive even if the caller never received the response.

During recovery the daemon validates the checkpoint and log identity, checks frame lengths, checksums and sequence, and applies only complete groups. A short final header, partial payload or group missing its barrier is truncated back to the last committed boundary. A damaged complete frame, missing required checkpoint, unknown history or sequence gap prevents startup. Preserve the files and restore a known-good pair if recovery rejects them. The new boot barrier is synced before serving.

`--snapshot` names the checkpoint. Request compaction explicitly with `Compact` or `compact()`. Under the writer lock the daemon syncs a CRC32C-framed snapshot in the same directory, renames it into place and syncs the directory. It then replaces the WAL with a synced, locked segment header carrying the checkpoint sequence. A crash between renames leaves an overlapping old segment. Recovery verifies that prefix and skips changes already in the snapshot. Keep both files together after compaction. This mechanism assumes a local filesystem with reliable file locks, atomic rename and sync.

## Reproduce the crash test

```sh
python3 -B benchmarks/crash_torture_swarm.py
python3 -B benchmarks/crash_torture_swarm.py --sync always
(cd sdk/go && go test -race -count=1 ./cluster ./cmd/slabd ./causalslab)
(cd examples/go/incremental_ci_orchestrator && go test -race -count=1 ./...)
python3 -B -m unittest discover -s tests -p test_slabd_epochs.py
```

Four Go and four Python processes each make 400 decisions over the existing 256-node swarm fixture. A seeded relay orders requests over pipes. Exactly five times it holds eight in-flight results, races a separately identified write against `SIGKILL`, appends 1–37 bytes of garbage or partial frames and restarts the actual daemon. The unconfirmed write may be absent or present exactly once. Worker decisions and cut positions are reproducible. OS scheduling determines the fate of each unconfirmed write.

The supervisor independently propagates changes in topological order. It compares every observation, ordered operation payload, edge, counter, result and acknowledged frontier, including a final reopen after the last kill. It requires typed stale rejections, successful unrelated work, five clean restarts and **each** daemon recovery below 10 ms. The timer includes log open, checkpoint restore, replay, tail repair and syncing the boot fence. `process_to_info_ms` separately includes launching the executable and getting a reply. This tests process death and injected tails on the machine running it. It does not simulate loss of power or guarantee a latency on other storage.
