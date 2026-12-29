# Route a request to a worker that has seen the edit

Two agents are working on a failed save. One proves that accepting a short write loses data. The other is cut off from the network and still wants to try that fix. The first agent can record the failure in `slabd`, pass the returned revision vector to the next request, and keep that request off a worker that missed the change. When the link recovers, the two nodes exchange their observations and retain the failed fix.

If workers need to reject stale results at publication, use the [guarded commit API and crash recovery guide](epoch-wal.md). The replicated facts and routing API below can share the same daemon. For a single writer with a hot standby, use [WAL replication and explicit promotion](replication-failover.md) instead of gossip.

## Try two nodes

From `sdk/go`, build once with Go 1.22 or newer. The static build uses the native Causal Slab journal. Each process needs a **unique, stable ID and its own local file**.

```sh
CGO_ENABLED=0 go build -o slabd ./cmd/slabd
./slabd --id a --listen 127.0.0.1:8811 --peers b=127.0.0.1:8812 --journal a.db
```

In a second shell in the same directory, start the other worker.

```sh
./slabd --id b --listen 127.0.0.1:8812 --peers a=127.0.0.1:8811 --journal b.db
```

Use a third shell to record the failed fix on A and ask B for a read that includes A's first write. Start with fresh journals for the exact counters in this example.

```sh
curl -sS -H 'Content-Type: application/json' http://127.0.0.1:8811/rpc \
  -d '{"jsonrpc":"2.0","id":1,"method":"rule_out","params":{"id":"short","description":"Accept a positive byte count","falsifying_trace":"5 bytes written, 20 expected"}}'
curl -sS -H 'Content-Type: application/json' http://127.0.0.1:8812/rpc \
  -d '{"jsonrpc":"2.0","id":2,"method":"state","params":{"min_clock":{"a":1}}}'
```

The first response contains `result.clock`. Pass that whole object as `min_clock`. B returns error `-32001` until it has incorporated the write. Retry the read after the next exchange and inspect `result.state.records.short.falsifying_trace`. Stop B, write on A, then restart B with its original arguments to try catch-up.

**Keep the endpoints private.** The daemon defaults to loopback and implements a trusted-peer protocol. Anyone who can reach it can read, mutate and replicate state. Use an authenticated, encrypted transport or a protected proxy between machines. Cumulative snapshots contain plaintext observations and traces. A cluster name separates replication groups and provides no access control.

## Route frozen prefixes

Use one router for the reservations in a pool. A node represents a worker. It chooses where to send a request. Your inference client sends the prompt to that worker, then reports completion to the router that issued the ticket. All workers in the pool must share a model, tokenizer and cache namespace.

```go
// import slab "github.com/itsHabib/causal-slab/sdk/go"
// import "github.com/itsHabib/causal-slab/sdk/go/cluster"
func reserve(node *cluster.Node, frozenTokenIDs []uint32, floor cluster.Vector) (cluster.Reservation, error) {
    planner, err := slab.NewKVBlockTablePlanner(cluster.PrefixBlockSize, "model-v1")
    if err != nil {
        return cluster.Reservation{}, err
    }
    return node.Route(planner.HashBlocks(frozenTokenIDs), floor)
}
```

Pass only the frozen token IDs. `HashBlocks` chains complete 64-token pages and omits the partial tail. If a slab already packs the right model tokens with 64-token pages, pass `bundle.PrefixHashes` directly. The router compares contiguous prefixes, breaks ties with the existing consistent hash ring, and reserves a slot atomically. A worker must cover both the local committed vector and the caller's `floor`.

Call `node.Complete(reservation.Ticket, success)` once. A failure releases capacity. A success also updates that worker's bounded page cache estimate. For transport loss, call `node.MarkDown(reservation.Worker)` and route again. This drops all tickets and estimates for that worker. Successful peer exchange restores eligibility when its clock catches up. A peer starts cold after a process restart or a reported local outage, even if its clock did not change between polls.

A node defaults to four slots and 4,096 estimated pages per worker. Use `--slots`, `--cache-pages` and `--lease-ttl` to adjust capacity and the 30-second reservation timeout. Leases expire locally. No router can infer an unreported eviction on a GPU.

## Wire and embedding reference

`cluster.NewNode(cluster.Config{ID: "a", Peers: []string{"b"}, Journal: "a.db"})` returns an embeddable `http.Handler`. Use `POST /rpc` with `application/json` or pass newline-delimited requests to `node.ServeJSON(stream)`. Each frame carries one JSON-RPC 2.0 request. Omitting `id` makes it a notification. A `route` notification is ignored because a reservation needs a return ticket. Batch arrays are unsupported. `node.HandleRPC(raw)` handles the same bytes directly. Always close the node to flush worker samples.

| Method | Named parameters | Result |
|---|---|---|
| `observe` | `id`, `content` | Updated `clock`. An identical observation is a no-op. |
| `rule_out` | `id`, optional `description`, nonempty `falsifying_trace` | Updated `clock`. Further observations of that ID fail with `-32002`. |
| `state` | Optional `min_clock` | Node ID, cache generation, worker readiness and cumulative `state`, or `-32001` if behind. |
| `gossip` | A complete `state` object | Node ID, cache generation, worker readiness and merged `state`. |
| `route` | `prefix_hashes` in order, optional `min_clock` | `worker`, `ticket`, `blocks`, `reused`, or `-32003` if no fresh worker has capacity. |
| `complete` | `ticket`, boolean `success` | `true` for a live reservation. |
| `worker_down` | `worker` ID | `true` after fencing the worker. A local outage is advertised to peers on their next poll. |
| `worker_up` | This node’s `worker` ID | `true` after resuming local work. Remote workers rejoin via successful exchange. |

The handler accepts an empty hash list for a cold request. Hashes use lowercase SHA-256 hex. The router cannot verify the tokenizer from those hashes. `cluster.NewClient(root, transport)` accepts a custom `http.RoundTripper`. Call `node.Sync(ctx, id, client)` periodically for each peer, or supply health directly with `ReportWorker` and `MarkDown`. No network call occurs inside `Route`.

## Convergence and recovery

- Each writer increments its own vector component. Merge takes the maximum per component, including losing concurrent writes. The sum of the vector at write time strictly increases along causal paths. For two live observations of one ID, the higher sum wins, then the lexicographically greater writer ID. This deterministic choice discards the competing value. A tombstone always wins over a live observation. Competing traces follow the same ordering.
- An isolated node cannot know about unseen writes. Use the latest client vector on reads and routes. A node can continue accepting its own writes during a partition. `--peers` takes comma-separated `id=URL` entries or plain `host:port` when the address also serves as the writer ID. Each peer has an independent exchange loop. Defaults are `--interval 1s` and `--timeout 500ms`.
- This protocol sends complete snapshots. Forward the entire returned state including `record_count`. The count catches dropped records even on a fresh receiver. It does not authenticate a peer. Keep the **combined** encoded state within 4 MiB including envelope overhead, with at most 256 writer IDs per `--cluster`. Oversized writes or merges fail visibly. RPC frames are limited to 8 MiB. IDs beginning with `cluster:` and the literal fact value `[RULED_OUT]` are reserved.
- Acknowledged writes commit the vector, facts and failed-fix ledger together. `--journal` uses a dedicated local root session. Omit it for in-memory trials. If a writer loses its history, retire that ID and configure a new one on its peers. A peer cannot advance a writer's own sequence for it.
- Facts use their original IDs in the journal. A failed fix leaves a retirement marker and a separate `cluster:ruled:<id>` hypothesis, so a prior fact can never block a tombstone. A replicated edit invalidates ordinary local claims pinned to that fact. Claims, cache estimates, reservations and process identity stay local. Never run a competing journal writer.
- `Flush` saves the most recent successful prefix sample per worker between checkpoints. The daemon flushes periodically and on shutdown. The flight recorder shows estimated reusable pages at admission and the number of blocks past the first mismatch with the preceding completed prefix. The journal contains block hashes. The HTML export omits them.

## Reproduce the offline checks

For an interactive example, [record a warm worker falling behind an edit](studio.md#read-the-cache-lanes) with two nodes and no sockets.

```sh
CGO_ENABLED=0 go test -count=1 -v ./cluster ./cmd/slabd
CGO_ENABLED=1 go test -race -count=1 ./cluster ./cmd/slabd
```

The tests drive JSON-RPC through in-memory streams and HTTP handlers. They cover partition healing, reordered delivery, stale read fences, concurrent falsification, restart, cache loss and shutdown. The routing test uses eight cold trials, 32 shuffled clients, eight workers and 16 turns. Each request has 22 stable pages and one changing page. An independent residency check counted **84,480 of 94,208 pages reused (89.674%)** on this deliberately repetitive workload.

The failover test times a local health update and the next 22-page routing decision. It requires the 95th percentile below one millisecond for both a dropped worker and a lagging worker. Detection time, network latency and model execution are outside that measurement. The tests use synthetic token IDs and no GPU.
