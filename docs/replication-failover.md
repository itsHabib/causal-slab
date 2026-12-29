# Keep a result when the primary dies

One worker saved a failing build. Another worker still holds a result from the old process. A standby must preserve the failure and reject the late result even if the source did not change. This exercise kills the actual primary, promotes the standby, then restarts the old member with its original files.

## Try two daemons over pipes

Build from the repository root with Go 1.22+ on a supported Unix host. Run the Python block from the same directory with Python 3.10+. The pair uses disposable state and opens no listening ports. `python3 -B scripts/check_quickstarts.py --epochs-only` also runs this block.

```sh
(cd sdk/go && CGO_ENABLED=0 go build -p 2 -o ../../slabd ./cmd/slabd)
```

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from benchmarks.replica_group import ReplicaGroup
from causal_slab import StaleObservation

with TemporaryDirectory() as tmp:
    with ReplicaGroup(Path(tmp), executable="./slabd") as pair, pair.client() as client:
        client.register("source")
        client.register("build", "source")
        client.commit_if_fresh(client.observe("build"), "FAIL")
        old = client.observe("build")
        pair.failover()
        try:
            client.commit_if_fresh(old, "PASS")
        except StaleObservation:
            print("Old observation rejected")
        else:
            raise RuntimeError("stale write accepted")
        current = client.observe("build")
        assert current.fresh and current.applied_lsn > old.applied_lsn
        print(old.leader_term, current.leader_term, current.value)
```

Expect `Old observation rejected` and `1 2 FAIL`. Discard rejected work. After a lost write response, inspect the target on the current primary. A write with an unknown outcome may have committed.

## Configure a pair

**Use one shared, durable fence.** Both members must see the same file, its `.lock` companion, coherent exclusive `flock` locks, atomic rename and durable directory sync. Each member needs its own local WAL and checkpoint, a unique persistent ID and the same cluster name. A separate copy of the fence on each host can admit two writers. Keep the witness independent of either process. If it is unavailable or corrupt, stop writes and preserve all files. Never reset a term by replacing the witness.

For a loopback trial use a fresh directory. Run the commands in separate terminals from the same working directory, starting `a` first.

```sh
./slabd --id a --listen 127.0.0.1:8796 --role primary --fence group.fence \
  --wal a.wal --snapshot a.snap --replicas http://127.0.0.1:8797 --replication sync-standby
```

```sh
./slabd --id b --listen 127.0.0.1:8797 --role standby --fence group.fence \
  --wal b.wal --snapshot b.snap --replicas http://127.0.0.1:8796 --replication sync-standby
```

Use `Client(["http://127.0.0.1:8796", "http://127.0.0.1:8797"])` in Python or `causalslab.NewMultiClient([]string{"http://127.0.0.1:8796", "http://127.0.0.1:8797"}, nil)` in Go. Each session pins one history and requires both the term and the applied log sequence number (LSN) to stay at least as high as every previous result. A newer term alone cannot cover a shorter log. Clients try configured peers on failed probes, reads and definitive `NOT_PRIMARY` refusals. They preserve the original observation, bind registration, linking and compaction to the probed history and never resend an ambiguous mutation.

For multiple hosts, replace loopback roots with protected endpoints and mount the shared witness with the guarantees above. The trusted protocol carries plaintext values. Restrict access to both `/rpc` and `/replicate`, including administrative actions. Use authenticated, encrypted links. The daemon also accepts `--listen unix:/path` and `--replicas unix:///path`. After an abrupt exit the Unix socket pathname may remain. Before restarting, confirm that the old process has exited and that the path is its abandoned socket. Have the operator clear that socket or configure a fresh path on both ends. The daemon never unlinks a conflicting listener on startup.

The pipe harness passes dedicated OS pipe descriptors using `--replicas pipe:readFD:writeFD` for replies and requests and `--replica-in readFD:writeFD` for inbound requests and replies. For multiple peers use a comma-separated list for each flag, with separate pipes per peer and direction. The daemon enables nonblocking I/O to enforce deadlines. Replies identify the sending incarnation. Replace interrupted or timed-out streams with fresh pipes if a frame was torn.

## Promote deliberately

1. Inspect each endpoint directly with `Client(url).info()` or Go `Info(ctx)`. A standby serves reads tagged with `role`, `history_id`, `leader_term` and `applied_lsn`. Mutations return `NOT_PRIMARY` (`-32006`) with the current member ID as `leader_hint`.
2. Choose a caught-up standby. Call its direct `promote(previous_term + 1)` or `Promote(ctx, previousTerm + 1)`. The RPC is `epoch_promote` with `min_term` set to the exact next term. A stale election or a candidate behind the confirmed LSN fails. The witness reserves the new term under lock. The candidate syncs a `TERM_PROMOTE` barrier and advances `instance_id` and `boot_gen` before serving writes. If interrupted, restart the designated member with `--role primary` to finish the reservation.
3. Restart the former primary with its original files. The fence forces it into standby, even if its startup flag says primary. Wait for the replicas before resuming synchronous writes. On the new primary, `sync_replicas()` or `SyncReplicas(ctx)` (`epoch_sync`) waits for every configured peer. The daemon also polls on `--interval`. On later restarts use `--role primary` for the current owner.

## Durability and limits

| `--replication` | Before acknowledging a mutation |
|---|---|
| `sync-standby` (default) | Local sync and durable receipts from all configured standbys |
| `quorum` | Local sync plus enough distinct standbys for a strict majority including the primary |
| `async` | Local sync only. A lagging standby must catch up before promotion, even if that requires recovering the old disk. |

Every acknowledgement also advances the shared confirmed position. Uncertain synchronous writes block publication until replication succeeds or another eligible member takes over. This is explicit failover with a shared witness. It provides no automatic election or availability guarantee during partitions.

List other members as comma-separated `--replicas` on each node. `--sync batch` independently groups local operations. `ReplicateFrom(lsn)` streams contiguous CRC32C-checked `CSW1` groups ending at barriers. A compacted prefix uses an atomic base snapshot and the remaining WAL. Each chunk records the term of its starting position. The receiver checks that term even on an empty update. Use `SyncReplicas` to reconcile a failed primary before resuming incremental transfers. Across terms a member may have a divergent unconfirmed tail at the same LSN, so the primary sends a fresh checkpoint. Registered edges, epochs, values and fact clocks travel together. Routing leases stay local. Start with fresh replicated files. Standalone [WALs](epoch-wal.md) and `--peers` gossip remain separate modes.

## Reproduce the checks

```sh
python3 -B benchmarks/failover_chaos_swarm.py --race
python3 -B examples/python/distributed_experiment_dag/main.py
```

The first command holds eight real computed results across each of four `SIGKILL` cuts and checks all 3,200 acknowledged results on both members. An independent decoder checks the snapshots, WAL barriers and committed values on both disks before each promotion and once more at the end. The [experiment](../examples/python/distributed_experiment_dag/) compares the repaired graph with a cold rebuild. Add `--tcp` to either command for loopback HTTP. Local process death does not simulate host power loss or validate a network filesystem.
