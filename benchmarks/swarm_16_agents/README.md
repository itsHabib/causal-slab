# Can a queued rollout still trust its probes?

A worker schedules a rollout. Another worker changes a probe that the rollout
depends on, or records a failed fix. This benchmark compares how often the
original plan executes stale and how much local work prevents that outcome.
All probes, fixes and actions are synthetic. No deployment runs.

## Reproduce

Use Python 3.10+, Go 1.22+, and a POSIX host with loopback and `ps`. Enable
cgo with SQLite development headers for the extra Go persistence check.
On a Mac with an external checkout, set `COPYFILE_DISABLE=1`, set `TMPDIR`
to your scratch directory and set `GOTMPDIR` to a `go-tmp` directory on APFS.
The runner builds static binaries in the sibling `causal-slab-swarm16-bin`
directory and keeps barriers and SQLite on that volume. On hosts without
these variables it uses system temporary storage.

Run from the repository root.

```sh
python3 -B benchmarks/swarm_16_agents/run_benchmark.py
```

Open `benchmarks/swarm_16_agents/results.json` for aggregate metrics and individual
reports. `replay_trace.json` holds the graph, 60 sampled operations in logical
sequence order, and the three outcomes for each step. Competing writes can
finish in either order. Clocks, durations and resident memory vary by run.

If TCP or `ps` is blocked, run

```sh
python3 -B benchmarks/swarm_16_agents/run_benchmark.py --in-memory-smoke
```

This starts the same 16 processes and relays JSON-RPC over pipes to a Go
`cluster.Node`. The relay serializes requests. Treat its timing as diagnostic.
RSS is null. Add `--output-dir PATH` to save these reports separately.

## Read the measurements

Each mode starts a fresh node, seeds 64 facts and queues 64 actions behind
128 claims. Eight Go and eight Python workers start together. Each runs 625
operations from seed `20261229`. Within each of 32 rounds, workers race to
update two services, synchronize, then read fenced snapshots before the next
write phase. All eight services have queued work. A snapshot can include
several changes. Execution means checking the plan at that stable snapshot.

| Mode | What the worker does |
| --- | --- |
| `naive` | Append derivations, keep the original plan and count rejected fix retries. |
| `full_reverify` | Rebuild all 192 derived nodes once per changed snapshot and consult the ledger. |
| `causal_slab` | Mark packed descendants dirty and rebuild only required dirty ancestors and the requested target. Consult the ledger before retrying. |

The independent stale check compares every action's saved fact revisions to
the current snapshot. Rebuilding a node computes its transitive revision pins.
`nodes_recomputed` counts preventive work, excluding initialization and ordinary
requested derivations. `nodes_skipped_clean` counts clean requests needing no
preventive rebuild in the guarded modes. Savings compare actual rebuild counts.

A shared health probe reaches 27 nodes. Each other probe reaches six. The
mean is 8.625 of 256. With at most two fact inputs per diagnosis, five per
readiness claim and five per action, the mean cannot exceed 12. Savings depend
on which dirty nodes workers actually request.

Latency percentiles pool all 10,000 operation samples and exclude barriers.
Wall time includes synchronization and report completion after start. Live
RSS uses complete simultaneous `ps` samples across the daemon and 16 workers.
Fields ending in `_mb` use MiB. Check the measured peaks against the 300 MiB
group, 10 MiB Go and 25 MiB Python targets on the intended host.

The separate WAL check performs a Python child-process update, rejects the
old writer with `StoreConflict`, then verifies the latest fact, stale claim
and permanent rejection after reopening. A cgo reader checks the same file
when enabled. The daemon benchmark itself uses in-memory state.

## Checks

```sh
python3 -B -m unittest tests.test_swarm_16_agents -v
(cd sdk/go && CGO_ENABLED=0 go test -v -run TestSwarm16 ./cluster)
```

For the race detector on the external-volume Mac, put linker objects on local storage.

```sh
linkdir=$(mktemp -d "$GOTMPDIR/swarm16-link-XXXXXXXX")
(cd sdk/go && CGO_ENABLED=1 go test -ldflags="-tmpdir=$linkdir" -race -v -run TestSwarm16 ./cluster)
```

The Go test has its own four-probe workload. Its 2 ms p99 limit covers local
invalidation and checking 64 actions. It reports fenced RPC latency separately.
