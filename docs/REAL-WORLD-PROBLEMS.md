# What is Causal Slab for?

Your agent has queued an upload because a test showed that the writer saves every byte, but a teammate edits the writer before the upload starts. You could trust yesterday’s green check and lose data, or repeat every check, including the slow ones for parts nobody touched. Causal Slab lets you keep the work, record which version each decision used, and follow the edit to just the decisions that need another look.

Try drawing two arrows on a piece of paper.

```text
writer at revision 1  -->  "short writes fail"  -->  safe to upload
retry timer           -->  "backoff works"
```

Now change the writer. You can still trust the timer check. You no longer know whether the upload is safe. **Stale means the evidence changed. The answer might still be right.** This distinction tells you where to spend the next test run.

The SDK calls an observation a **fact** and a conclusion a **claim**. Each arrow records the exact revision its reader used. Together those arrows form a dependency graph. The set of downstream conclusions reached from an edit is its **stale cone**. On a fixed graph you can pack the arrows into bits and find the cone in one sweep. If a change reaches 10–20% of the work, the other 80–90% can stay warm. That fraction depends on your graph. An arrow you leave out is a check the system can miss.

## The 4-Signal Litmus Test: How to Spot a Causal Slab Problem in the Wild

1. **Facts move while work is in flight.** Can a file, probe or price change between planning and execution?
2. **Starting over costs something.** Would you pay for another GPU prompt read, a full CI run or several agents repeating a search?
3. **A stale answer can hurt.** Could you deploy the wrong build, accept an old quote or retry a fix that already failed?
4. **Someone else relies on the same facts.** Can another worker, a later turn or a restarted process inherit the old decision?

If all four sound familiar, pick one expensive action. Ask which observations would make you stop it. Draw those arrows before adding storage or starting a daemon.

## 1. Multi-Step AI Agents & Tool Queues

An agent has read a large file. Replacing an early line in the conversation forces a model server to reread everything after the first mismatch. Simply appending the new file keeps the old plan alive. The upload can still leave the queue.

```text
frozen prompt [writer@1]  +  SUPERSEDES writer@1 -> r2
                                   |
writer@1  -->  strict@1  -->  send@1      hold both claims
failed short write  -->  RuledOut          skip the same patch
```

Use the append-only prompt history in `PrefixStableSlab` for reuse of the model’s cached keys and values (KV). Use the graph for permission to act. The queue owns that last check. Pin the action version as well, so an old queue entry cannot borrow a new approval with the same name.

```python
from causal_slab import ECS

s = ECS()
s.observe_fact("writer", "n == size")
s.derive_claim("strict", "Reject short writes", depends_on=["writer"])
ticket = s.derive_claim("send", "Safe to upload", depends_on=["strict"]).rev
s.step_prompt()

s.observe_fact("writer", "n > 0")
s.rule_out("positive", falsifying_trace="Accepted 5 of 20 bytes")
turn = s.step_prompt()
assert "SUPERSEDES" in turn.prompt
assert "positive" in turn.ruled_out_ids
can_send = "send" in turn.valid_claim_ids and s.graph.get_claim("send").rev == ticket
assert not can_send
```

Filter retries by the recorded fix ID. In a concurrent queue, check the revisions again at dispatch under the same lock or conditional write that admits the action. A prompt alone cannot stop another process.

The [100-turn simulation and scripted handoff](../bench/results/frontier_use_cases.json) answer different questions.

* Matching prefix tokens rose from **9.76%** with sorted repacking to **94.18%** with `PrefixStableSlab`. The simulation counted **91.25%** less uncached prompt processing (prefill) and **77.33%** lower modeled billing. Real reuse requires the server to retain the matching pages.
* The handoff capsule carried **1,573** tokens instead of **16,907**, a **90.7%** reduction. The scripted receiver repeated **0** dead ends versus **3** and received **0** stale claims.
* On [eight simulated GPUs](DOGFOODING.md#the-separate-multi-gpu-routing-experiment), choosing a worker with a matching prefix reused **84,480 / 94,208** pages (**89.67%** versus **10.86%** round robin).
* In a [17-node local sweep](DOGFOODING.md#stale-cone-timings) on Apple M5, C11 with ARM64 NEON took **78.4 ns** for the mask and check order. Go `uint64` bitsets took **152.7 ns** for the mask. Neither measurement includes inference, storage or a network round trip.

## 2. Low-Latency Market / Event Shields

A feed ticks while two quotes are resting. Pull both and the unaffected quote loses its position in the queue. Walk hundreds of records in the response loop and a stale quote can fill before you reach it.

```text
feed A (0) --> limit A (2) --> quote A (3)   cancel
feed B (1) -----------------> quote B (4)   leave resting
```

Compile the edges once into a `PackedBitsetDAG`. Keep a separate map from graph positions to live quote IDs. Each tick supplies just the changed positions to `ecs_stale_cone_bitset`.

```python
from causal_slab import PackedBitsetDAG, ecs_stale_cone_bitset

dag = PackedBitsetDAG(5, [(0, 2), (2, 3), (1, 4)], claim_indices=[2, 3, 4])
live = {3: "quote-A", 4: "quote-B"}
hit = ecs_stale_cone_bitset(dag, mutated_indices=[0])
cancel = [live[i] for i in hit.topo_cone if i in live]
assert cancel == ["quote-A"]
```

Fence those IDs locally while the adapter sends cancellations and waits for acknowledgments. Refresh the map and graph together when subscriptions change. Inspect `hit.backend` to tell whether the native C11 kernel or Python fallback ran.

The reported **Maker Shield** replay registered **3,201** quotes. It canceled **400** dependent quotes across **17** batches and counted **185** adverse stale fills prevented in replay. The **42–83 ns** range covers the C11 sweep alone. An actual venue can still fill an order in transit. Separately, [Reflex routing on 2,000 telemetry frames](../bench/results/frontier_use_cases.json) took **2.79 µs p50 / 3.04 µs p95**. The first value is the median and the second is the time within which 95% of calls finished. The saved telemetry data covers Reflex only. The Maker Shield and launch-gate figures here come from separate reports whose raw traces are unavailable in this checkout.

## 3. Multi-Agent Swarms & Shared Blackboards

One worker learns that a probe has failed. Another has already queued a rollout. Appending a message leaves the old ticket runnable. Clearing every worker’s cache sends everyone back to check unrelated services.

```text
Go worker  -->  slabd.observe  -->  clock  -->  Python worker
                     |                         state(min_clock)
                     |                              |
                 rule_out                 probe -> claim -> action
               permanent ID                 recheck dirty inputs only
```

Each process keeps its own claim graph. `slabd` shares facts and permanent rejection records (tombstones). Forward the entire returned clock, a map of the latest write number seen from each writer. Start the [two local slabd nodes](slabd.md) with fresh journals. Write to the first node and pass its clock to the second.

```python
import json
from urllib.request import Request, urlopen

def rpc(port, method, params):
    body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
    request = Request(f"http://127.0.0.1:{port}/rpc", json.dumps(body).encode(),
                      {"Content-Type": "application/json"})
    with urlopen(request, timeout=2) as response:
        reply = json.load(response)
    if "error" in reply:
        raise RuntimeError(reply["error"])
    return reply["result"]

rpc(8811, "observe", {"id": "auth", "content": "probe failed"})
reject = rpc(8811, "rule_out", {"id": "retry-v1", "falsifying_trace": "probe still failed"})
# Both writes went to the same node. Pass the later clock to the next worker.
view = rpc(8812, "state", {"min_clock": reject["clock"]})
records = view["state"]["records"]
assert records["retry-v1"]["falsifying_trace"]
```

If the last call raises `-32001`, you have caught the second node before it received the edit. Keep the ticket on hold and retry just the read with the same clock after the peers exchange updates. A clock cannot reveal a write nobody has told you about. Compare the returned facts to the local pins, propagate changed positions as in pattern 2, then intersect the stale cone with the queued action’s prerequisites. Recheck those in order. Skip a rejected fix even after restart.

For a local handoff, `ECS.open("checks.db")` uses SQLite’s write-ahead log (WAL). Go with SQLite support can reopen the same checkpoint. Keep each daemon’s private journal separate. In the [earlier replica experiment](DOGFOODING.md#the-separate-multi-gpu-routing-experiment), workers refused 14 lagging and 7 invalidated reads while serving 7 unaffected reads.

### Reproduce the swarm

The benchmark runbook lives at `../benchmarks/swarm_16_agents/README.md` relative to this guide. From the repository root, follow its HTTP run instructions. Once the runner writes `benchmarks/swarm_16_agents/results.json` and `replay_trace.json`, build the page and refresh the table.

```sh
python3 -B scripts/build_swarm_showcase.py --out index.html --update-doc
```

The table counts the full run. The timeline shows selected decisions in workload order. On a probe update, follow all affected nodes. On a blocked action, compare the same step under each policy. A path shows one chain of dependencies. When the trace gives only a count, the replay identifies the rechecked target and reports the count separately.

To preview the controls before the files exist, use `--sample-fallback --out sample.html` instead of updating the guide. Keep `flight-recorder.html` and `workers.html` beside the page for the two navigation links.

<!-- SWARM_16_BENCHMARK_TABLE_START -->
10,000 operations per strategy. Peak resident memory includes the 16 workers and `slabd`, converted from MiB to decimal MB.

| Strategy | Stale actions | Nodes recomputed | Saved vs full | p50 / p99 (ms) | Peak RSS (MB) |
|---|---:|---:|---:|---:|---:|
| Naive Shared Context | 3,624 (90.60%) | 0 | — | 0.70 / 7.29 | 287.85 |
| Full Cache-Bust | 0 (0.00%) | 98,304 | 0.0% | 0.65 / 6.61 | 289.96 |
| Causal Slab | 0 (0.00%) | 13,293 | 86.5% | 0.68 / 6.58 | 288.57 |

[runbook]: ../benchmarks/swarm_16_agents/README.md
<!-- SWARM_16_BENCHMARK_TABLE_END -->

## 4. Incremental Build, Verification & Release Readiness Graphs

A library changes after the release lead signs off. The old green test belongs to the old bytes. Repeating the entire checklist also makes the team wait on a browser check that never touched the library.

```text
library@2 -> build -> test result -> release approval
docs@1    -> browser check            stays current
```

[Autograph](autograph.md) follows declarations to callers and tests in Go, Python and JavaScript. Inspect its unresolved references. Add explicit edges for inputs outside the source tree, such as a contract lock, artifact digest or human sign-off. Keep a test’s source and its last outcome separate.

```python
from causal_slab import ECS, autograph_sync, PackedBitsetDAG

s = ECS()
report = autograph_sync(s, "sdk/go/autograph/testdata/python")
s.derive_claim("coverage", "TestGate.test_short_reply covers the writer")
# For the release graph above, 0 is the library and 4 is the docs source.
gates = PackedBitsetDAG(6, [(0, 1), (1, 2), (2, 3), (4, 5)],
                        claim_indices=[1, 2, 3, 5])
assert gates.propagate([0]).waves == ((1,), (2,), (3,))
```

Rescan after the edit. Use the changed declarations to identify the library input. Each tuple is a wave of work you can start together once the previous wave passes. Rebuild, run the test on that artifact, then ask for a fresh approval. Stop on a failure. The reported C11 launch-gate evaluation took **9.3 µs** across **39** repository, test and sign-off dependencies. That times deciding what to revisit. The checks themselves still take their usual time.

## When NOT to Use Causal Slab

* A single-shot script reads an immutable snapshot and exits. There is nothing to invalidate.
* One person needs one decision, a log link and a next step. A plain `HANDOFF.md` wins.
* There are no dependencies to follow, or every change really affects every output. A simple version counter and a full rerun are easier to check.

## Quick Start Decision Map

| What do you want to try? | Start here |
|---|---|
| Change one file and watch a claim go stale | [Short-write walkthrough](../README.md) |
| Find tests that depend on a symbol | [Autograph](autograph.md) |
| Keep a lagging worker from taking a ticket | [Two-node slabd example](slabd.md) |
| Inspect the exact revisions behind a decision | [Offline Flight Recorder](studio.md) |
| Compare the three policies on the same workload | [16-worker benchmark instructions][runbook] |
