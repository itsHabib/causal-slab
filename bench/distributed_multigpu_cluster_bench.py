"""Reproducible worker-local KV residency model and socket-free replica exercise.

Each agent has a private cache salt, a frozen project snapshot and a changing
query. Both schedulers see exactly the same batches and arrival order. A worker
can reuse a contiguous prefix of resident full pages at admission. All requests
in a batch are in flight together, so none can hit another's unfinished pages.
No GPU, inference server, network connection or model is used.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from io import BytesIO
import json
import math
from pathlib import Path
from random import Random
import sys
from wsgiref.util import setup_testing_defaults

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ecs

SEED = 2026122701
PAGE_SIZE = 64
# Equal slots per worker isolate locality from extra cache capacity.
CAPACITY_FACTOR = 1.0
TRIALS = 8


class WorkerCache:
    """Block LRU. Pin all hits before allocating any misses for a batch."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.pages: OrderedDict[str, None] = OrderedDict()

    def serve(self, plans: list[ecs.KVBlockPlan]) -> int:
        hits = 0
        required = sum(plan.total_blocks for plan in plans)
        if required > self.capacity:
            raise ValueError("Batch exceeds the worker's physical page capacity")
        for plan in plans:
            for digest in plan.block_hashes:
                if digest not in self.pages:
                    break
                self.pages.move_to_end(digest)
                hits += 1
        # Evict only unpinned pages. Partial tails consume space during
        # prefill but are released on completion and never become cache hits.
        while len(self.pages) + required - hits > self.capacity:
            self.pages.popitem(last=False)
        for plan in plans:
            for digest in plan.block_hashes:
                self.pages[digest] = None
                self.pages.move_to_end(digest)
        return hits


def _project(agent: int) -> ecs.ECS:
    name = f"agent-{agent}"
    mem = ecs.ECS(session_id=name, page_size=PAGE_SIZE,
                  compute=ecs.ECSComputeEngine(block_size=PAGE_SIZE, cache_salt=name))
    mem.pin_invariant("policy", "Inspect only the assigned project.")
    mem.observe_fact("log", f"Project {agent:02d} build log. Tests passed, deployment queued.\n" * 72)
    mem.slab.commit_turn(force_compact=True)
    return mem


def simulate(agents: int = 32, workers: int = 8, turns: int = 16, seed: int = SEED, *,
             trials: int = TRIALS, capacity_factor: float = CAPACITY_FACTOR) -> dict:
    """Replay the same prompts with independently shuffled arrivals and cold caches per trial."""
    if not (32 <= agents <= 64 and 4 <= workers <= 16 and turns > 0 and trials > 0):
        raise ValueError("Use 32 to 64 agents, 4 to 16 workers and positive turns and trials")
    if not 1 <= capacity_factor <= workers:
        raise ValueError("capacity factor must be between 1 and the number of workers")
    rng = Random(seed)
    names = [f"gpu-{i}" for i in range(workers)]
    clients = [_project(i) for i in range(agents)]
    # Only the input block hashes and page counts are replayed. Planner
    # reuse counters are irrelevant to physical residency on a worker.
    trace = []
    for turn in range(turns):
        batch = []
        for i, client in enumerate(clients):
            bundle = client.step_prompt(query=f"Inspect job {i} on turn {turn}")
            plan = bundle.kv
            frozen = bundle.slab.frozen_prefix_tokens // PAGE_SIZE
            batch.append((plan, plan.block_hashes[:frozen]))
        trace.append(batch)
    limit = math.ceil(agents * capacity_factor / workers)
    capacity = limit * max(plan.total_blocks for batch in trace for plan, _ in batch)
    hits = {"affinity": 0, "round_robin": 0}
    peak = dict.fromkeys(hits, 0)
    total_pages = 0
    for _ in range(trials):
        router = ecs.PrefixAffinityRouter(names, capacity_factor=capacity_factor, concurrent_agents=agents)
        caches = {policy: {w: WorkerCache(capacity) for w in names} for policy in hits}
        cursor = 0
        for batch in trace:
            arrival = list(range(agents))
            rng.shuffle(arrival)
            batches = {policy: {w: [] for w in names} for policy in hits}
            for i in arrival:
                plan, prefix = batch[i]
                batches["affinity"][router.reserve(prefix)].append(plan)
                batches["round_robin"][names[cursor % workers]].append(plan)
                cursor += 1
                total_pages += plan.total_blocks
            for policy, assignments in batches.items():
                for worker, plans in assignments.items():
                    peak[policy] = max(peak[policy], len(plans))
                    hits[policy] += caches[policy][worker].serve(plans)
            for worker, plans in batches["affinity"].items():
                for _plan in plans:
                    router.release(worker)
    return {
        "model": "simulated worker-local KV pages, no GPU measurements",
        "seed": seed, "agents": agents, "workers": workers, "trials": trials, "turns": turns,
        "requests": trials * turns * agents,
        "capacity_factor": capacity_factor, "max_in_flight_per_worker": limit,
        "page_size_tokens": PAGE_SIZE, "cache_pages_per_worker": capacity, "requested_pages": total_pages,
        **{name: {"hit_pages": count, "hit_pct": round(100 * count / total_pages, 3),
                  "peak_in_flight": peak[name]} for name, count in hits.items()},
    }


def request(replica: ecs.ShardReplica, method: str, path: str, payload=None, min_epoch: int = 0) -> tuple[int, dict]:
    """Round trip through WSGI and JSON, without opening a socket."""
    raw = b"" if payload is None else json.dumps(payload).encode()
    environ = {"REQUEST_METHOD": method, "PATH_INFO": path, "HTTP_X_ECS_MIN_EPOCH": str(min_epoch),
               "CONTENT_LENGTH": str(len(raw)), "CONTENT_TYPE": "application/json", "wsgi.input": BytesIO(raw)}
    setup_testing_defaults(environ)
    status = []

    def start_response(line, headers):
        status.append(int(line.split()[0]))

    response = b"".join(replica(environ, start_response))
    return status[0], json.loads(response)


def exercise_gossip(workers: int = 8) -> dict:
    mem = ecs.ECS()
    mem.observe_fact("build", "queued")
    mem.observe_fact("docs", "published")
    parent = "build"
    for i in range(70):  # The transitive dependency crosses a word boundary.
        mem.derive_claim(f"step{i:02d}", "waiting", depends_on=[parent])
        parent = f"step{i:02d}"
    mem.derive_claim("stable", "docs available", depends_on=["docs"])
    writer = ecs.ShardReplica("project", mem.graph, writer=True)
    readers = [ecs.ShardReplica("project", mem.graph) for _ in range(workers - 1)]
    base = "/v1/slabs/project"
    leaf = f"{base}/claims/{parent}"
    for peer in readers:
        status, data = request(peer, "GET", leaf)
        if status != 200 or data["epoch"] != 0 or data["claim"]["id"] != parent:
            raise RuntimeError("Replica did not serve its initial snapshot")

    packet = writer.invalidate("build")
    blocked = quarantined = leaks = valid = 0
    for peer in readers:
        # Read after the writer's commit, but before delivering the packet.
        status, data = request(peer, "GET", leaf, min_epoch=packet.epoch)
        blocked += status == 409 and data.get("error") == "stale_epoch"
        leaks += status == 200
        peer.fence(packet.epoch)
        status, data = request(peer, "GET", leaf)
        blocked += status == 409 and data.get("error") == "stale_epoch"
        leaks += status == 200
        status, data = request(peer, "POST", f"{base}/gossip", packet.to_dict())
        if status != 200 or not data["applied"] or data["epoch"] != packet.epoch:
            raise RuntimeError("Replica failed to apply the writer's gossip")
        status, data = request(peer, "GET", leaf)
        quarantined += status == 409 and data.get("error") == "stale_claim"
        leaks += status == 200
        status, data = request(peer, "GET", f"{base}/claims/stable", min_epoch=packet.epoch)
        valid += (status == 200 and data["epoch"] == packet.epoch and data["claim"]["id"] == "stable"
                  and data["claim"]["status"] == "VALID")

    return {"epoch": packet.epoch, "readers": len(readers), "lagging_reads_rejected": blocked,
            "invalidated_reads_rejected": quarantined, "unaffected_reads_served": valid, "stale_leaks": leaks}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agents", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--turns", type=int, default=16)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--trials", type=int, default=TRIALS, help="Independently shuffled cold-start runs")
    parser.add_argument("--capacity-factor", type=float, default=CAPACITY_FACTOR,
                        help="Worker capacity relative to mean batch load (default 1, SDK default 1.25)")
    parser.add_argument("--check", action="store_true", help="Enforce the reference workload's thresholds")
    args = parser.parse_args()
    try:
        report = simulate(args.agents, args.workers, args.turns, args.seed,
                          trials=args.trials, capacity_factor=args.capacity_factor)
    except ValueError as exc:
        parser.error(str(exc))
    gossip = exercise_gossip(args.workers)
    print(json.dumps({**report, "gossip": gossip}, indent=2))
    if args.check:
        n = gossip["readers"]
        checks = {
            "prefix hit rate": report["affinity"]["hit_pct"] >= 85,
            "round-robin baseline": abs(report["round_robin"]["hit_pct"] - 100 / args.workers) <= 3,
            "load bound": report["affinity"]["peak_in_flight"] <= report["max_in_flight_per_worker"],
            "lagging replica": gossip["lagging_reads_rejected"] == n * 2,
            "invalidation": gossip["invalidated_reads_rejected"] == n,
            "unaffected claims": gossip["unaffected_reads_served"] == n,
            "stale reads": gossip["stale_leaks"] == 0,
        }
        failures = [name for name, ok in checks.items() if not ok]
        if failures:
            print("Checks failed for " + ", ".join(failures), file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
