#!/usr/bin/env python3
"""Kill and replace a synchronous primary four times during eight live computations.

Four Go and four Python workers retain the same two-endpoint client throughout.
Each publishes a chain of immutable results. Holding one observation per worker
across each kill makes stale attempts deterministic. Every acknowledged value,
including intermediate results from earlier terms, must survive on both nodes.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import causal_slab as slab
from benchmarks.replica_group import ReplicaGroup, worker_client
from benchmarks.crash_torture_swarm import COMMIT, FRAME, REGISTER, crc32c, transactions

SNAPSHOT, TERM_PROMOTE, REPLICA_SEGMENT = 9, 10, 11


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def worker(index, rounds):
    # The Go process uses the same control protocol in cmd/failover-worker.
    report = dict(committed=0, rejected=0, history="", marks=[])

    def sample(result):
        report["history"] = report["history"] or result.history_id
        require(result.history_id and result.history_id == report["history"]
                and result.role == "primary", result)
        report["marks"].append((result.leader_term, result.applied_lsn))

    with worker_client() as client:
        parent, previous = "seed", "17"
        for i in range(rounds):
            name = f"result:{index}:{i}"
            sample(client.register(name, parent))
            while True:
                source, pin = client.batch_observe(parent, name)
                sample(source)
                sample(pin)
                require(source.fresh and source.value == previous, ("read after write", source))
                require(not pin.fresh and pin.inputs[parent] == source.causal_epoch, pin)
                value = str((int(source.value) * 48271 + index + 1) % 2147483647)
                if i == rounds * (report["rejected"] + 1) // 5:
                    print(json.dumps(report), flush=True)
                    report["marks"].clear()
                    require(sys.stdin.readline() == "commit\n", "lost supervisor")
                    try:
                        client.commit_if_fresh(pin, value)
                    except slab.StaleObservation:
                        report["rejected"] += 1
                        continue  # re-observe and recompute only after a definitive refusal
                    raise AssertionError(f"old pin accepted for {name}")
                sample(client.commit_if_fresh(pin, value))
                report["committed"] += 1
                parent, previous = name, value
                break
        last = client.observe(parent)
        sample(last)
        require(last.fresh and last.value == previous, ("final read after write", last))
    print(json.dumps(report), flush=True)


def start_workers(pair, stack, executable, rounds):
    def stop(p):
        if p.poll() is None:
            p.kill()
        p.wait(timeout=10)
        p.stdin.close()
        p.stdout.close()

    pool = []
    for i in range(8):
        command = [executable] if i < 4 else [sys.executable, "-B", __file__]
        p = pair.spawn([*command, "--worker", str(i), "--rounds", str(rounds)],
                       stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        stack.callback(stop, p)
        pool.append(p)
    return pool


def checkpoint(p):
    require(select.select([p.stdout], [], [], 300)[0], f"timeout waiting for {p.args}")
    line = p.stdout.readline()
    require(line, f"worker exited prematurely: {p.args} ({p.poll()})")
    return json.loads(line)


def expected_graph(committed, cuts, pending):
    """Derive all values directly from the seed, without trusting any worker."""
    graph = {
        "seed": (2, 1, True, "17", {}),
        "edit": (1 + cuts, cuts, cuts > 0, str(cuts) if cuts else "", {}),
        "bridge": (1 + cuts, 0, False, "", {"edit": 1 + cuts}),
        "guard": (1 + cuts, 0, False, "", {"bridge": 1 + cuts}),
    }
    for index in range(8):
        parent, value = "seed", 17
        for i in range(committed):
            name = f"result:{index}:{i}"
            value = (value * 48271 + index + 1) % 2147483647
            graph[name] = (2, 1, True, str(value), {parent: 2})
            parent = name
        if pending:
            graph[f"result:{index}:{committed}"] = (1, 0, False, "", {parent: 2})
    return graph


def verify_disk(pair, head, expected):
    """Read both checkpoint/WAL pairs without the daemon or either SDK.

    The fixture only registers fixed edges and commits. Reconstruct their
    exact parents, values and counts, including results in older snapshots.
    The independent CSW1 reader checks every CRC, sequence and barrier.
    """
    for i in (0, 1):
        wal = pair.wal(i)
        _, _, _, base, history, _, _ = FRAME.unpack_from(wal.read_bytes())
        require(history.hex() == head.history_id, "wrong history on disk")
        term, records = 0, {}
        if base:
            raw = pair.snapshot(i).read_bytes()
            magic, size, inverse, seq, identity, kind, check = FRAME.unpack_from(raw)
            body = raw[FRAME.size:]
            require(magic == b"CSW1" and kind == SNAPSHOT and identity == history and seq == base
                    and len(body) == size and size ^ inverse == 0xffffffff
                    and crc32c(raw[:FRAME.size-4] + body) == check, "invalid checkpoint")
            snapshot = json.loads(body)
            require(snapshot["Boot"] + snapshot["Epoch"] == base, "wrong checkpoint position")
            term = snapshot["Term"]
            records = {name: (v["Parents"] or [], v["Commits"], v["Value"])
                       for name, v in snapshot["Nodes"].items()}
        ops = transactions(wal, segment=REPLICA_SEGMENT)
        require(base + len(ops) == head.applied_lsn, "missing or extra durable operation")
        for kind, data in ops:
            if kind == TERM_PROMOTE:
                term += 1
                require(data == term.to_bytes(8, "little"), "unexpected promotion barrier")
                continue
            size = 1 + data[0]
            name, rest = data[1:size].decode(), data[size:]
            if kind == REGISTER:
                parents = []
                while rest:
                    length = 1 + rest[0]
                    require(1 < length <= len(rest), "invalid parent")
                    parents.append(rest[1:length].decode())
                    rest = rest[length:]
                require(name not in records, "duplicate registration")
                records[name] = (parents, 0, "")
            else:
                require(kind == COMMIT and name in records, "unexpected operation")
                parents, commits, _ = records[name]
                records[name] = (parents, commits + 1, rest.decode())
        require(term == head.leader_term and records.keys() == expected.keys(), "wrong term or node set")
        for name, (_, commits, _, value, inputs) in expected.items():
            require(records[name] == (sorted(inputs), commits, value), f"disk mismatch for {name} on {i}")


def verify(pair, committed, cuts, pending):
    expected = expected_graph(committed, cuts, pending)
    ids = list(expected)
    counts = []
    frontier = None
    for index in (pair.primary, 1 - pair.primary):
        with pair.direct(index) as client:
            info = client.info()
            require(info.role == ("primary" if index == pair.primary else "standby"), info)
            require(info.nodes == len(expected), info)
            position = (info.history_id, info.leader_term, info.applied_lsn, info.boot_gen)
            frontier = frontier or position
            require(position == frontier, (position, frontier))
            verified = 0
            for offset in range(0, len(ids), 128):
                for o in client.batch_observe(*ids[offset:offset + 128]):
                    require((o.history_id, o.leader_term, o.applied_lsn, o.boot_gen) == frontier, o)
                    require(o.role == info.role, o)
                    actual = (o.causal_epoch, o.commits, o.fresh, o.value, o.inputs)
                    require(actual == expected[o.id], (o.id, actual, expected[o.id]))
                    if o.id.startswith("result:"):
                        verified += o.commits
            counts.append(verified)
    require(min(counts) == committed * 8, f"lost sync commits: {counts}")
    return min(counts)


def rejected(client, pin, expected):
    try:
        client.commit_if_fresh(pin, "forbidden")
    except expected as e:
        if expected is slab.NotPrimary:
            require(e.code == -32006 and e.leader_hint, e)
        return 1
    raise AssertionError(f"accepted forbidden commit from {pin}")


def cut(pair, before, number):
    old = pair.primary
    with pair.direct(old) as primary, pair.direct(1 - old) as mirror:
        pin = primary.observe("guard")
        require(mirror.info().applied_lsn == before.applied_lsn, "standby behind sync receipt")
    after = pair.failover()
    require(pair.primary == 1 - old and after.role == "primary", after)
    require(after.leader_term == before.leader_term + 1 and after.boot_gen > before.boot_gen
            and after.instance_id != before.instance_id and after.history_id == before.history_id
            and after.applied_lsn > before.applied_lsn, (before, after))

    with pair.direct(old) as zombie, pair.direct(pair.primary) as primary:
        # Even a new local pin on the resurrected process must not authorize a write.
        blocked = rejected(zombie, pin, slab.NotPrimary)
        blocked += rejected(zombie, zombie.observe("guard"), slab.NotPrimary)
        current = primary.observe("guard")
        require((pin.causal_epoch, pin.inputs) == (current.causal_epoch, current.inputs), current)
        stale = rejected(primary, pin, slab.StaleObservation)
        # Isolate the term check from the boot and instance checks.
        old_term = slab.Observation(**dict(current.to_wire(), leader_term=pin.leader_term))
        stale += rejected(primary, old_term, slab.StaleObservation)
        # An edit two edges upstream must also invalidate a same-term result.
        primary.commit_if_fresh(primary.observe("edit"), str(number))
        stale += rejected(primary, current, slab.StaleObservation)
    return after.leader_term, blocked, stale


def run(directory, rounds, tcp, race):
    executable = directory / "failover-worker"
    flags = ["-race"] if race else []
    env = dict(os.environ, CGO_ENABLED=str(int(race)), GOPROXY="off", GOTOOLCHAIN="local")
    subprocess.run(["go", "build", "-p", "2", *flags, "-o", executable, "./cmd/failover-worker"],
                   cwd=ROOT / "sdk/go", env=env, check=True)
    with ReplicaGroup(directory, tcp=tcp, race=race) as pair, ExitStack() as stack, pair.client() as driver:
        driver.register("seed")
        driver.commit_if_fresh(driver.observe("seed"), "17")
        driver.register("edit")
        driver.register("bridge", "edit")
        driver.register("guard", "bridge")
        initial = driver.info()
        terms = [initial.leader_term]
        previous = [(0, 0)] * 8
        samples = regressions = blocked = controls = 0
        start = time.monotonic()
        pool = start_workers(pair, stack, executable, rounds)
        for phase in range(1, 6):
            reports = [checkpoint(p) for p in pool]
            head = driver.info()
            require(head.history_id == initial.history_id and head.leader_term == terms[-1], head)
            done = rounds * phase // 5
            for i, report in enumerate(reports):
                require(report["committed"] == done and report["rejected"] == phase - 1, report)
                require(report["history"] == initial.history_id, report)
                for term, lsn in report["marks"]:
                    samples += 1
                    regressions += int(term < previous[i][0] or lsn < previous[i][1])
                    require(term == head.leader_term and 0 < lsn <= head.applied_lsn, (i, term, lsn, head))
                    previous[i] = term, lsn
            require(regressions == 0, f"{regressions} watermark regressions")
            verify_disk(pair, head, expected_graph(done, phase - 1, pending=phase != 5))
            if phase == 5:
                break
            term, zombies, stale = cut(pair, head, phase)
            terms.append(term)
            blocked += zombies
            controls += stale
            verify(pair, done, phase, pending=True)
            for p in pool:
                p.stdin.write(b"commit\n")
                p.stdin.flush()

        for p in pool:
            require(p.wait(timeout=15) == 0, p.args)
        verified = verify(pair, rounds, 4, pending=False)
        elapsed = time.monotonic() - start
    acknowledged = sum(r["committed"] for r in reports)
    rejected_pins = sum(r["rejected"] for r in reports)
    # Register, two observations and commit per round, two more observations
    # per rejected worker pin, and one final read per worker.
    require(samples == 4 * acknowledged + 2 * rejected_pins + 8, "incomplete client evidence")
    cuts = len(terms) - 1
    blocked += pair.pre_sync_rejections
    require(cuts == 4 and (blocked, controls, rejected_pins) == (3 * cuts, 3 * cuts, 8 * cuts),
            "missing fence probes")
    return dict(transport="http" if tcp else "pipes", race=race, go_workers=4, python_workers=4,
                sigkills=cuts, terms=terms, operations=acknowledged + rejected_pins, commits=acknowledged,
                verified_on_both=verified, disk_checks=2 * len(terms), lost_sync_commits=acknowledged - verified,
                worker_pins_fenced=rejected_pins, stale_controls_fenced=controls,
                stale_accepted=11 * cuts - rejected_pins - controls, zombie_rejected=blocked,
                zombie_accepted=3 * cuts - blocked, watermark_samples=samples,
                watermark_regressions=regressions, elapsed_s=round(elapsed, 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=400, help="commits per worker, 5 to 511")
    parser.add_argument("--race", action="store_true", help="enable Go race detection in daemons and workers")
    parser.add_argument("--tcp", action="store_true", help="use local HTTP endpoints instead of OS pipes")
    parser.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 5 <= args.rounds <= 511:
        parser.error("expected 5 to 511 rounds per worker (4096-node limit)")
    if args.worker is not None:
        worker(args.worker, args.rounds)
        return
    with tempfile.TemporaryDirectory(prefix="slab-failover-") as temp:
        print(json.dumps(run(Path(temp), args.rounds, args.tcp, args.race), indent=2))


if __name__ == "__main__":
    main()
