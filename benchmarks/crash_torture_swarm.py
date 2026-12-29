#!/usr/bin/env python3
"""Kill a real slabd five times with eight live Go/Python workers.

The supervisor relays their JSON-RPC streams in seeded order. Workers compute
concurrently, with no sockets, wall-clock barriers or knowledge of the cuts.
Run from a checkout with Python 3.10+ and Go 1.22+ on a POSIX system.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import random
import select
import signal
import struct
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from causal_slab.client import Client, StaleObservation
from benchmarks.swarm_16_agents.topology import SEED, build_topology


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def worker(index, rounds):
    client = Client(streams=(sys.stdin.buffer, sys.stdout.buffer))
    stale = 0
    for i in range(rounds):
        pin = client.observe(f"action:{index * 8 + i % 8:03}")
        value = f"{index}/{i}/{pin.causal_epoch}/{sum(pin.inputs.values())}"
        try:
            client.commit_if_fresh(pin, value)
        except StaleObservation:
            stale += 1
    print(json.dumps(dict(ok=rounds - stale, stale=stale)), flush=True)


def request(method, **params):
    return dict(jsonrpc="2.0", id=1, method=method, params=params)


class Process:
    def __init__(self, stack, *args):
        self.process = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        stack.callback(self.cleanup)

    def send(self, obj):
        self.process.stdin.write(json.dumps(obj, separators=(",", ":")).encode() + b"\n")
        self.process.stdin.flush()

    def read(self):
        pipe = self.process.stdout
        if not select.select([pipe], [], [], 30)[0]:
            raise TimeoutError(self.process.args)
        line = pipe.readline()
        require(line, f"unexpected EOF from {self.process.args}, status {self.process.poll()}")
        return json.loads(line)

    def call(self, method, **params):
        self.send(request(method, **params))
        reply = self.read()
        require(reply.get("id") == 1 and "result" in reply and "error" not in reply, reply)
        return reply["result"]

    def finish(self):
        self.process.stdin.close()
        require(self.process.wait(timeout=10) == 0, self.process.args)

    def cleanup(self):
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait(timeout=10)
        self.process.stdin.close()
        self.process.stdout.close()


# Independent disk witness. Check the exact ordered mutation bytes, even
# for intermediate results that have already been superseded in the graph.
FRAME = struct.Struct("<4sIIQ16sBI")
SEGMENT, BOOT, REGISTER, LINK, INVALIDATE, COMMIT, FACTS, BARRIER = range(1, 9)


def name_bytes(name):
    return bytes([len(name.encode())]) + name.encode()


def crc32c(data):
    remainder = 0xffffffff
    for octet in data:
        remainder ^= octet
        for _ in range(8):
            remainder = (remainder >> 1) ^ (0x82f63b78 if remainder & 1 else 0)
    return remainder ^ 0xffffffff


def transactions(wal, *, segment=SEGMENT):
    data = wal.read_bytes()
    cursor = 0
    history = None
    seq = None
    pending, committed = [], []
    while cursor < len(data):
        magic, size, inverse, number, identity, kind, checksum = FRAME.unpack_from(data, cursor)
        header = data[cursor:cursor + FRAME.size - 4]
        cursor += FRAME.size
        payload = data[cursor:cursor + size]
        cursor += size
        require(magic == b"CSW1" and size ^ inverse == 0xffffffff and len(payload) == size, "bad frame")
        require(crc32c(header + payload) == checksum, "CRC32C mismatch")
        if history is None:
            require(kind == segment, "missing segment")
            history, seq = identity, number
            continue
        require(identity == history, "mixed log identities")
        if kind == BARRIER:
            require(pending and payload == bytes([len(pending)]) and number == seq, "bad barrier")
            committed.extend(pending)
            pending.clear()
        else:
            seq += 1
            require(number == seq, "non-contiguous WAL")
            pending.append((kind, payload))
    require(history is not None and not pending, "uncommitted tail survived recovery")
    return committed


class Oracle:
    """Recompute reachability in topological order from the original fixture."""
    def __init__(self, nodes):
        self.parents = {v["id"]: sorted(nodes[i]["id"] for i in v["requires"]) for v in nodes}
        self.epochs = dict.fromkeys(self.parents, 1)
        self.commits = dict.fromkeys(self.parents, 0)
        self.values = {}
        self.frontier = self.acks = 0
        self.expected = []
        self.checkpoint_acks = self.verified_acks = self.unconfirmed = 0
        self.boot = 0
        self.instance = ""

    def start(self, info):
        require(info["boot_gen"] == self.boot + 1 and info["instance_id"] != self.instance, info)
        self.boot, self.instance = info["boot_gen"], info["instance_id"]
        self.expected.append((BOOT, b""))

    def register(self, daemon):
        for name, parents in self.parents.items():
            receipt = daemon.call("epoch_register", id=name, parents=parents)
            self.expected.append((REGISTER, name_bytes(name) + b"".join(map(name_bytes, parents))))
            self.ack(name, receipt)

    def ack(self, name, receipt):
        self.acks += 1
        self.frontier += 1
        require(receipt == dict(causal_epoch=self.epochs[name], server_instance_epoch=self.frontier), receipt)

    def pin(self, name):
        return dict(id=name, instance_id=self.instance, boot_gen=self.boot, causal_epoch=self.epochs[name],
                    inputs={p: self.epochs[p] for p in self.parents[name]}, commits=self.commits[name],
                    fresh=name in self.values, value=self.values.get(name, ""))

    def apply(self, name, receipt, value=None):
        dirty = {name}
        for key, parents in self.parents.items():
            if key in dirty or not dirty.isdisjoint(parents):
                dirty.add(key)
                self.epochs[key] += 1
                self.values.pop(key, None)
        if value is None:
            self.expected.append((INVALIDATE, name_bytes(name)))
        else:
            self.commits[name] += 1
            self.values[name] = value
            self.expected.append((COMMIT, name_bytes(name) + value.encode()))
        if receipt is None:
            self.frontier += 1  # one identified, unacknowledged write racing SIGKILL
            self.unconfirmed += 1
        else:
            self.ack(name, receipt)

    def verify(self, daemon, wal):
        info = daemon.call("epoch_info")
        require(info["nodes"] == len(self.parents) and info["server_instance_epoch"] == self.frontier, info)
        got = daemon.call("epoch_observe", ids=list(self.parents))
        require(len(got) == len(self.parents), "incomplete graph")
        for name, actual in zip(self.parents, got):
            require(actual == self.pin(name), f"recovery mismatch for {name}: {actual} vs {self.pin(name)}")
        disk = transactions(wal)
        require(disk == self.expected, "missing, repeated or phantom WAL mutation")
        self.verified_acks = self.checkpoint_acks + sum(kind != BOOT for kind, _ in disk) - self.unconfirmed
        require(self.verified_acks == self.acks, "acknowledged mutation count disagrees with storage")

    def compacted(self):
        self.checkpoint_acks = self.verified_acks
        self.unconfirmed = 0
        self.expected.clear()


def crash(daemon, wal, number, rng, oracle, name):
    # Dispatch an extra fresh write without awaiting its response. Either
    # complete prefix is legal. The specific mutation is the only ambiguity.
    value = f"unconfirmed/{number}"
    daemon.send(request("epoch_commit", observation=oracle.pin(name), value=value))
    os.kill(daemon.process.pid, signal.SIGKILL)
    require(daemon.process.wait(timeout=10) == -signal.SIGKILL, "daemon was not killed")
    count = (1, 9, 17, 28, 37)[number]
    raw = wal.read_bytes()
    # Alternate arbitrary garbage and actual operation frame prefixes.
    header_end = FRAME.size + FRAME.unpack_from(raw)[1]
    tail = rng.randbytes(count) if number % 2 == 0 else raw[header_end:header_end + count]
    require(len(tail) == count, "missing injection data")
    with wal.open("ab") as out:
        out.write(tail)
        out.flush()
        os.fsync(out.fileno())
    return name, value, count


def run(directory, rounds, seed, sync):
    require(rounds >= 6, "need at least six rounds")
    env = dict(os.environ, CGO_ENABLED="0", GOPROXY="off", GOTOOLCHAIN="local")
    for binary in ("slabd", "crash-worker"):
        subprocess.run(["go", "build", "-p", "2", "-o", directory / binary, "./cmd/" + binary],
                       cwd=ROOT / "sdk/go", env=env, check=True)
    wal, snap = directory / "epochs.wal", directory / "epochs.snap"
    rng = random.Random(seed)
    oracle = Oracle(build_topology(seed)["nodes"])
    require(len(oracle.parents) == 256, "expected a 256-node graph")
    cuts = {rounds * k // 6 for k in range(1, 6)}
    recoveries, starts, tails = [], [], []
    rejected = [0] * 8
    boot_rejections = races = compactions = stale_attempts = 0

    with ExitStack() as stack:
        def start():
            then = time.perf_counter_ns()
            server = Process(stack, directory / "slabd", "--stdio", "--id", "swarm",
                             "--wal", wal, "--snapshot", snap, "--sync", sync)
            info = server.call("epoch_info")
            return server, info, (time.perf_counter_ns() - then) / 1e6

        daemon, initial, _ = start()
        oracle.start(initial)
        oracle.register(daemon)
        pool = []
        for index in range(8):
            command = ([directory / "crash-worker"] if index < 4 else [sys.executable, "-B", __file__])
            pool.append(Process(stack, *command, "--worker", str(index), "--rounds", str(rounds)))

        for i in range(rounds):
            order = list(range(8))
            rng.shuffle(order)
            pins = {}
            for j in order:
                name = f"action:{j * 8 + i % 8:03}"
                read = pool[j].read()
                require(read == request("epoch_observe", ids=[name]), read)
                daemon.send(read)
                reply = daemon.read()
                pins[j] = oracle.pin(name)
                require(reply.get("result") == [pins[j]], reply)
                pool[j].send(reply)

            # Hold genuine worker commits across the cut without telling them.
            writes = {j: pool[j].read() for j in order}
            if i in cuts:
                number = len(tails)
                # Race a different leaf so all eight old observations match
                # every node epoch after reboot. Only their boot fence differs.
                extra = f"action:{(i + 1) % 8:03}"
                name, value, count = crash(daemon, wal, number, rng, oracle, extra)
                daemon, info, duration = start()
                if info["server_instance_epoch"] == oracle.frontier + 1:
                    oracle.apply(name, None, value)
                    races += 1
                oracle.start(info)
                require(info["truncated_bytes"] >= count, info)
                oracle.verify(daemon, wal)
                for pending in pins.values():
                    current = oracle.pin(pending["id"])
                    require(current == dict(pending, boot_gen=oracle.boot, instance_id=oracle.instance),
                            "pre-boot control also had a dependency change")
                tails.append(count)
                recoveries.append(info["recovery_ns"] / 1e6)
                starts.append(duration)
                if number % 2 == 0:
                    before = wal.stat().st_size
                    daemon.call("epoch_compact")
                    require(wal.stat().st_size < before and snap.stat().st_size > FRAME.size, "failed to compact")
                    oracle.compacted()
                    oracle.verify(daemon, wal)
                    compactions += 1
            else:
                # A normal upstream edit races at least one pending action.
                name = f"fact:{order[0] * 8:03}"
                receipt = daemon.call("epoch_invalidate", observation=oracle.pin(name))
                oracle.apply(name, receipt)

            for j in order:
                old = pins[j]
                name = old["id"]
                value = f"{j}/{i}/{old['causal_epoch']}/{sum(old['inputs'].values())}"
                require(writes[j] == request("epoch_commit", observation=old, value=value), writes[j])
                stale = old != oracle.pin(name)
                daemon.send(writes[j])
                reply = daemon.read()
                if stale:
                    stale_attempts += 1
                    require(reply.get("error", {}).get("code") == -32004 and "result" not in reply,
                            f"stale commit accepted or wrong rejection: {reply}")
                    rejected[j] += 1
                    if i in cuts:
                        boot_rejections += 1
                else:
                    require("result" in reply and "error" not in reply, reply)
                    oracle.apply(name, reply["result"], value)
                pool[j].send(reply)

        for j, proc in enumerate(pool):
            require(proc.read() == dict(ok=rounds - rejected[j], stale=rejected[j]), f"worker {j} disagreed")
            proc.finish()
        oracle.verify(daemon, wal)
        daemon.finish()
        # Include acknowledged post-fifth-kill work in the recovery oracle.
        daemon, final, _ = start()
        oracle.start(final)
        oracle.verify(daemon, wal)
        daemon.finish()

    require(len(recoveries) == 5 and boot_rejections == 40, "missing crash or boot fence")
    require(40 < sum(rejected) < rounds * 8, "missing stale or fresh control")
    stale_accepted = stale_attempts - sum(rejected)
    report = dict(seed=seed, sync=sync, nodes=len(oracle.parents), go_workers=4, python_workers=4,
                  operations=rounds * 8, commits=rounds * 8 - sum(rejected), stale_rejected=sum(rejected),
                  boot_rejections=boot_rejections, stale_accepted=stale_accepted,
                  stale_action_rate_pct=100 * stale_accepted / (rounds * 8), acknowledged_mutations=oracle.acks,
                  lost_acknowledged=oracle.acks - oracle.verified_acks, unconfirmed_writes_recovered=races,
                  sigkills=len(cuts),
                  injected_bytes=tails, corrupt_restarts=len(cuts) - len(recoveries), compactions=compactions,
                  recovery_ms=recoveries, process_to_info_ms=starts)
    require(0 < min(recoveries) and max(recoveries) < 10, f"recovery exceeded 10 ms: {report}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--rounds", type=int, default=400, help="decisions per worker")
    parser.add_argument("--sync", choices=("always", "batch"), default="batch")
    parser.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker is not None:
        worker(args.worker, args.rounds)
        return
    with tempfile.TemporaryDirectory(prefix="slab-crash-") as temp:
        print(json.dumps(run(Path(temp), args.rounds, args.seed, args.sync), indent=2))


if __name__ == "__main__":
    main()
