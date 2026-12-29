"""Single-process swarm worker. Only the coordinator needs to import ECS."""
import json
import os
import socket
import sys
import time

COUNTERS = ("ops_completed", "actions_executed", "stale_actions_executed",
            "stale_actions_blocked", "nodes_recomputed", "nodes_skipped_clean",
            "ruled_out_retries", "ruled_out_prevented")


class RuledOut(RuntimeError):
    """slabd rejected a write to a permanently retired ID."""


class Client:
    def __init__(self, url):
        self.sock = None
        self.buf = None
        self.host = None
        if url != "stdio":
            if not url.startswith("http://"):
                raise ValueError("expected http://host:port")
            rest = url[7:]
            hostport, _, path = rest.partition("/")
            if path not in ("", "rpc"):
                raise ValueError("expected http://host:port")
            host, sep, port_s = hostport.rpartition(":")
            if not sep:
                raise ValueError("expected http://host:port")
            self.host = hostport.encode("ascii")
            self.sock = socket.create_connection((host, int(port_s)), timeout=10)
            self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.buf = self.sock.makefile("rb", buffering=65536)

    def __call__(self, method, params):
        body = json.dumps(dict(jsonrpc="2.0", id=1, method=method, params=params),
                          separators=(",", ":")).encode("utf-8")
        if self.sock is None:
            sys.stdout.buffer.write(body + b"\n")
            sys.stdout.buffer.flush()
            reply = json.loads(sys.stdin.readline())
        else:
            req = (b"POST /rpc HTTP/1.1\r\nHost: " + self.host +
                   b"\r\nContent-Type: application/json\r\nContent-Length: " +
                   str(len(body)).encode("ascii") + b"\r\nConnection: keep-alive\r\n\r\n" + body)
            self.sock.sendall(req)
            status_line = self.buf.readline()
            parts = status_line.split(None, 2)
            if len(parts) < 2 or parts[1] != b"200":
                raise RuntimeError(status_line[:160])
            length = None
            chunked = False
            while True:
                line = self.buf.readline()
                if line in (b"\r\n", b"\n", b""):
                    break
                k, _, v = line.partition(b":")
                kl = k.strip().lower()
                if kl == b"content-length":
                    length = int(v.strip())
                elif kl == b"transfer-encoding" and b"chunked" in v.lower():
                    chunked = True
            if chunked:
                chunks = []
                while True:
                    size = int(self.buf.readline().strip().split(b";", 1)[0], 16)
                    if size == 0:
                        self.buf.readline()
                        break
                    chunks.append(self.buf.read(size))
                    self.buf.readline()
                data = b"".join(chunks)
            else:
                data = self.buf.read(length) if length is not None else self.buf.read()
            reply = json.loads(data)
        if reply.get("jsonrpc") != "2.0" or reply.get("id") != 1:
            raise RuntimeError(reply)
        if "error" in reply:
            if reply["error"]["code"] == -32002:
                raise RuledOut(reply)
            raise RuntimeError(reply)
        return reply["result"]

    def close(self):
        if self.buf:
            self.buf.close()
        if self.sock:
            self.sock.close()


def indices(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


class Worker:
    """Planned actions retain independent immutable snapshots of all input facts."""

    def __init__(self, job, mode, rpc):
        self.rpc = rpc
        self.mode = mode
        self.report = dict(worker=job["worker"], language="python", mode=mode,
                           latencies_us=[], timeline=[], **dict.fromkeys(COUNTERS, 0))
        self.ids = [n["id"] for n in job["nodes"]]
        self.index = {name: i for i, name in enumerate(self.ids)}
        self.ancestors = []
        self.roots = []
        for i, node in enumerate(job["nodes"]):
            mask = 1 << i
            for parent in node["requires"]:
                mask |= self.ancestors[parent]
            self.ancestors.append(mask)
            self.roots.append(tuple(indices(mask & ((1 << 64) - 1))))
        self.cones = [sum(word << (64 * i) for i, word in enumerate(job["masks"][name]))
                      for name in self.ids[:64]]
        self.dirty = 0
        self.clock = {}
        self.synced_clock = None
        self.current = self.snapshot()
        self.pins = [self.pin(i) for i in range(len(self.ids))]
        self.history = {}

    def snapshot(self):
        if self.synced_clock is not None:
            head = self.rpc("clock", {"min_clock": self.clock})["clock"]
            if any(head.get(k, 0) < v for k, v in self.clock.items()):
                raise RuntimeError("clock behind causal fence")
            self.clock = head
            if head == self.synced_clock:
                return self.current
        state = self.rpc("state", {"min_clock": self.clock})["state"]
        if any(state["clock"].get(k, 0) < v for k, v in self.clock.items()):
            raise RuntimeError("state behind causal fence")
        self.clock = state["clock"]
        self.synced_clock = state["clock"]
        self.records = state["records"]
        if state["record_count"] != len(self.records):
            raise RuntimeError("incomplete snapshot")
        revisions = tuple(self.records[name]["revision"] for name in self.ids[:64])
        if min(revisions) < 1 or any(self.records[name].get("falsifying_trace") for name in self.ids[:64]):
            raise RuntimeError("invalid fact")
        return revisions

    def pin(self, i):
        return tuple(self.current[f] for f in self.roots[i])

    def rebuild(self, mask):
        # Node numbers are topological. Each evaluation materializes an
        # independent vector of the transitive revisions used by this node.
        for i in indices(mask):
            self.pins[i] = self.pin(i)
        self.dirty &= ~mask
        self.report["nodes_recomputed"] += mask.bit_count()

    def step(self, op):
        start = time.perf_counter_ns()
        report = self.report
        target, kind = op["target"], op["kind"]
        before = report["nodes_recomputed"]
        stale = blocked = ruled_out = False
        if kind == "retry" and self.mode == "naive":
            try:
                self.rpc("observe", {"id": target, "content": "retry"})
            except RuledOut:
                report["ruled_out_retries"] += 1
                ruled_out = True
            else:
                raise RuntimeError(f"retry unexpectedly accepted for {target}")
        elif kind == "observe":
            self.clock = self.rpc("observe", {"id": target, "content": f"sample-{op['seq']}"})["clock"]
        elif kind == "rule_out":
            self.clock = self.rpc("rule_out", dict(id=target, description="failed fix",
                                                    falsifying_trace="probe failed"))["clock"]
        else:
            previous = self.current
            self.current = self.snapshot()
            i = self.index.get(target)
            # Ground truth is independent of the dirty mask, including for naive.
            clean = i is not None and self.pins[i] == self.pin(i)
            stale = kind == "execute" and not clean
            if self.mode != "naive":
                if self.current != previous:
                    if self.mode == "full_reverify":
                        self.rebuild((1 << len(self.ids)) - (1 << 64))
                    else:
                        for f, revision in enumerate(self.current):
                            if revision != previous[f]:
                                self.dirty |= self.cones[f]
                if i is not None and self.dirty & (1 << i):
                    self.rebuild(self.dirty & self.ancestors[i])
                if clean and before == report["nodes_recomputed"]:
                    report["nodes_skipped_clean"] += 1

            if kind == "execute":
                report["actions_executed"] += 1
                executed_stale = self.pins[i] != self.pin(i)
                blocked = stale and not executed_stale
                report["stale_actions_executed"] += int(executed_stale)
                report["stale_actions_blocked"] += int(blocked)
            elif kind == "derive":
                # The explicit request itself isn't preventive cache maintenance.
                if self.mode == "naive":
                    self.history.setdefault(i, []).append(self.pin(i))
                elif before == report["nodes_recomputed"]:
                    self.pins[i] = self.pin(i)
            elif kind == "retry":
                ruled_out = bool(self.records.get(target, {}).get("falsifying_trace"))
                if not ruled_out:
                    raise RuntimeError(f"missing rule_out for {target}")
                report["ruled_out_prevented"] += 1
            else:
                raise ValueError(kind)
        report["latencies_us"].append((time.perf_counter_ns() - start) / 1000)
        report["ops_completed"] += 1
        # Also retain both sides of a write race and selected ledger pairs.
        if op["seq"] % 37 == 0 or op["seq"] == 1 or target in ("fix:000", "fix:100", "fix:200"):
            report["timeline"].append(dict(**op, worker=report["worker"], stale=stale,
                                           blocked=blocked, ruled_out=ruled_out,
                                           recomputed=report["nodes_recomputed"] - before,
                                           clock=self.clock["swarm"]))


def synchronize(directory, worker, count, phase):
    prefix = os.path.join(directory, phase + ".")
    with open(prefix + str(worker), "xb"):
        pass
    deadline = time.monotonic() + 60
    names = ([os.path.join(directory, "start")] if phase == "ready" else
             [prefix + str(i) for i in range(count)])
    for name in names:
        while not os.path.exists(name):
            if time.monotonic() > deadline:
                raise TimeoutError(name)
            time.sleep(.001)


def parse_args(argv):
    opts = {}
    i = 0
    while i < len(argv):
        flag = argv[i]
        if not flag.startswith("--") or i + 1 >= len(argv):
            raise SystemExit(f"invalid argument: {flag}")
        opts[flag[2:]] = argv[i + 1]
        i += 2
    for name in ("input", "url", "out", "barrier", "mode"):
        if name not in opts:
            raise SystemExit(f"missing --{name}")
    if opts["mode"] not in ("naive", "full_reverify", "causal_slab"):
        raise SystemExit(f"invalid mode: {opts['mode']}")
    return opts


def main():
    opts = parse_args(sys.argv[1:])
    with open(opts["input"]) as stream:
        job = json.load(stream)
    rpc = Client(opts["url"])
    try:
        worker = Worker(job, opts["mode"], rpc)
        phase = "ready"
        for op in job["ops"]:
            current = "writes" if op["kind"] in ("observe", "rule_out") else "reads"
            current += "." + str(op["epoch"])
            if phase != current:
                synchronize(opts["barrier"], job["worker"], job["workers"], phase)
                phase = current
            worker.step(op)
        synchronize(opts["barrier"], job["worker"], job["workers"], phase)
        with open(opts["out"], "w") as stream:
            json.dump(worker.report, stream)
    finally:
        rpc.close()


if __name__ == "__main__":
    main()
