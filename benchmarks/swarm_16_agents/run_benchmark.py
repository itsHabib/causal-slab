"""Run the mixed-language benchmark or exercise its protocol without TCP."""
import argparse
import contextlib
import json
import math
import os
from pathlib import Path
import selectors
import sqlite3
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import ecs
from benchmarks.swarm_16_agents.topology import MODES, SEED, build_topology, generate_workload
from benchmarks.swarm_16_agents.worker_py import COUNTERS, Client, RuledOut, Worker

# On an external checkout TMPDIR may be exFAT. Keep all executables and
# SQLite files on the build volume chosen by the caller.
if os.environ.get("GOTMPDIR"):
    GO_TMP = Path(os.environ["GOTMPDIR"]).resolve()
    LOCAL = GO_TMP.parent if GO_TMP.name == "go-tmp" else GO_TMP
elif sys.platform == "darwin" and ROOT.is_relative_to("/Volumes"):
    raise RuntimeError("set GOTMPDIR to an APFS build directory before running on an external volume")
else:
    LOCAL = Path(tempfile.gettempdir())
    GO_TMP = LOCAL / "go-tmp"
BIN = LOCAL / "causal-slab-swarm16-bin"
GO = ROOT / "sdk/go"
WORKERS = 16


def build(directory=BIN, *, wal=True):
    directory.mkdir(parents=True, exist_ok=True)
    GO_TMP.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, COPYFILE_DISABLE="1", GOTMPDIR=str(GO_TMP), CGO_ENABLED="0")
    for name in ("slabd", "swarm16-worker"):
        subprocess.run(["go", "build", "-ldflags=-s -w", "-o", directory / name, "./cmd/" + name],
                       check=True, env=env, cwd=GO)
    if wal and subprocess.check_output(["go", "env", "CGO_ENABLED"], cwd=GO, text=True).strip() == "1":
        # The external linker otherwise puts its object files in TMPDIR.
        with tempfile.TemporaryDirectory(dir=GO_TMP) as linkdir:
            binary = directory / "swarm16-wal"
            subprocess.run(["go", "build", "-ldflags", "-tmpdir=" + linkdir, "-o", binary,
                            "./cmd/swarm16-worker"], cwd=GO, check=True, env=dict(env, CGO_ENABLED="1"))
            return binary


def check_snapshot(db, revision):
    fact = db.graph.get_fact("probe")
    if (db.store_revision != revision or fact.rev != revision
            or fact.full_content != ("up" if revision == 1 else "down")
            or tuple(db.graph.get_claim("ready").requires) != (("probe", 1),)
            or db.stale_cone() != (() if revision == 1 else ("ready",))
            or db.graph.get_hypothesis("fix").falsifying_trace != "probe failed"):
        raise RuntimeError(f"incorrect persisted snapshot at revision {revision}")


def persistence(go_reader=None):
    with tempfile.TemporaryDirectory(dir=LOCAL) as tmp:
        path = Path(tmp) / "incident.db"
        with ecs.ECS.open(path) as first:
            with first.transaction():
                first.observe_fact("probe", "up")
                first.derive_claim("ready", "ready to deploy", depends_on=["probe"])
                first.rule_out("fix", "failed fix", falsifying_trace="probe failed")
            with contextlib.closing(sqlite3.connect(path)) as connection:
                if connection.execute("PRAGMA journal_mode").fetchone()[0] != "wal":
                    raise RuntimeError("WAL not active")
            subprocess.run([sys.executable, "-B", __file__, "--wal-child", path], check=True)
            try:
                first.observe_fact("probe", "obsolete")
            except ecs.StoreConflict:
                first.refresh()
            else:
                raise RuntimeError("stale writer was accepted")
            check_snapshot(first, 2)
        with ecs.ECS.open(path) as restarted:
            check_snapshot(restarted, 2)
        if go_reader:
            subprocess.run([go_reader, "--verify-wal", path], check=True)
    return {"journal_mode": "wal", "store_conflict": True, "stale_reads": 0,
            "python_restart": "passed", "go_reader": "passed" if go_reader else "skipped (cgo disabled)"}


def shards(graph, total_ops=10000):
    if total_ops < WORKERS * 8:
        raise ValueError("need at least eight operations per worker for both phases")
    jobs = generate_workload(graph["seed"], total_ops, WORKERS)
    return [dict(worker=i, workers=WORKERS, nodes=graph["nodes"], masks=graph["masks"], ops=ops)
            for i, ops in enumerate(jobs)]


def seed(rpc, nodes):
    for n in nodes[:64]:
        rpc("observe", {"id": n["id"], "content": "initial"})


class MemoryNode:
    """Single-writer subset of slabd's RPC methods for a deterministic schedule."""
    def __init__(self):
        self.records = {}
        self.clock = {}

    def __call__(self, method, params):
        if method == "clock":
            if any(v > self.clock.get(k, 0) for k, v in params["min_clock"].items()):
                raise ValueError("behind fence")
            return {"node": "swarm", "clock": self.clock.copy()}
        if method == "state":
            if any(v > self.clock.get(k, 0) for k, v in params["min_clock"].items()):
                raise ValueError("behind fence")
            return {"node": "swarm", "state": {"clock": self.clock, "records": self.records.copy(),
                                                "record_count": len(self.records)}}
        key = params["id"]
        old = self.records.get(key, {})
        if method == "observe":
            if "falsifying_trace" in old:
                raise RuledOut(key)
            fields = {"content": params["content"]}
        elif method == "rule_out":
            fields = {k: params[k] for k in ("description", "falsifying_trace")}
        else:
            raise ValueError(method)
        if any(old.get(k) != v for k, v in fields.items()):
            rev = self.clock.get("swarm", 0) + 1
            self.clock = {"swarm": rev}
            self.records[key] = dict(fields, revision=rev, tick=rev, writer="swarm")
        return {"clock": self.clock}


def simulate(jobs, mode):
    rpc = MemoryNode()
    seed(rpc, jobs[0]["nodes"])
    workers = [Worker(job, mode, rpc) for job in jobs]
    ordered = sorted((op["seq"], i, op) for i, job in enumerate(jobs) for op in job["ops"])
    for _, i, op in ordered:
        workers[i].step(op)
    return [w.report for w in workers]


def metrics(reports, elapsed):
    stats = {key: sum(r[key] for r in reports) for key in COUNTERS}
    count = stats["ops_completed"]
    go = sum(r["language"] == "go" for r in reports)
    latencies = sorted(x for r in reports for x in r["latencies_us"])
    stats.update(total_ops=count, go_workers=go, python_workers=len(reports) - go,
                 wall_time_ms=elapsed * 1000, throughput_ops_sec=count / elapsed,
                 stale_action_rate_pct=100 * stats["stale_actions_executed"] / stats["actions_executed"])
    for p in (50, 95, 99):
        us = latencies[math.ceil(count * p / 100) - 1]
        stats[f"latency_p{p}_us"] = us
        stats[f"latency_p{p}_ms"] = us / 1000
    return stats


def compare(baselines):
    full = baselines["full_reverify"]["nodes_recomputed"]
    for stats in baselines.values():
        stats["recompute_saved_vs_full_pct"] = 100 * (full - stats["nodes_recomputed"]) / full


def replay(graph, reports, baselines):
    # Sampling sequence numbers are shared by all modes. A write race changes
    # the winner's clock, so omit clocks from this logical (not wall-time) order.
    events = {}
    for mode in MODES:
        for report in reports[mode]:
            for event in report["timeline"]:
                seq = event["seq"]
                if seq not in events:
                    events[seq] = {k: event[k] for k in ("seq", "epoch", "worker", "op", "kind", "target")}
                    events[seq]["language"] = report["language"]
                events[seq][mode] = {k: event[k] for k in ("stale", "blocked", "ruled_out", "recomputed")}
    keys = sorted(events)
    # Retain rare ledger events and one event per worker, then span the run.
    chosen = {i for i in keys if i < 2 or events[i]["kind"] in ("rule_out", "retry")}
    for worker in range(WORKERS):
        chosen.add(next(i for i in keys if events[i]["worker"] == worker))
    rest = [i for i in keys if i not in chosen]
    slots = 60 - len(chosen)
    chosen.update(rest[i * len(rest) // slots] for i in range(slots))
    return {"seed": graph["seed"], "topology": {key: graph[key] for key in ("nodes", "edges", "cones")},
            "timeline": [events[i] for i in sorted(chosen)], "baselines": baselines}


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=6)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    for stream in (process.stdin, process.stdout, process.stderr):
        if stream:
            stream.close()


@contextlib.contextmanager
def server(directory, nodes, offline):
    if offline:
        process = subprocess.Popen([directory / "swarm16-worker", "--serve-stdio"],
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    else:
        process = subprocess.Popen([directory / "slabd", "--id", "swarm", "--listen", "127.0.0.1:0"],
                                   stderr=subprocess.PIPE,
                                   env=dict(os.environ, GOGC="20", GOMEMLIMIT="12MiB"))
    try:
        if offline:
            for node in nodes[:64]:
                request = dict(jsonrpc="2.0", id=1, method="observe",
                               params={"id": node["id"], "content": "initial"})
                process.stdin.write(json.dumps(request).encode() + b"\n")
                process.stdin.flush()
                json.loads(process.stdout.readline())["result"]["clock"]
            yield process, "stdio"
        else:
            # slabd prints the OS-assigned address after it has bound the port.
            line = process.stderr.readline().decode()
            if " listening on 127.0.0.1:" not in line:
                raise RuntimeError("slabd failed to start: " + line)
            url = "http://" + line.split(" listening on ")[1].split("/rpc")[0]
            with contextlib.closing(Client(url)) as client:
                seed(client, nodes)
            yield process, url
        if offline:
            process.stdin.close()
        else:
            process.terminate()
        if process.wait(timeout=6):
            raise RuntimeError(f"node shutdown failed with status {process.returncode}")
    finally:
        stop(process)


def rss_sample(pids):
    output = subprocess.run(["ps", "-o", "rss=", "-o", "pid=", "-p", ",".join(map(str, pids))],
                            text=True, capture_output=True)
    readings = {int(pid): int(rss) / 1024 for rss, pid in
                (row.split() for row in output.stdout.splitlines() if row.strip())}
    # Keep only complete simultaneous samples. A PID may have just exited.
    if readings.keys() == set(pids):
        return [readings[pid] for pid in pids]
    if output.returncode and output.stderr:
        raise RuntimeError(output.stderr.strip())


def monitor(processes, node, folder, streams, offline):
    pids = [node.pid] + [p.pid for p in processes]
    ready = [folder / f"ready.{i}" for i in range(len(processes))]
    start = None
    peaks = {"peak_total_rss_mb": None, "peak_slabd_rss_mb": None,
             "peak_go_worker_rss_mb": None, "peak_python_worker_rss_mb": None}
    samples = 0
    deadline = time.monotonic() + 180
    while True:
        if time.monotonic() > deadline:
            raise TimeoutError("worker deadline exceeded")
        if node.poll() is not None:
            raise RuntimeError(f"node exited {node.returncode}")
        for i, process in enumerate(processes):
            if process.poll() not in (None, 0):
                raise RuntimeError(f"worker {i} exited {process.returncode}")
        if start is None and all(marker.exists() for marker in ready):
            start = time.monotonic()
            (folder / "start").touch()
        if all(p.returncode == 0 for p in processes):
            if not offline and not samples:
                raise RuntimeError("no complete RSS sample for the live run")
            return time.monotonic() - start, dict(peaks, rss_samples=samples)
        if offline:
            # One complete request at a time on a real Node.ServeJSON stream.
            # This relay deliberately does not approximate HTTP performance.
            for key, _ in streams.select(.01):
                request = key.fileobj.readline()
                if not request:
                    streams.unregister(key.fileobj)
                    continue
                node.stdin.write(request)
                node.stdin.flush()
                reply = node.stdout.readline()
                if not reply:
                    raise RuntimeError("node closed the RPC stream")
                key.data.write(reply)
                key.data.flush()
        else:
            if start:
                rss = rss_sample(pids)
                if rss is not None:
                    samples += 1
                    midpoint = 1 + len(processes) // 2
                    values = (sum(rss), rss[0], max(rss[1:midpoint]), max(rss[midpoint:]))
                    for key, value in zip(peaks, values):
                        peaks[key] = max(peaks[key] or 0, value)
            time.sleep(.01)


def run_mode(jobs, mode, directory=BIN, *, offline=False):
    with (tempfile.TemporaryDirectory(dir=LOCAL) as tmp,
          server(directory, jobs[0]["nodes"], offline) as (node, url),
          selectors.DefaultSelector() as streams, contextlib.ExitStack() as children):
        folder = Path(tmp)
        processes = []
        outputs = []
        for i, job in enumerate(jobs):
            src, out = folder / f"input.{i}", folder / f"out.{i}"
            src.write_text(json.dumps(job))
            outputs.append(out)
            python = i >= len(jobs) // 2
            argv = ([sys.executable, "-B", "-S", HERE / "worker_py.py"] if python
                    else [directory / "swarm16-worker"])
            argv += ["--input", src, "--out", out, "--url", url, "--mode", mode, "--barrier", folder]
            pipe = subprocess.PIPE if offline else None
            env = None if python else dict(os.environ, GOMAXPROCS="1", GOGC="15", GOMEMLIMIT="8MiB")
            child = subprocess.Popen(argv, stdin=pipe, stdout=pipe, env=env)
            processes.append(child)
            children.callback(stop, child)
            if offline:
                streams.register(child.stdout, selectors.EVENT_READ, child.stdin)
        elapsed, memory = monitor(processes, node, folder, streams, offline)
        reports = [json.loads(out.read_text()) for out in outputs]
        for i, r in enumerate(reports):
            language = "go" if i < len(jobs) // 2 else "python"
            if ((r["worker"], r["mode"], r["language"]) != (i, mode, language)
                    or r["ops_completed"] != len(jobs[i]["ops"])
                    or len(r["latencies_us"]) != r["ops_completed"]):
                raise RuntimeError(f"incomplete or unexpected worker report {i}")
        return reports, metrics(reports, elapsed) | memory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-memory-smoke", action="store_true",
                        help="exercise all workers over pipes without TCP or ps")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--wal-child", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.wal_child:
        with ecs.ECS.open(args.wal_child) as db:
            check_snapshot(db, 1)
            db.observe_fact("probe", "down")
            check_snapshot(db, 2)
        return

    wal = persistence(build())
    graph = build_topology()
    jobs = shards(graph)
    reports, baselines = {}, {}
    for mode in MODES:
        reports[mode], baselines[mode] = run_mode(jobs, mode, offline=args.in_memory_smoke)
        # The schedule fixes the set of changed IDs, independent of write order.
        # Compare every worker against a deterministic single-threaded run.
        for actual, expected in zip(reports[mode], simulate(jobs, mode)):
            for field in COUNTERS:
                if actual[field] != expected[field]:
                    raise RuntimeError(f"{mode} worker {actual['worker']} disagrees on {field}")
    compare(baselines)
    transport = "stdio" if args.in_memory_smoke else "http"
    results = dict(seed=SEED, transport=transport, persistence=wal, baselines=baselines,
                   bitset_backend=ecs.DEFAULT_KERNEL.backend_name)
    print(json.dumps(results, indent=2))
    # Offline smoke runs cannot replace live measurements accidentally.
    if not args.in_memory_smoke or args.output_dir:
        folder = args.output_dir or HERE
        folder.mkdir(parents=True, exist_ok=True)
        results["workers"] = reports
        trace = replay(graph, reports, baselines)
        trace["transport"] = transport
        for name, value in (("results", results), ("replay_trace", trace)):
            (folder / (name + ".json")).write_text(json.dumps(value, indent=2) + "\n")


if __name__ == "__main__":
    main()
