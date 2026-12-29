"""Real daemons and independently connected worker processes.

The default replication channels are dedicated OS pipes between the Go
processes. Python multiplexes only client RPCs onto each daemon's stdio.
The optional loopback mode sends both kinds of traffic over HTTP.
"""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
import os
from pathlib import Path
import select
import signal
import socket
import subprocess
import sys
import threading
import time

from causal_slab import Client, NotPrimary

ROOT = Path(__file__).resolve().parents[1]
LIMIT = (8 << 20) + 1


def go_build_env(race: bool) -> dict[str, str]:
    env = dict(os.environ, CGO_ENABLED=str(int(race)), GOPROXY="off", GOTOOLCHAIN="local")
    if race and sys.platform == "darwin" and os.access("/private/tmp", os.W_OK):
        # macOS external clang/ld linking (-race) corrupts ARM64 relocations if
        # go-link-* scratch objects land on an exFAT external volume TMPDIR.
        env["TMPDIR"] = "/private/tmp"
        env["GOTMPDIR"] = "/private/tmp"
    return env


@contextmanager
def worker_client():
    """Open the endpoints inherited by a child of ReplicaGroup.spawn."""
    with ExitStack() as stack:
        if "SLAB_URLS" in os.environ:
            client = Client(os.environ["SLAB_URLS"].split(","))
        else:
            streams = []
            for pair in os.environ["SLAB_PIPES"].split(","):
                r, w = map(int, pair.split(":"))
                streams.append((stack.enter_context(os.fdopen(r, "rb")),
                                stack.enter_context(os.fdopen(w, "wb"))))
            client = Client(streams=streams)
        yield stack.enter_context(client)


class _Endpoint:
    """A private request/reply slot using the same relay as the workers."""
    def __init__(self, pair, index):
        self.pair = pair
        self.index = index

    def write(self, data):
        self.reply = self.pair.exchange(self.index, data)
        return len(data)

    def flush(self):
        return None  # exchange already waited for the complete reply

    def readline(self, limit):
        return self.reply[:limit]


class ReplicaGroup:
    """Run a primary and one or more standbys in a fresh directory (POSIX)."""
    def __init__(self, directory: Path, *, members=2, tcp=False, race=False, executable=None,
                 replica_timeout="15s", replication="sync-standby", interval="1h"):
        if members < 2:
            raise ValueError("expected at least two members")
        self.members = range(members)
        self.directory = Path(directory).resolve()
        self.tcp = tcp
        self.race = race
        self.child_env = dict(os.environ)
        if race:
            # A later intentional SIGKILL must never hide a race report.
            self.child_env["GORACE"] = self.child_env.get("GORACE", "") + " halt_on_error=1 exitcode=66"
        self.executable = executable
        self.replica_timeout = replica_timeout
        self.replication = replication
        self.interval = interval
        self.primary = 0
        self.pre_sync_rejections = 0
        self.processes = [None] * members
        self.locks = [threading.RLock() for _ in self.members]
        self.stack = ExitStack()
        self.relays = []
        self.failures = []

    def wal(self, i):
        return self.directory / f"{i}.wal"

    def snapshot(self, i):
        return self.directory / f"{i}.snap"

    def __enter__(self):
        try:
            self.start()
            return self
        except BaseException:
            self.stack.close()
            raise

    def __exit__(self, exc_type, exc, tb):
        self.stack.close()
        if exc is None and self.failures:
            raise self.failures[0]

    def start(self):
        if not self.executable:
            self.executable = self.directory / "slabd"
            flags = ["-race"] if self.race else []
            subprocess.run(["go", "build", "-p", "2", *flags, "-o", self.executable, "./cmd/slabd"],
                           cwd=ROOT / "sdk/go", env=go_build_env(self.race), check=True)
        if self.tcp:
            with ExitStack() as ports:
                self.urls = []
                for _ in self.members:
                    endpoint = ports.enter_context(socket.socket())
                    endpoint.bind(("127.0.0.1", 0))
                    self.urls.append(f"http://127.0.0.1:{endpoint.getsockname()[1]}")
        else:
            # Any member can be promoted. Each direction has a dedicated
            # request pipe and a separate receipt pipe, without a proxy.
            self.outbound = [[] for _ in self.members]
            self.inbound = [[] for _ in self.members]
            for src in self.members:
                for dst in self.members:
                    if src == dst:
                        continue
                    recv, send = os.pipe()
                    reply, ack = os.pipe()
                    for fd in (recv, send, reply, ack):
                        self.stack.callback(os.close, fd)
                    self.outbound[src].append((reply, send))
                    self.inbound[dst].append((recv, ack))
        self.stack.callback(self.stop)
        for i in self.members:
            self.launch(i, "primary" if i == self.primary else "standby")
        self.sync()

    def launch(self, i, role):
        argv = [self.executable, "--id", f"member-{i}", "--role", role,
                "--wal", self.wal(i), "--snapshot", self.snapshot(i),
                "--fence", self.directory / "group.fence", "--replication", self.replication,
                "--sync", "batch", "--interval", self.interval, "--replica-timeout", self.replica_timeout]
        if self.tcp:
            others = ",".join(self.urls[j] for j in self.members if j != i)
            argv.extend(["--listen", self.urls[i].removeprefix("http://"), "--replicas", others])
            p = subprocess.Popen(argv, env=self.child_env)
        else:
            targets = ",".join(f"pipe:{r}:{w}" for r, w in self.outbound[i])
            sources = ",".join(f"{r}:{w}" for r, w in self.inbound[i])
            fds = tuple(fd for pair in self.outbound[i] + self.inbound[i] for fd in pair)
            argv.extend(["--stdio", "--replicas", targets, "--replica-in", sources])
            p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 pass_fds=fds, env=self.child_env)
        self.processes[i] = p
        deadline = time.monotonic() + 15
        with self.direct(i) as client:
            while True:
                try:
                    return client.info()
                except OSError:
                    if not self.tcp or p.poll() is not None or time.monotonic() >= deadline:
                        raise
                    time.sleep(.02)

    def stop(self):
        for p in self.processes:
            if p is None:
                continue
            try:
                if self.tcp:
                    p.terminate()
                else:
                    p.stdin.close()
                if p.wait(timeout=20):
                    self.failures.append(subprocess.CalledProcessError(p.returncode, p.args))
            except (OSError, subprocess.TimeoutExpired) as exc:
                self.failures.append(exc)
                p.kill()
                p.wait()
            finally:
                if p.stdout:
                    p.stdout.close()
        for relay in self.relays:
            relay.join(timeout=5)
            if relay.is_alive():
                self.failures.append(TimeoutError("client relay still running"))

    def exchange(self, i, data):
        with self.locks[i]:
            p = self.processes[i]
            p.stdin.write(data)
            p.stdin.flush()
            if not select.select([p.stdout], [], [], 30)[0]:
                raise TimeoutError(f"daemon {i} did not respond")
            line = p.stdout.readline(LIMIT + 1)
            if not line.endswith(b"\n") or len(line) > LIMIT:
                raise EOFError(f"incomplete reply from daemon {i}, status {p.poll()}")
            return line

    def direct(self, i):
        if self.tcp:
            return Client(self.urls[i])
        endpoint = _Endpoint(self, i)
        return Client(streams=(endpoint, endpoint))

    def client(self):
        if self.tcp:
            return Client(self.urls)
        endpoints = [_Endpoint(self, i) for i in self.members]
        return Client(streams=[(e, e) for e in endpoints])

    def sync(self):
        with self.direct(self.primary) as client:
            a = client.sync_replicas()
        for i in self.members:
            if i == self.primary:
                continue
            with self.direct(i) as other:
                b = other.info()
            if (a.role != "primary" or b.role != "standby" or not a.history_id or
                    (a.history_id, a.leader_term, a.applied_lsn) != (b.history_id, b.leader_term, b.applied_lsn)):
                raise AssertionError((a, b))
        return a

    def failover(self):
        """Kill the actual primary, promote, then restart its old WAL as a would-be primary."""
        with ExitStack() as held:
            for lock in self.locks:
                held.enter_context(lock)
            old = self.primary
            with self.direct(old) as before:
                term = before.info().leader_term
            p = self.processes[old]
            p.kill()
            if p.wait(timeout=10) != -signal.SIGKILL:
                raise RuntimeError("expected SIGKILL")
            if p.stdin:
                p.stdin.close()
                p.stdout.close()
            self.processes[old] = None
            self.primary = (old + 1) % len(self.members)
            with self.direct(self.primary) as new:
                new.promote(term+1)
            resurrected = self.launch(old, "primary")
            if resurrected.role != "standby" or resurrected.leader_term != term:
                raise AssertionError(resurrected)
            with self.direct(old) as zombie:
                try:
                    zombie.register("zombie-write")
                except NotPrimary as exc:
                    if exc.leader_hint != f"member-{self.primary}":
                        raise
                    self.pre_sync_rejections += 1
                else:
                    raise AssertionError("resurrected primary accepted a write")
            return self.sync()

    def relay(self, i, reader, writer):
        try:
            with reader, writer:
                while line := reader.readline(LIMIT + 1):
                    if not line.endswith(b"\n") or len(line) > LIMIT:
                        raise ValueError("invalid worker request")
                    writer.write(self.exchange(i, line))
                    writer.flush()
        except Exception as exc:
            self.failures.append(exc)

    def spawn(self, argv, **kwargs):
        """Give each worker its own RPC links. Leave stdio for work and results."""
        env = dict(self.child_env)
        env.pop("SLAB_URLS", None)
        env.pop("SLAB_PIPES", None)
        if self.tcp:
            return subprocess.Popen(argv, env=dict(env, SLAB_URLS=",".join(self.urls)), **kwargs)
        with ExitStack() as child, ExitStack() as parent:
            endpoints, fds, pipes = [], [], []
            for i in self.members:
                recv, send = os.pipe()
                reply, ack = os.pipe()
                parent.callback(os.close, recv)
                parent.callback(os.close, ack)
                child.callback(os.close, send)
                child.callback(os.close, reply)
                fds.extend((reply, send))
                endpoints.append(f"{reply}:{send}")
                pipes.append((i, recv, ack))
            env["SLAB_PIPES"] = ",".join(endpoints)
            p = subprocess.Popen(argv, pass_fds=fds, env=env, **kwargs)
            parent.pop_all()
            for i, recv, ack in pipes:
                t = threading.Thread(target=self.relay, args=(i, os.fdopen(recv, "rb"), os.fdopen(ack, "wb")),
                                     daemon=True)
                t.start()
                self.relays.append(t)
            return p
