"""A synchronous client for guarded commits on one trusted slabd authority."""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
import http.client
import json
import subprocess
import threading
import time
from types import MappingProxyType
from typing import BinaryIO, Mapping
from urllib.parse import urlsplit

_LIMIT = 8 << 20


class StaleObservation(RuntimeError):
    """No write occurred. Discard the computed output and start over."""


class UnknownOutcome(RuntimeError):
    """Inspect the target before retrying a write whose reply was lost."""


class RPCError(RuntimeError):
    """A server rejection other than a stale observation."""

    def __init__(self, code: int, message: str):
        self.code = code
        super().__init__(message)


@dataclass(frozen=True)
class Observation:
    id: str
    instance_id: str
    boot_gen: int
    causal_epoch: int
    inputs: Mapping[str, int]
    commits: int
    fresh: bool
    value: str

    def __post_init__(self):
        if (not self.id or not self.instance_id or self.boot_gen < 1 or self.causal_epoch < 1
                or not isinstance(self.inputs, dict) or type(self.fresh) is not bool):
            raise ValueError("invalid observation")
        object.__setattr__(self, "inputs", MappingProxyType(self.inputs.copy()))

    def to_wire(self) -> dict:
        return {**vars(self), "inputs": dict(self.inputs)}


@dataclass(frozen=True)
class Receipt:
    server_instance_epoch: int
    causal_epoch: int


@dataclass(frozen=True)
class Info:
    instance_id: str
    boot_gen: int
    server_instance_epoch: int
    nodes: int
    recovery_ns: int
    truncated_bytes: int

    def __post_init__(self):
        if (not self.instance_id or type(self.boot_gen) is not int or self.boot_gen < 1
                or type(self.server_instance_epoch) is not int or self.server_instance_epoch < 0
                or type(self.nodes) is not int or self.nodes < 0
                or type(self.recovery_ns) is not int or self.recovery_ns < 0
                or type(self.truncated_bytes) is not int or self.truncated_bytes < 0):
            raise ValueError("invalid epoch info")


class Client:
    """Share one HTTP connection across calls. Use as a context manager.

    Reads reconnect on transport loss. A mutation is sent at most once,
    including when the daemon restarts between observation and commit.
    """

    def __init__(self, url: str = "http://127.0.0.1:8796", *, timeout: float = 10,
                 streams: tuple[BinaryIO, BinaryIO] | None = None):
        self._lock = threading.Lock()
        self._child = None
        self._closed = False
        self._streams = streams
        self._stream_error = None
        self._http = None
        if streams is None:
            root = urlsplit(url)
            if (root.scheme not in ("http", "https") or not root.hostname or root.username is not None
                    or root.path not in ("", "/", "/rpc") or root.query or root.fragment):
                raise ValueError("expected a slabd HTTP(S) root")
            connection = http.client.HTTPSConnection if root.scheme == "https" else http.client.HTTPConnection
            self._http = connection(root.hostname, root.port, timeout=timeout)

    @classmethod
    def start(cls, executable: str, *args: str) -> Client:
        """Start a private daemon without listening on a port."""
        child = subprocess.Popen([executable, *args, "--stdio"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        client = cls(streams=(child.stdout, child.stdin))
        client._child = child
        try:
            client.info()
        except BaseException as exc:
            client.__exit__(type(exc), exc, exc.__traceback__)
            raise
        return client

    def __enter__(self) -> Client:
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            self.close()
        except Exception as cleanup:
            if exc is None:
                raise
            # Keep the primary exception, especially a write with a lost reply.
            if hasattr(exc, "add_note"):
                exc.add_note(f"closing slabd also failed: {cleanup}")

    @staticmethod
    def _wait(child):
        try:
            status = child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
            raise
        if status:
            raise subprocess.CalledProcessError(status, child.args)

    def close(self):
        """Close HTTP or an owned process. Supplied streams remain caller-owned."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._http:
                self._http.close()
            if self._child:
                with ExitStack() as cleanup:
                    cleanup.callback(self._wait, self._child)
                    cleanup.callback(self._child.stdout.close)
                    cleanup.callback(self._child.stdin.close)

    def _exchange(self, body: bytes) -> bytes:
        if self._streams:
            reader, writer = self._streams
            try:
                if writer.write(body + b"\n") != len(body) + 1:
                    raise OSError("short write to slabd")
                writer.flush()
                data = reader.readline(_LIMIT + 2)
                if len(data) > _LIMIT + 1 or not data.endswith(b"\n"):
                    raise EOFError("incomplete slabd reply")
                return data[:-1]
            except BaseException as exc:
                self._stream_error = exc
                raise
        self._http.request("POST", "/rpc", body, {"Content-Type": "application/json"})
        reply = self._http.getresponse()
        if reply.status != 200:
            self._http.close()
            raise ValueError(f"slabd returned HTTP {reply.status}")
        data = reply.read(_LIMIT + 1)
        if len(data) > _LIMIT:
            self._http.close()
            raise ValueError("oversized slabd reply")
        rem = getattr(reply, "length", None)
        if type(rem) is int and rem > 0:
            self._http.close()
            raise EOFError("incomplete slabd reply")
        return data

    def _call(self, method: str, **params):
        body = json.dumps(dict(jsonrpc="2.0", id=1, method=method, params=params),
                          ensure_ascii=False, separators=(",", ":")).encode()
        if len(body) > _LIMIT:
            raise ValueError("request exceeds 8 MiB")
        read = method in ("epoch_observe", "epoch_info")
        with self._lock:
            if self._closed:
                raise RuntimeError("client closed")
            if self._stream_error is not None:
                raise RuntimeError("slabd stream unusable") from self._stream_error
            for attempt in range(5):
                try:
                    result = json.loads(self._exchange(body))
                    if (not isinstance(result, dict) or result.get("id") != 1 or result.get("jsonrpc") != "2.0"
                            or ("result" in result) == ("error" in result)):
                        raise ValueError("invalid JSON-RPC response")
                    if "error" in result:
                        fault = result["error"]
                        if (not isinstance(fault, dict) or type(fault.get("code")) is not int
                                or not isinstance(fault.get("message"), str)):
                            raise ValueError("invalid JSON-RPC error")
                    break
                except (OSError, EOFError, http.client.HTTPException, ValueError) as exc:
                    if self._http:
                        self._http.close()
                    else:
                        # A delayed reply must never acknowledge the next call.
                        self._stream_error = exc
                    if not read:
                        raise UnknownOutcome(method) from exc
                    if not self._http or attempt == 4 or isinstance(exc, ValueError):
                        raise
                    time.sleep(.01 * 2**attempt)
        if "error" in result:
            fault = result["error"]
            if fault["code"] == -32004:
                raise StaleObservation(fault["message"])
            if fault["code"] == -32005 and not read:
                raise UnknownOutcome(fault["message"])
            raise RPCError(fault["code"], fault["message"])
        return result["result"]

    def _write(self, method: str, **params) -> Receipt:
        raw = self._call(method, **params)
        try:
            receipt = Receipt(**raw)
            if (type(receipt.server_instance_epoch) is not int or type(receipt.causal_epoch) is not int
                    or receipt.server_instance_epoch < 1 or receipt.causal_epoch < 1):
                raise ValueError("invalid receipt")
            return receipt
        except (TypeError, ValueError) as exc:
            raise UnknownOutcome(method) from exc

    def register(self, node: str, *parents: str) -> Receipt:
        """Install a node after its parents. An identical definition is a no-op."""
        return self._write("epoch_register", id=node, parents=parents)

    def link(self, node: str, parent: str) -> Receipt:
        return self._write("epoch_link", id=node, parent=parent)

    def observe(self, node: str) -> Observation:
        return self.batch_observe(node)[0]

    def batch_observe(self, *nodes: str) -> list[Observation]:
        """Return one consistent cut in caller order."""
        if not nodes:
            raise ValueError("expected at least one node")
        observations = [Observation(**o) for o in self._call("epoch_observe", ids=nodes)]
        if (tuple(o.id for o in observations) != nodes
                or len({(o.instance_id, o.boot_gen) for o in observations}) != 1):
            raise ValueError("incomplete or inconsistent observation batch")
        return observations

    def commit_if_fresh(self, observed: Observation, value: str) -> Receipt:
        """Publish exactly once for this observation or raise StaleObservation."""
        return self._write("epoch_commit", observation=observed.to_wire(), value=value)

    def invalidate(self, node: str) -> Receipt:
        return self.invalidate_if_fresh(self.observe(node))

    def invalidate_if_fresh(self, observed: Observation) -> Receipt:
        return self._write("epoch_invalidate", observation=observed.to_wire())

    def info(self) -> Info:
        raw = self._call("epoch_info")
        try:
            return Info(**raw)
        except (TypeError, ValueError) as exc:
            raise ValueError("invalid epoch info") from exc

    def compact(self) -> Info:
        raw = self._call("epoch_compact")
        try:
            return Info(**raw)
        except (TypeError, ValueError) as exc:
            raise UnknownOutcome("epoch_compact") from exc
