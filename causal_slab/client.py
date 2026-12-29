"""Guarded commits on a trusted slabd authority or a replicated group."""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
import http.client
import json
import socket
import subprocess
import threading
import time
from types import MappingProxyType
from typing import BinaryIO, Mapping
from urllib.parse import urlsplit

_LIMIT = 8 << 20
_StreamPair = tuple[BinaryIO, BinaryIO]


class StaleObservation(RuntimeError):
    """No write occurred. Discard the computed output and start over."""


class UnknownOutcome(RuntimeError):
    """Inspect the target before retrying a write whose reply was lost."""


class RPCError(RuntimeError):
    """A server rejection other than a stale observation."""

    def __init__(self, code: int, message: str):
        self.code = code
        super().__init__(message)


class NotPrimary(RPCError):
    """Definitive refusal. The leader hint is for diagnostics only."""

    def __init__(self, message: str = "NOT_PRIMARY", leader_hint: str = ""):
        self.leader_hint = leader_hint
        super().__init__(-32006, message)


class Behind(RuntimeError):
    """A replica cannot prove it covers this session's history."""


@dataclass(frozen=True, kw_only=True)
class _Replica:
    leader_term: int = 0
    applied_lsn: int = 0
    history_id: str = ""
    role: str = ""

    def __post_init__(self):
        if (type(self.leader_term) is not int or self.leader_term < 0
                or type(self.applied_lsn) is not int or self.applied_lsn < 0
                or not isinstance(self.history_id, str)
                or self.role not in ("", "primary", "standby")):
            raise ValueError("invalid replication metadata")

    @property
    def _position(self):
        return self.history_id, self.leader_term, self.applied_lsn, self.role


@dataclass(frozen=True)
class Observation(_Replica):
    id: str
    instance_id: str
    boot_gen: int
    causal_epoch: int
    inputs: Mapping[str, int]
    commits: int
    fresh: bool
    value: str

    def __post_init__(self):
        super().__post_init__()
        if (not self.id or not isinstance(self.instance_id, str) or not self.instance_id
                or type(self.boot_gen) is not int or self.boot_gen < 1
                or type(self.causal_epoch) is not int or self.causal_epoch < 1
                or not isinstance(self.inputs, dict) or type(self.fresh) is not bool):
            raise ValueError("invalid observation")
        object.__setattr__(self, "inputs", MappingProxyType(self.inputs.copy()))

    def to_wire(self) -> dict:
        data = {**vars(self), "inputs": dict(self.inputs)}
        if self._position == ("", 0, 0, ""):  # legacy daemons reject unknown fields
            for field in _Replica.__annotations__:
                del data[field]
        return data


@dataclass(frozen=True)
class Receipt(_Replica):
    server_instance_epoch: int
    causal_epoch: int

    def __post_init__(self):
        super().__post_init__()
        if (type(self.server_instance_epoch) is not int or type(self.causal_epoch) is not int
                or self.server_instance_epoch < 1 or self.causal_epoch < 1):
            raise ValueError("invalid receipt")


@dataclass(frozen=True)
class Info(_Replica):
    instance_id: str
    boot_gen: int
    server_instance_epoch: int
    nodes: int
    recovery_ns: int
    truncated_bytes: int
    leader_hint: str = ""

    def __post_init__(self):
        super().__post_init__()
        empty = (self.role == "standby" and self.history_id and self.leader_term == self.applied_lsn == 0
                 and self.server_instance_epoch == self.nodes == 0)
        if (not self.instance_id or not isinstance(self.instance_id, str) or not isinstance(self.leader_hint, str)
                or type(self.boot_gen) is not int or self.boot_gen < (0 if empty else 1)
                or type(self.server_instance_epoch) is not int or self.server_instance_epoch < 0
                or type(self.nodes) is not int or self.nodes < 0
                or type(self.recovery_ns) is not int or self.recovery_ns < 0
                or type(self.truncated_bytes) is not int or self.truncated_bytes < 0):
            raise ValueError("invalid epoch info")


class Client:
    """Connect directly or pass a list of endpoints for primary failover.

    A list of HTTP roots or (reader, writer) pairs creates one monotone
    session. A single endpoint also permits direct reads from a standby.
    An ambiguous mutation is never replayed.
    """

    def __init__(self, url: str | list[str] = "http://127.0.0.1:8796", *, timeout: float = 10,
                 streams: _StreamPair | list[_StreamPair] | None = None):
        self._lock = threading.Lock()
        self._child = None
        self._closed = False
        self._streams = streams
        self._stream_error = None
        self._http = None
        self._peers = None
        self._attempts = 5
        if isinstance(streams, list) or isinstance(url, list):
            if isinstance(url, list) and streams is not None:
                raise ValueError("choose HTTP roots or stream pairs")
            if streams is not None:
                if not all(isinstance(pair, tuple) and len(pair) == 2 for pair in streams):
                    raise ValueError("expected (reader, writer) stream pairs")
                self._peers = [Client(streams=pair) for pair in streams]
            else:
                if not all(isinstance(root, str) for root in url):
                    raise ValueError("expected HTTP(S) roots")
                self._peers = [Client(root, timeout=timeout) for root in url]
            if not self._peers:
                raise ValueError("expected at least one endpoint")
            for peer in self._peers:
                peer._attempts = 1
            self._active = 0
            self._floor = ("", 0, 0)
        elif streams is None:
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
            for peer in self._peers or ():
                peer.close()
            if self._http:
                self._http.close()
            if self._child:
                with ExitStack() as cleanup:
                    cleanup.callback(self._wait, self._child)
                    cleanup.callback(self._child.stdout.close)
                    cleanup.callback(self._child.stdin.close)

    def _exchange(self, body: bytes, *, read: bool = False) -> bytes:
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
        for retry in range(2):
            sock = getattr(self._http, "sock", None)
            reused = isinstance(sock, socket.socket)
            if type(sock) is socket.socket:
                timeout = sock.gettimeout()
                try:
                    sock.setblocking(False)
                    sock.recv(1, socket.MSG_PEEK)
                    # An idle HTTP/1.1 client socket must have zero unread bytes
                    # before sending a request; EOF or unread data means it closed
                    # (e.g. slabd IdleTimeout) before any byte of this call left.
                    self._http.close()
                    reused = False
                except BlockingIOError:
                    sock.settimeout(timeout)
                except OSError:
                    self._http.close()
                    reused = False
            try:
                self._http.request("POST", "/rpc", body, {"Content-Type": "application/json"})
                reply = self._http.getresponse()
                break
            except (OSError, http.client.HTTPException):
                self._http.close()
                if not (read and reused and retry == 0):
                    raise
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
            for attempt in range(self._attempts):
                try:
                    result = json.loads(self._exchange(body, read=read))
                    if (not isinstance(result, dict) or type(result.get("id")) is not int
                            or result["id"] != 1 or result.get("jsonrpc") != "2.0"
                            or ("result" in result) == ("error" in result)):
                        raise ValueError("invalid JSON-RPC response")
                    if "error" in result:
                        fault = result["error"]
                        if (not isinstance(fault, dict) or type(fault.get("code")) is not int
                                or not isinstance(fault.get("message"), str)
                                or (fault["code"] == -32006 and not fault["message"])
                                or not isinstance(fault.get("leader_hint", ""), str)):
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
                    if not self._http or attempt + 1 == self._attempts or isinstance(exc, ValueError):
                        raise
                    time.sleep(.01 * 2**attempt)
        if "error" in result:
            fault = result["error"]
            if fault["code"] == -32006:
                raise NotPrimary(fault["message"], fault.get("leader_hint", ""))
            if fault["code"] == -32004:
                raise StaleObservation(fault["message"])
            if fault["code"] == -32005 and not read:
                raise UnknownOutcome(fault["message"])
            raise RPCError(fault["code"], fault["message"])
        return result["result"]

    def _request(self, method: str, **params):
        raw = self._call(method, **params)
        try:
            if method in ("epoch_info", "epoch_compact", "epoch_promote", "epoch_sync"):
                return Info(**raw)
            if method == "epoch_observe":
                observations = [Observation(**o) for o in raw]
                if (tuple(o.id for o in observations) != params["ids"]
                        or len({(o.instance_id, o.boot_gen, o._position) for o in observations}) != 1):
                    raise ValueError("incomplete or inconsistent observation batch")
                return observations
            return Receipt(**raw)
        except (TypeError, ValueError) as exc:
            if method in ("epoch_info", "epoch_observe"):
                raise ValueError(f"invalid {method} result") from exc
            raise UnknownOutcome(method) from exc

    def _advance(self, result: _Replica):
        history, term, lsn = self._floor
        if (not result.history_id or not result.leader_term or not result.applied_lsn
                or history and result.history_id != history
                or result.leader_term < term or result.applied_lsn < lsn):
            raise Behind("incompatible history or replica behind session watermark")
        if result.role != "primary":
            raise NotPrimary(leader_hint=getattr(result, "leader_hint", ""))
        self._floor = result.history_id, result.leader_term, result.applied_lsn

    def _run(self, method: str, **params):
        if self._peers is None:
            return self._request(method, **params)
        read = method in ("epoch_info", "epoch_observe")
        with self._lock:
            if self._closed:
                raise RuntimeError("client closed")
            failure = EOFError("no usable slabd streams")
            start = self._active
            for offset in range(len(self._peers)):
                index = (start + offset) % len(self._peers)
                peer = self._peers[index]
                if peer._stream_error is not None:
                    continue
                # Probe candidates before risking a mutation or consulting a
                # standby where even the requested node might not exist yet.
                try:
                    result = peer._request("epoch_info")
                    self._advance(result)
                except (OSError, EOFError, http.client.HTTPException, ValueError, RPCError, Behind) as exc:
                    failure = exc
                    continue
                self._active = index
                if method != "epoch_info":
                    if method in ("epoch_register", "epoch_link", "epoch_compact"):
                        params["expected_history"] = result.history_id
                    try:
                        result = peer._request(method, **params)
                    except NotPrimary as exc:
                        failure = exc  # the only definitive, retryable write refusal
                        continue
                    except (OSError, EOFError, http.client.HTTPException, ValueError, RPCError) as exc:
                        if not read or (isinstance(exc, RPCError) and exc.code != -32005):
                            raise
                        failure = exc
                        continue
                    try:
                        self._advance(result[0] if isinstance(result, list) else result)
                    except (Behind, NotPrimary) as exc:
                        if not read:
                            raise UnknownOutcome(method) from exc
                        failure = exc
                        continue
                return result
            raise failure

    def register(self, node: str, *parents: str) -> Receipt:
        """Install a node after its parents. An identical definition is a no-op."""
        return self._run("epoch_register", id=node, parents=parents)

    def link(self, node: str, parent: str) -> Receipt:
        return self._run("epoch_link", id=node, parent=parent)

    def observe(self, node: str) -> Observation:
        return self.batch_observe(node)[0]

    def batch_observe(self, *nodes: str) -> list[Observation]:
        """Return one consistent cut in caller order."""
        if not nodes or not all(isinstance(n, str) and n for n in nodes):
            raise ValueError("expected at least one node ID")
        return self._run("epoch_observe", ids=nodes)

    def commit_if_fresh(self, observed: Observation, value: str) -> Receipt:
        """Publish exactly once for this observation or raise StaleObservation."""
        return self._run("epoch_commit", observation=observed.to_wire(), value=value)

    def invalidate(self, node: str) -> Receipt:
        return self.invalidate_if_fresh(self.observe(node))

    def invalidate_if_fresh(self, observed: Observation) -> Receipt:
        return self._run("epoch_invalidate", observation=observed.to_wire())

    def info(self) -> Info:
        return self._run("epoch_info")

    def compact(self) -> Info:
        return self._run("epoch_compact")

    def promote(self, min_term: int) -> Info:
        """Promote this standby at the specified next term. Never auto-retry."""
        if self._peers is not None or type(min_term) is not int or min_term < 1:
            raise ValueError("promote a direct endpoint at a positive next term")
        info = self._request("epoch_promote", min_term=min_term)
        if info.role != "primary" or info.leader_term != min_term:
            raise UnknownOutcome("epoch_promote")
        return info

    def sync_replicas(self) -> Info:
        """Wait for all configured replicas of this particular primary."""
        if self._peers is not None:
            raise ValueError("sync a direct primary endpoint")
        return self._request("epoch_sync")
