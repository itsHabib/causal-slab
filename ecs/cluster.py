"""KV prefix placement and fenced, read-only replicas of an ECS graph generation.

The router chooses a vLLM/SGLang worker. It does not send prompts or inspect a GPU.
Each graph snapshot has a single invalidation writer. Gossip is cumulative, so a
newer packet repairs a lost one. A reader must carry the writer's latest epoch or
receive a fence before serving reads. An isolated replica cannot infer a write.
"""

from __future__ import annotations

from bisect import bisect_left
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from http import HTTPStatus
import json
import math
import re
from threading import Lock

from context_mmu.epistemic import CLAIM_STALE, EpistemicGraph
from .native import PackedBitsetDAG


_DIGEST = re.compile("[a-f0-9]{64}")
_UINT64_MAX = (1 << 64) - 1


class PrefixAffinityRouter:
    """Consistent hash ring with a hard per-worker limit on concurrent requests.

    Pass only complete frozen L0/L1 block hashes. The last chained digest already
    commits to every earlier block. Workers should share a model, tokenizer and
    cache namespace. An empty prefix falls back to least-loaded placement.

    Set concurrent_agents to size for a known batch. Otherwise the limit grows
    with in-flight work. One router owns reservations for its workers. Use
    route(..., loads=...) for a scheduling decision from external load counters.
    Keep the first worker that accepted each recent prefix as its preferred
    destination, even if the ring's primary was full at first admission.
    """

    def __init__(
        self,
        workers: Sequence[str],
        *,
        capacity_factor: float = 1.25,
        concurrent_agents: int | None = None,
        virtual_nodes: int = 128,
    ) -> None:
        if (not isinstance(workers, Sequence) or not workers or isinstance(workers, (str, bytes))
                or any(not isinstance(w, str) or not w.strip() for w in workers)
                or len(set(workers)) != len(workers)):
            raise ValueError("workers must be distinct non-empty strings")
        if (type(capacity_factor) not in (int, float)
                or not 1 <= capacity_factor <= 2**53):
            raise ValueError("capacity_factor must be finite and at least 1")
        if concurrent_agents is not None and (type(concurrent_agents) is not int or not 1 <= concurrent_agents <= 2**63 - 1):
            raise ValueError("concurrent_agents must be a positive int64")
        if type(virtual_nodes) is not int or not 1 <= virtual_nodes <= 4096:
            raise ValueError("virtual_nodes must be between 1 and 4096")
        self._factor = capacity_factor
        self._agents = concurrent_agents
        self._lock = Lock()
        self._loads = dict.fromkeys(sorted(workers), 0)
        self._placements: OrderedDict[str, str] = OrderedDict()
        self._ring = sorted(
            (sha256(f"ecs-ring-v1\0{worker}\0{i}".encode()).digest(), worker)
            for worker in workers for i in range(virtual_nodes)
        )

    @property
    def loads(self) -> dict[str, int]:
        with self._lock:
            return self._loads.copy()

    def capacity(self, in_flight: int) -> int:
        """Maximum load at a given post-admission concurrency."""
        if type(in_flight) is not int or not 0 <= in_flight <= 2**63 - 1:
            raise ValueError("in_flight must be a non-negative int64")
        return min(2**63 - 1, math.ceil(self._factor * (self._agents or in_flight) / len(self._loads)))

    def _pick(self, prefix_hashes: Sequence[str], loads: Mapping[str, int]) -> str:
        if (not isinstance(prefix_hashes, Sequence) or isinstance(prefix_hashes, (str, bytes))
                or any(not isinstance(h, str) or not _DIGEST.fullmatch(h) for h in prefix_hashes)):
            raise ValueError("expected chained SHA-256 block hashes in lowercase hex")
        limit = self.capacity(sum(loads.values()) + 1)
        if not prefix_hashes:
            worker = min(loads, key=lambda w: (loads[w], w))
            if loads[worker] < limit:
                return worker
        else:
            key = prefix_hashes[-1]
            preferred = self._placements.get(key)
            if preferred is not None and loads[preferred] < limit:
                return preferred
            start = bisect_left(self._ring, (bytes.fromhex(key), ""))
            for offset in range(len(self._ring)):
                _, worker = self._ring[(start + offset) % len(self._ring)]
                if loads[worker] < limit:
                    return worker
        raise ValueError("all workers are at capacity")

    def route(self, prefix_hashes: Sequence[str], *, loads: Mapping[str, int] | None = None) -> str:
        """Select without reserving. Missing external counters mean idle."""
        with self._lock:
            if loads is None:
                return self._pick(prefix_hashes, self._loads)
            if not isinstance(loads, Mapping) or any(
                w not in self._loads or type(n) is not int or n < 0 for w, n in loads.items()
            ):
                raise ValueError("loads must map known workers to non-negative integers")
            return self._pick(prefix_hashes, {w: loads.get(w, 0) for w in self._loads})

    def reserve(self, prefix_hashes: Sequence[str]) -> str:
        """Select and charge one request atomically. Release it on completion."""
        with self._lock:
            worker = self._pick(prefix_hashes, self._loads)
            self._loads[worker] += 1
            if prefix_hashes:
                # Record one preference per distinct prefix, bounded by ring
                # size. Concurrent copies spilling over do not displace it.
                key = prefix_hashes[-1]
                self._placements.setdefault(key, worker)
                self._placements.move_to_end(key)
                if len(self._placements) > len(self._ring):
                    self._placements.popitem(last=False)
            return worker

    def release(self, worker: str) -> None:
        with self._lock:
            if not self._loads.get(worker):
                raise ValueError("worker has no outstanding reservation")
            self._loads[worker] -= 1


class StaleEpochError(ValueError):
    """The replica has not applied the requested epoch yet."""


class StaleClaimError(ValueError):
    """The claim was invalidated in this generation."""


def _check_epoch(value: int) -> None:
    if type(value) is not int or not 0 <= value <= _UINT64_MAX:
        raise ValueError("epoch must be an unsigned 64-bit integer")


def _valid_slab_id(value: object) -> bool:
    return (
        isinstance(value, str)
        and bool(value.strip())
        and value not in (".", "..")
        and "/" not in value
        and "\\" not in value
    )


@dataclass(frozen=True)
class InvalidationGossip:
    """Cumulative bitmap of sorted claim IDs followed by sorted fact IDs.

    Bit i is bit (i % 64) of word (i // 64), counting from the least significant
    bit. Hex words round-trip even through transports that use JSON doubles.
    """

    slab_id: str
    graph_hash: str
    epoch: int
    words: tuple[int, ...]

    def __post_init__(self) -> None:
        _check_epoch(self.epoch)
        if (not self.epoch or not _valid_slab_id(self.slab_id)
                or not isinstance(self.graph_hash, str) or not _DIGEST.fullmatch(self.graph_hash)
                or not isinstance(self.words, tuple) or not self.words
                or any(type(w) is not int or not 0 <= w <= _UINT64_MAX for w in self.words)):
            raise ValueError("invalid gossip packet")

    def to_dict(self) -> dict[str, object]:
        return {
            "slab_id": self.slab_id, "graph_hash": self.graph_hash, "epoch": self.epoch,
            "words": [f"{w:016x}" for w in self.words],
        }

    @classmethod
    def from_dict(cls, data: dict) -> InvalidationGossip:
        if (not isinstance(data, dict) or set(data) != {"slab_id", "graph_hash", "epoch", "words"}
                or not isinstance(data["words"], list)
                or any(not isinstance(w, str) or not re.fullmatch("[0-9a-f]{16}", w) for w in data["words"])):
            raise ValueError("invalid gossip encoding")
        return cls(data["slab_id"], data["graph_hash"], data["epoch"],
                   tuple(int(w, 16) for w in data["words"]))


def _graph_hash(snapshot: dict) -> str:
    """Length-prefixed UTF-8 fields, shared with the Go replica."""
    digest = sha256(b"ecs-shard-v1")

    def add(*fields: str | int) -> None:
        for field in fields:
            raw = str(field).encode("utf-8")
            digest.update(str(len(raw)).encode("ascii") + b":" + raw)

    for f in snapshot["facts"]:
        add("fact", f["id"], f["rev"], f["source_hash"])
    for inv in snapshot["invariants"]:
        add("invariant", inv["id"], inv["rev"], inv["pin_hash"])
    for h in snapshot["hypotheses"]:
        add("hypothesis", h["id"], h["rev"], h["status"], h["description"],
            h["falsifying_trace"] or "", len(h["evidence_refs"]))
        for ref in sorted(h["evidence_refs"]):
            add(*ref)
    for c in snapshot["claims"]:
        add("claim", c["id"], c["rev"], c["status"], c["claim"], len(c["requires"]))
        for ref in sorted(c["requires"]):
            add(*ref)
    return digest.hexdigest()


class ShardReplica:
    """Immutable graph snapshot with monotonic invalidations and read fences.

    Share a unique slab ID and the same graph across all replicas at startup.
    Call invalidate on the writer when a fact changes. To install new claims
    after re-verification, take a new snapshot with a fresh slab ID.
    """

    def __init__(self, slab_id: str, graph: EpistemicGraph, *, writer: bool = False) -> None:
        if not _valid_slab_id(slab_id):
            raise ValueError("slab_id must be a non-empty path segment")
        if type(writer) is not bool:
            raise ValueError("writer must be a boolean")
        snapshot = graph.snapshot_dict()
        # A repeated dependency denotes one edge. Go's DeriveClaim already
        # deduplicates these pins. Keep the first occurrence for readback.
        for claim in snapshot["claims"]:
            claim["requires"] = list(dict.fromkeys(map(tuple, claim["requires"])))
        self._slab_id = slab_id
        self._graph_hash = _graph_hash(snapshot)
        self._writer = writer
        self._lock = Lock()
        self._epoch = self._floor = 0
        self._claims = {c["id"]: c for c in snapshot["claims"]}
        self._facts = {f["id"] for f in snapshot["facts"]}
        ids = [*self._claims, *sorted(self._facts)]
        index = {node: i for i, node in enumerate(ids)}
        self._dag = PackedBitsetDAG(
            len(ids),
            ((index[dep], index[c["id"]]) for c in self._claims.values()
             for dep, _ in c["requires"] if dep in index),
            claim_indices=range(len(self._claims)), node_ids=ids,
        )
        self._initial = tuple(i for i, c in enumerate(self._claims.values()) if c["status"] == CLAIM_STALE)
        self._words = self._dag.propagate(initial_stale_indices=self._initial).stale_mask_words

    @property
    def epoch(self) -> int:
        with self._lock:
            return self._epoch

    def fence(self, epoch: int) -> None:
        """Raise the local read floor, even before the gossip payload arrives."""
        _check_epoch(epoch)
        with self._lock:
            self._floor = max(self._floor, epoch)

    def invalidate(self, fact_id: str) -> InvalidationGossip:
        with self._lock:
            if not self._writer:
                raise ValueError("only the writer may invalidate facts")
            if fact_id not in self._facts:
                raise KeyError(fact_id)
            if self._epoch < self._floor:
                raise StaleEpochError("writer behind epoch fence")
            _check_epoch(self._epoch + 1)
            i = self._dag.index_by_id[fact_id]
            mask = list(self._words)
            mask[i // 64] |= 1 << (i % 64)
            stale = self._dag.propagate([i]).stale_mask_words
            self._words = tuple(a | b for a, b in zip(mask, stale))
            self._epoch += 1
            return InvalidationGossip(self._slab_id, self._graph_hash, self._epoch, self._words)

    def apply(self, packet: InvalidationGossip) -> bool:
        """Install a trusted writer's cumulative packet. Old deliveries are harmless."""
        with self._lock:
            if (self._writer or packet.slab_id != self._slab_id or packet.graph_hash != self._graph_hash
                    or len(packet.words) != self._dag.n_words):
                raise ValueError("wrong replica, graph generation or gossip shape")
            if packet.epoch < self._epoch:
                return False
            words = packet.words
            if packet.epoch == self._epoch:
                if words != self._words:
                    raise ValueError("conflicting invalidations at the same epoch")
                return False
            n = self._dag.n_nodes
            if any(old & ~new for old, new in zip(self._words, words)):
                raise ValueError("regressive bitmap")
            roots = [i for i in range(len(self._claims), n) if words[i // 64] & (1 << (i % 64))]
            new_roots = sum(not self._words[i // 64] & (1 << (i % 64)) for i in roots)
            if not roots or new_roots > packet.epoch - self._epoch:
                raise ValueError("invalid fact count")
            expected = list(self._dag.propagate(roots, self._initial).stale_mask_words)
            for i in roots:
                expected[i // 64] |= 1 << (i % 64)
            if tuple(expected) != words:
                raise ValueError("inconsistent invalidation cone")
            self._words, self._epoch = words, packet.epoch
            return True

    def read_claim(self, claim_id: str, min_epoch: int = 0) -> dict[str, object]:
        """Return a valid claim and the applied epoch from the same critical section."""
        _check_epoch(min_epoch)
        with self._lock:
            if self._epoch < max(min_epoch, self._floor):
                raise StaleEpochError("replica behind epoch fence")
            c = self._claims[claim_id]
            i = self._dag.index_by_id[claim_id]
            if self._words[i // 64] & (1 << (i % 64)):
                raise StaleClaimError("claim invalidated")
            claim = {key: c[key] for key in ("id", "claim", "status", "rev")}
            claim["requires"] = [list(pin) for pin in c["requires"]]
            return {"slab_id": self._slab_id, "epoch": self._epoch, "claim": claim}

    def __call__(self, environ, start_response) -> list[bytes]:
        """Minimal WSGI adapter for trusted internal links. No authentication."""
        method = environ.get("REQUEST_METHOD")
        base = f"/v1/slabs/{self._slab_id}"
        status = HTTPStatus.OK
        try:
            # PEP 3333 carries URL bytes in a Latin-1 string.
            path = environ.get("PATH_INFO", "").encode("latin-1").decode("utf-8")
            if method == "GET" and path.startswith(base + "/claims/"):
                epoch = environ.get("HTTP_X_ECS_MIN_EPOCH", "0")
                if not re.fullmatch("[0-9]{1,20}", epoch):
                    raise ValueError("invalid epoch header")
                body = self.read_claim(path[len(base + "/claims/"):], int(epoch))
            elif method == "POST" and path == base + "/gossip":
                size = int(environ.get("CONTENT_LENGTH") or 0)
                if not 0 < size <= 65536:
                    raise ValueError("invalid gossip length")
                raw = environ["wsgi.input"].read(size)
                if len(raw) != size:
                    raise ValueError("truncated gossip")
                applied = self.apply(InvalidationGossip.from_dict(json.loads(raw)))
                body = {"slab_id": self._slab_id, "epoch": self.epoch, "applied": applied}
            else:
                raise KeyError(path)
        except (StaleEpochError, StaleClaimError) as exc:
            status = HTTPStatus.CONFLICT
            with self._lock:
                body = {
                    "error": "stale_epoch" if isinstance(exc, StaleEpochError) else "stale_claim",
                    "slab_id": self._slab_id, "epoch": self._epoch,
                    "required_epoch": max(self._floor, self._epoch, int(epoch)),
                }
        except KeyError:
            status, body = HTTPStatus.NOT_FOUND, {"error": "not_found"}
        except (ValueError, RecursionError):
            status, body = HTTPStatus.BAD_REQUEST, {"error": "invalid_request"}
        result = json.dumps(body, separators=(",", ":")).encode("utf-8")
        start_response(f"{status.value} {status.phrase}", [
            ("Content-Type", "application/json"), ("Content-Length", str(len(result))),
            ("Cache-Control", "no-store"),
        ])
        return [result]
