"""Local, checksummed snapshot journal shared by the three SDKs.

One transaction appends one row. Readers seek the newest row for their session.
Only immutable JSON data crosses the language boundary, never pickled objects.
"""

from __future__ import annotations

from contextlib import closing, contextmanager
from copy import copy
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from time import monotonic, sleep
from typing import TYPE_CHECKING, NamedTuple

from context_mmu.arena import PromptBlock
from context_mmu.epistemic import DerivedClaimNode, FactNode, HypothesisNode, InvariantNode, content_hash
from context_mmu.mipmap import LODSlice
from context_mmu.physics import CachePhysicsProfile, fenced
from .tokenizer import ByteTokenizer, CodeTokenizer

from .compute import build_lod_slices

if TYPE_CHECKING:
    from .sdk import ECS


class StoreConflict(ValueError):
    """Another process committed first. Refresh and re-check your inputs."""


class InvalidSnapshot(ValueError):
    """The last committed snapshot cannot be trusted. Never skip it silently."""


_SCHEMA = """CREATE TABLE IF NOT EXISTS slab_journal (
    session TEXT NOT NULL, revision INTEGER NOT NULL, snapshot TEXT NOT NULL, sha256 TEXT NOT NULL,
    PRIMARY KEY(session,revision)
) WITHOUT ROWID"""
_LATEST = "FROM slab_journal WHERE session = ? ORDER BY revision DESC LIMIT 1"


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Journal:
    """A local SQLite file. No connection survives a transaction or a fork."""

    def __init__(self, path: str | Path, session: str):
        if not str(path) or str(path) == ":memory:":
            raise ValueError("Pass a database file or use ECS() for in-memory operation")
        if not isinstance(session, str) or not session.strip() or "\0" in session:
            raise ValueError("session_id must be a non-empty string without NUL")
        self.path = str(Path(path).absolute())
        self.session = session
        self.revision = 0
        self.checksum = None
        # Never close a raw descriptor on an *existing* database: doing so
        # can release another SQLite connection's advisory locks on POSIX.
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        except FileExistsError:
            if not Path(self.path).is_file():
                raise ValueError("Expected a regular database file")
        else:
            os.close(fd)
        with self.connect() as db:
            deadline = monotonic() + 5
            while True:
                try:
                    mode = db.execute("PRAGMA journal_mode=WAL").fetchone()[0]
                    break
                except sqlite3.OperationalError as error:
                    # First opens can collide upgrading a shared lock, even
                    # with busy_timeout. Never retry a failed application write.
                    if str(error) != "database is locked" or monotonic() >= deadline:
                        raise
                    sleep(0.01)
            if mode != "wal":
                raise ValueError("This filesystem does not support SQLite WAL")
            db.execute(_SCHEMA)

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.path, timeout=5, isolation_level=None)) as db:
            db.execute("PRAGMA synchronous=FULL")
            yield db

    def _head(self, db):
        row = db.execute("SELECT revision, snapshot, sha256 " + _LATEST, (self.session,)).fetchone()
        if not row:
            return 0, None, None
        rev, raw, checksum = row
        if type(rev) is not int or rev < 1 or not isinstance(raw, str) or _digest(raw) != checksum:
            raise InvalidSnapshot("Journal checksum mismatch or invalid revision")
        if rev == self.revision and checksum != self.checksum:
            raise InvalidSnapshot("Journal revision changed in place")
        return row

    def current(self) -> bool:
        with self.connect() as db:
            return self._head(db)[0] == self.revision

    def load(self) -> dict | None:
        with self.connect() as db:
            rev, raw, checksum = self._head(db)
        if rev == 0:
            return None
        try:
            data = json.loads(raw)
            if (type(data["version"]) is not int or data["version"] != 1 or
                    data["session"] != self.session or type(data["revision"]) is not int or
                    data["revision"] != rev or rev < 1):
                raise InvalidSnapshot("Inconsistent journal header or unsupported format")
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            raise InvalidSnapshot("Invalid journal header") from exc
        self.checksum = checksum
        return data

    def append(self, mem: ECS, *, changed: bool = True, before_commit=None) -> None:
        # Encode before the write lock. Slow application work never blocks another writer.
        revision = self.revision + 1
        if changed:
            raw = json.dumps(_snapshot(mem, revision), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            checksum = _digest(raw)
        with self.connect() as db:
            if changed:
                db.execute("BEGIN IMMEDIATE")
            actual, _, _ = self._head(db)
            if actual != self.revision:
                raise StoreConflict(f"Expected journal revision {self.revision}, found {actual}. "
                                    "Refresh and check your dependencies before retrying.")
            if changed:
                write = db.execute("INSERT INTO slab_journal(session,revision,snapshot,sha256) VALUES(?,?,?,?)",
                                   (self.session, revision, raw, checksum))
                if write.rowcount != 1:
                    raise InvalidSnapshot("Expected exactly one journal append")
                if before_commit is not None:
                    before_commit(db)
                db.commit()
                self.revision, self.checksum = revision, checksum


def _codec_id(tokenizer) -> str:
    if type(tokenizer) is ByteTokenizer:
        return "byte"
    name = getattr(tokenizer, "id", None)
    if type(name) is not str or not name.strip():
        raise ValueError("A durable custom tokenizer needs a stable string id")
    return name


def _check_portable_graph(data: dict) -> None:
    """Delimiters in signed handoffs must not make a journal unreadable in Go."""
    for kind in ("facts", "invariants", "claims", "hypotheses"):
        for node in data[kind]:
            key = node["id"]
            if "@r" in key or any(c in key for c in ",[]|\r\n"):
                raise InvalidSnapshot("Reserved delimiter in durable node ID")
    if any("\n" in c["claim"] or "\r" in c["claim"] for c in data["claims"]):
        raise InvalidSnapshot("Durable claims must be single lines")
    for h in data["hypotheses"]:
        if any(c in h["description"] for c in ("\n", "\r", " | trace=")):
            raise InvalidSnapshot("Use a single-line hypothesis description and a separate trace")


def _snapshot(mem: ECS, revision: int) -> dict:
    g, s, planner = mem.graph, mem.slab, mem.compute.planner
    nodes = g.snapshot_dict()
    _check_portable_graph(nodes)
    # SDK-specific annotations follow their own revision. Packing alone
    # must not discard a different runtime's summary or confidence.
    for group in ("facts", "claims"):
        for row in nodes[group]:
            rev, extra = mem._annotations.get(row["id"], (None, None))
            if rev == row["rev"]:
                row.update(extra)
    for row in nodes["facts"]:
        f = g.get_fact(row["id"])
        row.update(content=f.full_content, tags=sorted(f.tags), base_prior=f.base_prior, readers=sorted(f.readers))
        if g._fact_requires[f.id]:
            row["mipmap_requires"] = g._fact_requires[f.id]
    for row in nodes["invariants"]:
        row["tags"] = sorted(g.get_invariant(row["id"]).tags)
    return {
        "version": 1, "session": mem.session_id, "revision": revision,
        "budget_tokens": mem.budget_tokens, "page_size": planner.block_size,
        "cache_salt": planner.cache_salt, "tokenizer": _codec_id(mem.tokenizer),
        "profile": asdict(mem.profile), **nodes,
        "runtime": {
            "sdk": "python", "l1": [asdict(b) for b in s._l1], "tail": [asdict(b) for b in s._tail],
            "live": s._live, "versions": s._versions, "staged": s._staged,
            "dead_tokens": s._dead_tokens, "history_tokens": s._tail_history_tokens,
            "tax": s._cumulative_delta_tax_pct, "turn": s._turn_index, "compactions": s._compaction_count,
            "markers": s._physics.previous_markers, "timestamp": s._physics.timestamp,
            "previous": planner._previous, "prefix": mem._prefix,
            "invalidation_ns": mem._invalidation_ns,
        },
    }


def _refs(rows):
    return tuple(tuple(r) for r in rows)


def _restore_graph(mem: ECS, data: dict) -> None:
    g = mem.graph
    seen = set()
    for group in ("facts", "invariants", "hypotheses", "claims"):
        if not isinstance(data[group], list):
            raise InvalidSnapshot("Expected a list of graph nodes")
        for node in data[group]:
            if node["id"] in seen:
                raise InvalidSnapshot("Duplicate graph node")
            seen.add(node["id"])
            field = {"facts": "summary", "claims": "confidence"}.get(group)
            if field in node:
                mem._annotations[node["id"]] = (node["rev"], {field: node[field]})
    for f in data["facts"]:
        if content_hash(f["content"]) != f["source_hash"]:
            raise InvalidSnapshot("Invalid fact digest")
        if "lods" in f:
            lods = tuple(LODSlice(**item) for item in f["lods"])
            if not lods or lods[-1].content != f["content"]:
                raise InvalidSnapshot("Fact content disagrees with its last level")
        else:
            lods = build_lod_slices(f["content"], summary=f.get("summary"), tokenizer=mem.tokenizer)
        g.upsert_fact(FactNode(f["id"], f["rev"], lods, f["source_hash"], frozenset(f.get("tags", ())),
                               f.get("base_prior", 1), f.get("topic", "default"), frozenset(f.get("readers", ["*"]))),
                      mipmap_requires=_refs(f.get("mipmap_requires", [])))
    for i in data["invariants"]:
        if content_hash(i["predicate_desc"]) != i["pin_hash"] or g.get_fact("inv:" + i["id"]):
            raise InvalidSnapshot("Invalid invariant digest or colliding fact")
        g.pin_invariant(InvariantNode(i["id"], i["rev"], i["predicate_desc"], i["pin_hash"],
                                      tags=frozenset(i.get("tags", ()))))
    for h in data["hypotheses"]:
        g.record_hypothesis(HypothesisNode(h["id"], h["status"], _refs(h["evidence_refs"]),
                                           h.get("falsifying_trace"), h["description"], h["rev"]))
    # Recreate pinned edges directly. Re-deriving them would incorrectly bless stale revisions.
    for c in data["claims"]:
        claim = DerivedClaimNode(c["id"], c["rev"], c["claim"], _refs(c["requires"]), c["status"],
                                 _refs(c.get("stale_causes", ())))
        if g.current_revision(claim.id) is not None:
            raise InvalidSnapshot("Duplicate graph node")
        g._claims[claim.id] = claim
        for parent, _ in claim.requires:
            g._dependents.setdefault(parent, set()).add(claim.id)
    # Linear-time cycle check and direct pin validation imply transitive freshness.
    from graphlib import TopologicalSorter
    order = TopologicalSorter()
    for c in g.claims():
        order.add(c.id, *(dep for dep, _ in c.requires))
        if any(rev > (g.current_revision(dep) or 0) for dep, rev in c.requires):
            raise InvalidSnapshot("Missing or future dependency")
        if not c.is_stale:
            g._validate_claim_dependencies(c.requires)
    order.prepare()


def _restore_runtime(mem: ECS, rt: dict) -> None:
    s, planner = mem.slab, mem.compute.planner
    if not isinstance(rt["sdk"], str) or not rt["sdk"]:
        raise InvalidSnapshot("Missing runtime identifier")
    if rt["sdk"] != "python":
        # Renderers differ. Carry exact graph pins across SDKs, never another
        # SDK's estimate of what this renderer has cached.
        for node in (*mem.graph.invariants(), *mem.graph.facts()):
            key, value = (("inv:" + node.id, node.render()) if isinstance(node, InvariantNode)
                          else (node.id, node.full_content))
            s._versions[key] = node.rev - 1
            s.put(key, value)
        return
    s._l1 = [PromptBlock(**b) for b in rt["l1"]]
    s._tail = [PromptBlock(**b) for b in rt["tail"]]
    s._live = {k: tuple(v) for k, v in rt["live"].items()}
    s._versions = rt["versions"]
    s._staged = list(_refs(rt["staged"]))
    s._dead_tokens, s._tail_history_tokens = rt["dead_tokens"], rt["history_tokens"]
    s._cumulative_delta_tax_pct = rt["tax"]
    s._turn_index, s._compaction_count = rt["turn"], rt["compactions"]
    s._physics.previous_markers, s._physics.timestamp = _refs(rt["markers"]), rt["timestamp"]
    if s._turn_index:
        prior = "".join(fenced(b.content) for b in (*s._l0, *s._l1, *s._tail))
        s._physics.previous = tuple(mem.tokenizer.encode(prior))
    planner._previous = tuple(rt["previous"])
    if any(not isinstance(h, str) or len(h) != 64 or len(bytes.fromhex(h)) != 32 for h in planner._previous):
        raise InvalidSnapshot("Invalid KV digest")
    planner._previous_packed = "".join(planner._previous).encode("ascii")
    mem._prefix = tuple(rt["prefix"]) if rt["prefix"] is not None else None
    if mem._prefix is not None and mem._prefix != planner._previous[:len(mem._prefix)]:
        raise InvalidSnapshot("Invalid frozen prefix")


def open_slab(cls, path, *, session_id="root", budget_tokens=None, page_size=None, profile=None,
              tokenizer=None, cache_salt=None):
    store = Journal(path, session_id)
    data = store.load()
    if data:
        for name, arg in (("budget_tokens", budget_tokens), ("page_size", page_size), ("cache_salt", cache_salt)):
            if arg is not None and data.get(name) != arg:
                raise ValueError(f"Cannot change {name} for an existing session")
        try:
            page_size = data["page_size"]
            if (type(page_size) is not int or not 1 <= page_size <= 65536 or
                    type(data["budget_tokens"]) is not int or data["budget_tokens"] < 1 or
                    not isinstance(data["cache_salt"], str) or not isinstance(data["tokenizer"], str)):
                raise InvalidSnapshot("Invalid planner options")
            saved_profile = (CachePhysicsProfile(**data["profile"]) if "profile" in data else
                             CachePhysicsProfile("vllm_paged", page_size=page_size if page_size in (1, 16, 64, 128) else 64))
        except (TypeError, KeyError, ValueError) as exc:
            raise InvalidSnapshot("Invalid journal configuration") from exc
        if profile is not None and profile not in (saved_profile, saved_profile.provider):
            raise ValueError("Cannot change profile for an existing session")
        profile = saved_profile
        budget_tokens, cache_salt = data["budget_tokens"], data["cache_salt"]
        if tokenizer is None:
            tokenizer = {"byte": ByteTokenizer, "code-v1": CodeTokenizer}.get(data["tokenizer"], lambda: None)()
        if tokenizer is None or _codec_id(tokenizer) != data["tokenizer"]:
            raise ValueError("Tokenizer mismatch. Pass the original tokenizer with its stable id.")
    mem = cls(session_id=session_id, page_size=page_size, budget_tokens=8192 if budget_tokens is None else budget_tokens,
              profile=profile or "vllm_paged", tokenizer=tokenizer, cache_salt=cache_salt or "")
    _codec_id(mem.tokenizer)
    mem._store = store
    if data:
        try:
            _check_portable_graph(data)
            _restore_graph(mem, data)
            _restore_runtime(mem, data["runtime"])
        except (KeyError, ValueError, TypeError, IndexError, AttributeError) as exc:
            raise InvalidSnapshot(f"Invalid state in journal revision {data['revision']}") from exc
        store.revision = data["revision"]
    return mem


class _Checkpoint(NamedTuple):
    graph: tuple
    slab: tuple
    planner: object
    prefix: tuple | None
    turn: int
    annotations: dict


def checkpoint(mem: ECS) -> _Checkpoint:
    """Copy mutable containers, sharing all immutable nodes and prompt blocks."""
    g, s = mem.graph, mem.slab
    graph = (g._facts.copy(), g._invariants.copy(), g._hypotheses.copy(), g._claims.copy(),
             {k: v.copy() for k, v in g._dependents.items()}, g._fact_requires.copy())
    slab = (s._l1.copy(), s._tail.copy(), s._live.copy(), s._versions.copy(), s._staged.copy(),
            s._dead_tokens, s._tail_history_tokens, s._cumulative_delta_tax_pct, s._turn_index,
            s._compaction_count, copy(s._physics), s.page_align_frozen)
    return _Checkpoint(graph, slab, copy(mem.compute.planner), mem._prefix, s._turn_index, mem._annotations.copy())


def rollback(mem: ECS, state: _Checkpoint) -> None:
    g, s = mem.graph, mem.slab
    graph, slab, mem.compute.planner, mem._prefix, _, mem._annotations = state
    g._facts, g._invariants, g._hypotheses, g._claims, g._dependents, g._fact_requires = graph
    (s._l1, s._tail, s._live, s._versions, s._staged, s._dead_tokens, s._tail_history_tokens,
     s._cumulative_delta_tax_pct, s._turn_index, s._compaction_count, s._physics, s.page_align_frozen) = slab


def modified(mem: ECS, state: _Checkpoint) -> bool:
    graph, slab, planner, prefix, turn, _ = state
    g = mem.graph
    return (turn != mem.slab._turn_index or planner._previous != mem.compute.planner._previous
            or prefix != mem._prefix or graph[:4] != (g._facts, g._invariants, g._hypotheses, g._claims))
