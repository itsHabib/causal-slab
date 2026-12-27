"""Epistemic Working-Set Graph: Causal Belief DAG, Negative Memory, & Transitive Invalidation."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
import hashlib
import math
from threading import RLock
from typing import Mapping, Sequence

from .mipmap import ContextAtom, LODSlice, MipmapDAG
from .shared import Fact, SharedContext

HYPOTHESIS_OPEN = "OPEN"
HYPOTHESIS_CONFIRMED = "CONFIRMED"
HYPOTHESIS_FALSIFIED = "FALSIFIED"
_HYPOTHESIS_STATUSES = frozenset({HYPOTHESIS_OPEN, HYPOTHESIS_CONFIRMED, HYPOTHESIS_FALSIFIED})

CLAIM_VALID = "VALID"
CLAIM_STALE = "STALE"
_CLAIM_STATUSES = frozenset({CLAIM_VALID, CLAIM_STALE})


def _validate_nonempty_str(value: object, name: str) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _validate_rev(value: object, name: str = "rev") -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be an int >= 1")
    return value


def _validate_refs(refs: object, name: str) -> tuple[tuple[str, int], ...]:
    if not isinstance(refs, (tuple, list)):
        raise ValueError(f"{name} must be a tuple of (node_id, rev) pairs")
    clean: list[tuple[str, int]] = []
    for item in refs:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ValueError(f"{name} entries must be (node_id, rev) pairs")
        nid = _validate_nonempty_str(item[0], f"{name}.node_id")
        rev = _validate_rev(item[1], f"{name}.rev")
        clean.append((nid, rev))
    return tuple(clean)


def _utf8_tokens(text: str) -> int:
    return max(1, len(text.encode("utf-8")))


def content_hash(text: str) -> str:
    """Deterministic SHA-256 hex digest for source verification and pin hashes."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class FactNode:
    """Verified ground truth (file AST signature, live DB measurement, sensor frame)."""

    id: str
    rev: int
    lod_slices: tuple[LODSlice, ...]
    source_hash: str
    tags: frozenset[str] = frozenset()
    base_prior: float = 0.0
    topic: str = "default"
    readers: frozenset[str] = frozenset({"*"})

    def __post_init__(self) -> None:
        _validate_nonempty_str(self.id, "FactNode.id")
        _validate_rev(self.rev, "FactNode.rev")
        _validate_nonempty_str(self.source_hash, "FactNode.source_hash")
        _validate_nonempty_str(self.topic, "FactNode.topic")
        if not self.lod_slices or not all(isinstance(s, LODSlice) for s in self.lod_slices):
            raise ValueError(f"FactNode {self.id!r} must define at least one LODSlice")
        ordered = tuple(sorted(self.lod_slices, key=lambda s: s.level))
        if tuple(s.level for s in ordered) != tuple(range(len(ordered))):
            raise ValueError(f"FactNode {self.id!r} LOD levels must be contiguous 0..k-1")
        for left, right in zip(ordered, ordered[1:]):
            if right.tokens <= left.tokens:
                raise ValueError(f"FactNode {self.id!r} LOD tokens must strictly increase")
            if right.scale <= left.scale:
                raise ValueError(f"FactNode {self.id!r} LOD scale must strictly increase")
        if (
            isinstance(self.base_prior, bool)
            or not isinstance(self.base_prior, (int, float))
            or float(self.base_prior) < 0.0
            or not math.isfinite(float(self.base_prior))
        ):
            raise ValueError("FactNode.base_prior must be a finite non-negative number")
        if not isinstance(self.readers, (frozenset, set)) or not self.readers:
            raise ValueError("FactNode.readers must be a non-empty set of strings")
        clean_readers = frozenset(_validate_nonempty_str(r, "FactNode.reader") for r in self.readers)
        clean_tags = frozenset(str(t) for t in self.tags)
        object.__setattr__(self, "lod_slices", ordered)
        object.__setattr__(self, "tags", clean_tags)
        object.__setattr__(self, "readers", clean_readers)

    @property
    def summary(self) -> str:
        return self.lod_slices[0].content

    @property
    def full_content(self) -> str:
        return self.lod_slices[-1].content

    def to_context_atom(self, requires: tuple[tuple[str, int], ...] = ()) -> ContextAtom:
        return ContextAtom(
            atom_id=self.id,
            lods=self.lod_slices,
            tags=self.tags,
            base_prior=self.base_prior,
            requires=requires,
        )


@dataclass(frozen=True)
class InvariantNode:
    """Hard constraint / contract lock that can NEVER be evicted from the working set."""

    id: str
    rev: int
    predicate_desc: str
    pin_hash: str
    tokens: int = 0
    tags: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        _validate_nonempty_str(self.id, "InvariantNode.id")
        _validate_rev(self.rev, "InvariantNode.rev")
        _validate_nonempty_str(self.predicate_desc, "InvariantNode.predicate_desc")
        _validate_nonempty_str(self.pin_hash, "InvariantNode.pin_hash")
        if type(self.tokens) is not int or self.tokens < 0:
            raise ValueError("InvariantNode.tokens must be a non-negative int")
        object.__setattr__(self, "tags", frozenset(str(t) for t in self.tags))
        if self.tokens == 0:
            object.__setattr__(self, "tokens", _utf8_tokens(self.render()))

    def render(self) -> str:
        return f"INVARIANT {self.id}@r{self.rev} [pin={self.pin_hash[:12]}]: {self.predicate_desc}"


@dataclass(frozen=True)
class HypothesisNode:
    """Hypothesis tracker & Negative Memory (RuledOut Falsification Ledger)."""

    id: str
    status: str
    evidence_refs: tuple[tuple[str, int], ...] = ()
    falsifying_trace: str | None = None
    description: str = ""
    rev: int = 1
    tokens: int = 0

    def __post_init__(self) -> None:
        _validate_nonempty_str(self.id, "HypothesisNode.id")
        if self.status not in _HYPOTHESIS_STATUSES:
            raise ValueError(f"HypothesisNode.status must be one of {sorted(_HYPOTHESIS_STATUSES)}")
        _validate_rev(self.rev, "HypothesisNode.rev")
        clean_refs = _validate_refs(self.evidence_refs, "HypothesisNode.evidence_refs")
        object.__setattr__(self, "evidence_refs", clean_refs)
        if not isinstance(self.description, str):
            raise ValueError("HypothesisNode.description must be a str")
        if self.status == HYPOTHESIS_FALSIFIED:
            _validate_nonempty_str(self.falsifying_trace, "HypothesisNode.falsifying_trace")
        elif self.falsifying_trace is not None and type(self.falsifying_trace) is not str:
            raise ValueError("HypothesisNode.falsifying_trace must be a str or None")
        if type(self.tokens) is not int or self.tokens < 0:
            raise ValueError("HypothesisNode.tokens must be a non-negative int")
        if self.tokens == 0:
            object.__setattr__(self, "tokens", _utf8_tokens(self.render()))

    @property
    def is_ruled_out(self) -> bool:
        return self.status == HYPOTHESIS_FALSIFIED

    def render(self) -> str:
        refs = ",".join(f"{nid}@r{r}" for nid, r in self.evidence_refs) or "none"
        if self.status == HYPOTHESIS_FALSIFIED:
            desc = f" ({self.description})" if self.description else ""
            return f"RULED_OUT {self.id}@r{self.rev}{desc} | trace={self.falsifying_trace} | refs={refs}"
        desc = f": {self.description}" if self.description else ""
        return f"HYPOTHESIS[{self.status}] {self.id}@r{self.rev}{desc} | refs={refs}"


@dataclass(frozen=True)
class DerivedClaimNode:
    """Claim with exact upstream (node_id, rev) lineage and automatic stale transition."""

    id: str
    rev: int
    claim: str
    requires: tuple[tuple[str, int], ...]
    status: str = CLAIM_VALID
    stale_causes: tuple[tuple[str, int, int], ...] = ()
    tokens: int = 0

    def __post_init__(self) -> None:
        _validate_nonempty_str(self.id, "DerivedClaimNode.id")
        _validate_rev(self.rev, "DerivedClaimNode.rev")
        _validate_nonempty_str(self.claim, "DerivedClaimNode.claim")
        clean_reqs = _validate_refs(self.requires, "DerivedClaimNode.requires")
        if not clean_reqs:
            raise ValueError(f"DerivedClaimNode {self.id!r} must declare at least one (node_id, rev) requirement")
        if self.status not in _CLAIM_STATUSES:
            raise ValueError(f"DerivedClaimNode.status must be one of {sorted(_CLAIM_STATUSES)}")
        if not isinstance(self.stale_causes, tuple):
            raise ValueError("DerivedClaimNode.stale_causes must be a tuple")
        if type(self.tokens) is not int or self.tokens < 0:
            raise ValueError("DerivedClaimNode.tokens must be a non-negative int")
        object.__setattr__(self, "requires", clean_reqs)
        if self.tokens == 0:
            object.__setattr__(self, "tokens", _utf8_tokens(self.render()))

    @property
    def is_stale(self) -> bool:
        return self.status == CLAIM_STALE

    def render(self) -> str:
        deps = ",".join(f"{nid}@r{r}" for nid, r in self.requires)
        if self.status == CLAIM_STALE:
            causes = ",".join(f"{cid}:expected_r{er}->r{nr}" for cid, er, nr in self.stale_causes)
            return f"STALE_CLAIM {self.id}@r{self.rev} [{causes}]: {self.claim}"
        return f"CLAIM {self.id}@r{self.rev} [requires={deps}]: {self.claim}"


@dataclass(frozen=True)
class InvalidationReceipt:
    """Exact audit record of every claim invalidated by an upstream revision change."""

    changed_node_id: str
    old_rev: int | None
    new_rev: int | None
    invalidated_claim_ids: tuple[str, ...]
    invalidated_edges: tuple[tuple[str, str], ...]

    @property
    def stale_count(self) -> int:
        return len(self.invalidated_claim_ids)


class EpistemicGraph:
    """Causal Belief DAG with pinned Invariants, Negative Memory, and Transitive Invalidation."""

    def __init__(self) -> None:
        self._facts: dict[str, FactNode] = {}
        self._invariants: dict[str, InvariantNode] = {}
        self._hypotheses: dict[str, HypothesisNode] = {}
        self._claims: dict[str, DerivedClaimNode] = {}
        self._dependents: dict[str, set[str]] = {}
        self._fact_requires: dict[str, tuple[tuple[str, int], ...]] = {}
        self._lock = RLock()

    def _node_kind(self, node_id: str) -> str | None:
        if node_id in self._facts:
            return "fact"
        if node_id in self._invariants:
            return "invariant"
        if node_id in self._hypotheses:
            return "hypothesis"
        if node_id in self._claims:
            return "claim"
        return None

    def current_revision(self, node_id: str) -> int | None:
        with self._lock:
            if node_id in self._facts:
                return self._facts[node_id].rev
            if node_id in self._invariants:
                return self._invariants[node_id].rev
            if node_id in self._hypotheses:
                return self._hypotheses[node_id].rev
            if node_id in self._claims:
                return self._claims[node_id].rev
            return None

    def _propagate_invalidation(
        self,
        root_id: str,
        old_rev: int | None,
        new_rev: int | None,
    ) -> InvalidationReceipt:
        invalidated_order: list[str] = []
        invalidated_set: set[str] = set()
        invalidated_edges: list[tuple[str, str]] = []
        queue: deque[tuple[str, int | None]] = deque([(root_id, new_rev)])

        while queue:
            src_id, src_new_rev = queue.popleft()
            for claim_id in sorted(self._dependents.get(src_id, ())):
                claim = self._claims.get(claim_id)
                if claim is None:
                    continue
                causes = list(claim.stale_causes)
                triggered = False
                for dep_id, req_rev in claim.requires:
                    if dep_id != src_id:
                        continue
                    # Trigger if upstream is removed (None), revision changed, upstream claim became STALE,
                    # or upstream hypothesis was FALSIFIED.
                    upstream_claim = self._claims.get(dep_id)
                    upstream_stale = upstream_claim is not None and upstream_claim.is_stale
                    upstream_hyp = self._hypotheses.get(dep_id)
                    upstream_ruled_out = upstream_hyp is not None and upstream_hyp.is_ruled_out
                    if src_new_rev is None or req_rev != src_new_rev or upstream_stale or upstream_ruled_out:
                        observed = (
                            0
                            if src_new_rev is None
                            else (-1 if (upstream_stale or upstream_ruled_out) else src_new_rev)
                        )
                        cause = (dep_id, req_rev, observed)
                        if cause not in causes:
                            causes.append(cause)
                        triggered = True
                if triggered:
                    invalidated_edges.append((src_id, claim_id))
                    was_stale = claim.is_stale
                    updated = replace(
                        claim,
                        status=CLAIM_STALE,
                        stale_causes=tuple(causes),
                        tokens=0,
                    )
                    self._claims[claim_id] = updated
                    if claim_id not in invalidated_set:
                        invalidated_set.add(claim_id)
                        invalidated_order.append(claim_id)
                        queue.append((claim_id, updated.rev))
                    elif not was_stale:
                        queue.append((claim_id, updated.rev))

        return InvalidationReceipt(
            changed_node_id=root_id,
            old_rev=old_rev,
            new_rev=new_rev,
            invalidated_claim_ids=tuple(invalidated_order),
            invalidated_edges=tuple(invalidated_edges),
        )

    def upsert_fact(
        self,
        fact: FactNode,
        *,
        mipmap_requires: tuple[tuple[str, int], ...] = (),
    ) -> InvalidationReceipt:
        """Insert or advance a FactNode and transitively invalidate stale downstream claims."""
        if type(fact) is not FactNode:
            raise ValueError("expected a FactNode")
        with self._lock:
            kind = self._node_kind(fact.id)
            if kind is not None and kind != "fact":
                raise ValueError(f"node id {fact.id!r} already registered as {kind}")
            old = self._facts.get(fact.id)
            old_rev = old.rev if old is not None else None
            if old is not None and fact.rev <= old.rev:
                raise ValueError(
                    f"FactNode {fact.id!r} revision must strictly increase ({fact.rev} <= {old.rev})"
                )
            self._facts[fact.id] = fact
            if mipmap_requires:
                self._fact_requires[fact.id] = tuple((str(d), int(lvl)) for d, lvl in mipmap_requires)
            elif fact.id not in self._fact_requires:
                self._fact_requires[fact.id] = ()
            if old is None:
                return InvalidationReceipt(fact.id, None, fact.rev, (), ())
            return self._propagate_invalidation(fact.id, old_rev, fact.rev)

    def remove_fact(self, fact_id: str) -> InvalidationReceipt:
        """Remove a FactNode and transitively invalidate every claim depending on it."""
        with self._lock:
            old = self._facts.pop(fact_id, None)
            if old is None:
                raise KeyError(f"unknown FactNode {fact_id!r}")
            self._fact_requires.pop(fact_id, None)
            return self._propagate_invalidation(fact_id, old.rev, None)

    def pin_invariant(self, invariant: InvariantNode) -> InvalidationReceipt:
        """Pin an unevictable InvariantNode into the active working set."""
        if type(invariant) is not InvariantNode:
            raise ValueError("expected an InvariantNode")
        with self._lock:
            kind = self._node_kind(invariant.id)
            if kind is not None and kind != "invariant":
                raise ValueError(f"node id {invariant.id!r} already registered as {kind}")
            old = self._invariants.get(invariant.id)
            old_rev = old.rev if old is not None else None
            if old is not None and invariant.rev <= old.rev:
                raise ValueError(
                    f"InvariantNode {invariant.id!r} revision must strictly increase ({invariant.rev} <= {old.rev})"
                )
            self._invariants[invariant.id] = invariant
            if old is None:
                return InvalidationReceipt(invariant.id, None, invariant.rev, (), ())
            return self._propagate_invalidation(invariant.id, old_rev, invariant.rev)

    def record_hypothesis(self, hypothesis: HypothesisNode) -> HypothesisNode:
        """Record a hypothesis; refuses silently re-opening an already FALSIFIED dead end."""
        if type(hypothesis) is not HypothesisNode:
            raise ValueError("expected a HypothesisNode")
        with self._lock:
            kind = self._node_kind(hypothesis.id)
            if kind is not None and kind != "hypothesis":
                raise ValueError(f"node id {hypothesis.id!r} already registered as {kind}")
            old = self._hypotheses.get(hypothesis.id)
            if old is not None:
                if old.status == HYPOTHESIS_FALSIFIED and hypothesis.status != HYPOTHESIS_FALSIFIED:
                    raise ValueError(
                        f"Hypothesis {hypothesis.id!r} is FALSIFIED in RuledOut ledger; cannot re-open or confirm"
                    )
                if hypothesis.rev <= old.rev:
                    raise ValueError(
                        f"HypothesisNode {hypothesis.id!r} revision must strictly increase ({hypothesis.rev} <= {old.rev})"
                    )
            self._hypotheses[hypothesis.id] = hypothesis
            if old is not None and (hypothesis.rev != old.rev or hypothesis.is_ruled_out):
                self._propagate_invalidation(hypothesis.id, old.rev, hypothesis.rev)
            return hypothesis

    def falsify_hypothesis(
        self,
        hypothesis_id: str,
        falsifying_trace: str,
        *,
        evidence_refs: Sequence[tuple[str, int]] = (),
        description: str | None = None,
    ) -> HypothesisNode:
        """Record a dead end into Negative Memory (RuledOut Ledger) with its exact trace."""
        _validate_nonempty_str(falsifying_trace, "falsifying_trace")
        with self._lock:
            old = self._hypotheses.get(hypothesis_id)
            if old is None:
                kind = self._node_kind(hypothesis_id)
                if kind is not None:
                    raise ValueError(f"node id {hypothesis_id!r} already registered as {kind}")
                node = HypothesisNode(
                    id=hypothesis_id,
                    status=HYPOTHESIS_FALSIFIED,
                    evidence_refs=tuple(evidence_refs),
                    falsifying_trace=falsifying_trace,
                    description=description or "",
                    rev=1,
                )
            else:
                merged_refs = tuple(evidence_refs) if evidence_refs else old.evidence_refs
                node = HypothesisNode(
                    id=hypothesis_id,
                    status=HYPOTHESIS_FALSIFIED,
                    evidence_refs=merged_refs,
                    falsifying_trace=falsifying_trace,
                    description=old.description if description is None else description,
                    rev=old.rev + 1,
                )
            self._hypotheses[hypothesis_id] = node
            if old is not None:
                self._propagate_invalidation(hypothesis_id, old.rev, node.rev)
            return node

    def confirm_hypothesis(
        self,
        hypothesis_id: str,
        *,
        evidence_refs: Sequence[tuple[str, int]] = (),
    ) -> HypothesisNode:
        """Confirm an OPEN hypothesis against live evidence revisions."""
        with self._lock:
            old = self._hypotheses.get(hypothesis_id)
            if old is None:
                raise KeyError(f"unknown HypothesisNode {hypothesis_id!r}")
            if old.status == HYPOTHESIS_FALSIFIED:
                raise ValueError(f"Hypothesis {hypothesis_id!r} is FALSIFIED and cannot be confirmed")
            refs = tuple(evidence_refs) if evidence_refs else old.evidence_refs
            for dep_id, req_rev in refs:
                cur_rev = self.current_revision(dep_id)
                if cur_rev != req_rev:
                    raise ValueError(
                        f"evidence ref ({dep_id!r}, r{req_rev}) does not match live revision r{cur_rev}"
                    )
            node = HypothesisNode(
                id=hypothesis_id,
                status=HYPOTHESIS_CONFIRMED,
                evidence_refs=refs,
                falsifying_trace=None,
                description=old.description,
                rev=old.rev + 1,
            )
            self._hypotheses[hypothesis_id] = node
            self._propagate_invalidation(hypothesis_id, old.rev, node.rev)
            return node

    def _creates_cycle(self, claim_id: str, requires: tuple[tuple[str, int], ...]) -> bool:
        # Adding edges dep_id -> claim_id creates a cycle iff claim_id can already reach any dep_id.
        targets = {dep_id for dep_id, _ in requires}
        if claim_id in targets:
            return True
        visited: set[str] = set()
        queue: deque[str] = deque([claim_id])
        while queue:
            cur = queue.popleft()
            for nxt in self._dependents.get(cur, ()):
                if nxt in targets:
                    return True
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        return False

    def _validate_claim_dependencies(self, requires: tuple[tuple[str, int], ...]) -> None:
        for dep_id, req_rev in requires:
            cur_rev = self.current_revision(dep_id)
            if cur_rev is None:
                raise ValueError(f"missing dependency {dep_id!r}")
            if cur_rev != req_rev:
                raise ValueError(
                    f"stale dependency {dep_id!r}: requires r{req_rev}, live is r{cur_rev}"
                )
            dep_claim = self._claims.get(dep_id)
            if dep_claim is not None and dep_claim.is_stale:
                raise ValueError(f"dependency claim {dep_id!r} is currently STALE")
            dep_hyp = self._hypotheses.get(dep_id)
            if dep_hyp is not None and dep_hyp.is_ruled_out:
                raise ValueError(f"dependency hypothesis {dep_id!r} is FALSIFIED in RuledOut ledger")

    def is_claim_fresh(self, claim: DerivedClaimNode) -> bool:
        """Independently verify that a claim and all transitive dependencies are live, valid, and not ruled out."""
        with self._lock:
            live = self._claims.get(claim.id)
            if live is None or live.rev != claim.rev or live.status != CLAIM_VALID:
                return False
            visited: set[str] = {claim.id}
            queue: deque[DerivedClaimNode] = deque([live])
            while queue:
                cur = queue.popleft()
                if cur.status != CLAIM_VALID:
                    return False
                for dep_id, req_rev in cur.requires:
                    if self.current_revision(dep_id) != req_rev:
                        return False
                    dep_hyp = self._hypotheses.get(dep_id)
                    if dep_hyp is not None and dep_hyp.is_ruled_out:
                        return False
                    dep_claim = self._claims.get(dep_id)
                    if dep_claim is not None:
                        if dep_claim.status != CLAIM_VALID:
                            return False
                        if dep_id not in visited:
                            visited.add(dep_id)
                            queue.append(dep_claim)
            return True

    def _unregister_claim_edges(self, old: DerivedClaimNode) -> None:
        for dep_id, _ in old.requires:
            bucket = self._dependents.get(dep_id)
            if bucket is not None:
                bucket.discard(old.id)
                if not bucket:
                    del self._dependents[dep_id]

    def add_claim(self, claim: DerivedClaimNode) -> DerivedClaimNode:
        """Register a DerivedClaimNode pinned to exact live upstream revisions."""
        if type(claim) is not DerivedClaimNode:
            raise ValueError("expected a DerivedClaimNode")
        with self._lock:
            kind = self._node_kind(claim.id)
            if kind is not None and kind != "claim":
                raise ValueError(f"node id {claim.id!r} already registered as {kind}")
            old = self._claims.get(claim.id)
            if old is not None and claim.rev <= old.rev:
                raise ValueError(
                    f"DerivedClaimNode {claim.id!r} revision must strictly increase ({claim.rev} <= {old.rev})"
                )
            if claim.status == CLAIM_VALID:
                self._validate_claim_dependencies(claim.requires)
            if self._creates_cycle(claim.id, claim.requires):
                raise ValueError(f"DerivedClaimNode {claim.id!r} introduces a causal dependency cycle")
            if old is not None:
                self._unregister_claim_edges(old)
            self._claims[claim.id] = claim
            for dep_id, _ in claim.requires:
                self._dependents.setdefault(dep_id, set()).add(claim.id)
            if old is not None and (claim.rev != old.rev or claim.is_stale):
                self._propagate_invalidation(claim.id, old.rev, claim.rev)
            return claim

    def reverify_claim(
        self,
        claim_id: str,
        new_claim: str,
        new_requires: Sequence[tuple[str, int]],
    ) -> DerivedClaimNode:
        """Re-verify a STALE (or existing) claim against fresh upstream revisions."""
        with self._lock:
            old = self._claims.get(claim_id)
            if old is None:
                raise KeyError(f"unknown DerivedClaimNode {claim_id!r}")
            fresh = DerivedClaimNode(
                id=claim_id,
                rev=old.rev + 1,
                claim=new_claim,
                requires=tuple(new_requires),
                status=CLAIM_VALID,
                stale_causes=(),
            )
            return self.add_claim(fresh)

    def get_fact(self, fact_id: str) -> FactNode | None:
        with self._lock:
            return self._facts.get(fact_id)

    def get_invariant(self, inv_id: str) -> InvariantNode | None:
        with self._lock:
            return self._invariants.get(inv_id)

    def get_hypothesis(self, hyp_id: str) -> HypothesisNode | None:
        with self._lock:
            return self._hypotheses.get(hyp_id)

    def get_claim(self, claim_id: str) -> DerivedClaimNode | None:
        with self._lock:
            return self._claims.get(claim_id)

    def is_ruled_out(self, hypothesis_id: str) -> bool:
        with self._lock:
            hyp = self._hypotheses.get(hypothesis_id)
            return hyp is not None and hyp.status == HYPOTHESIS_FALSIFIED

    def facts(self) -> tuple[FactNode, ...]:
        with self._lock:
            return tuple(self._facts[k] for k in sorted(self._facts))

    def invariants(self) -> tuple[InvariantNode, ...]:
        with self._lock:
            return tuple(self._invariants[k] for k in sorted(self._invariants))

    def hypotheses(self) -> tuple[HypothesisNode, ...]:
        with self._lock:
            return tuple(self._hypotheses[k] for k in sorted(self._hypotheses))

    def ruled_out_ledger(self) -> tuple[HypothesisNode, ...]:
        with self._lock:
            return tuple(
                self._hypotheses[k]
                for k in sorted(self._hypotheses)
                if self._hypotheses[k].status == HYPOTHESIS_FALSIFIED
            )

    def open_hypotheses(self) -> tuple[HypothesisNode, ...]:
        with self._lock:
            return tuple(
                self._hypotheses[k]
                for k in sorted(self._hypotheses)
                if self._hypotheses[k].status == HYPOTHESIS_OPEN
            )

    def confirmed_hypotheses(self) -> tuple[HypothesisNode, ...]:
        with self._lock:
            return tuple(
                self._hypotheses[k]
                for k in sorted(self._hypotheses)
                if self._hypotheses[k].status == HYPOTHESIS_CONFIRMED
            )

    def claims(self) -> tuple[DerivedClaimNode, ...]:
        with self._lock:
            return tuple(self._claims[k] for k in sorted(self._claims))

    def valid_claims(self) -> tuple[DerivedClaimNode, ...]:
        with self._lock:
            return tuple(
                self._claims[k]
                for k in sorted(self._claims)
                if self._claims[k].status == CLAIM_VALID
            )

    def stale_claims(self) -> tuple[DerivedClaimNode, ...]:
        with self._lock:
            return tuple(
                self._claims[k]
                for k in sorted(self._claims)
                if self._claims[k].status == CLAIM_STALE
            )

    def to_mipmap_dag(self, *, tag_weights: Mapping[str, float] | None = None) -> MipmapDAG:
        """Compile all live FactNodes into a precedence-closed MipmapDAG for submodular LOD packing."""
        with self._lock:
            atoms: list[ContextAtom] = []
            for fid in sorted(self._facts):
                fact = self._facts[fid]
                reqs = tuple(
                    (dep_id, lvl)
                    for dep_id, lvl in self._fact_requires.get(fid, ())
                    if dep_id in self._facts
                )
                atoms.append(fact.to_context_atom(requires=reqs))
            return MipmapDAG(atoms, tag_weights=tag_weights)

    def sync_to_shared_context(
        self,
        shared: SharedContext,
        *,
        default_readers: frozenset[str] = frozenset({"agent"}),
    ) -> int:
        """Publish live FactNodes and VALID DerivedClaimNodes into a multi-agent SharedContext.

        Returns the resulting SharedContext revision counter.
        """
        with self._lock:
            rev_map: dict[str, int] = {}
            base_batch: list[Fact] = []
            for inv in self.invariants():
                base_batch.append(
                    Fact(
                        key=f"invariant:{inv.id}",
                        topic="invariants",
                        text=inv.render(),
                        readers=default_readers,
                        priority=100,
                    )
                )
            for fact in self.facts():
                readers = default_readers if fact.readers == frozenset({"*"}) else fact.readers
                base_batch.append(
                    Fact(
                        key=fact.id,
                        topic=fact.topic,
                        text=fact.summary,
                        readers=readers,
                        priority=50,
                    )
                )
            if not base_batch:
                return 0
            base_rev = shared.publish(base_batch)
            for inv in self.invariants():
                rev_map[inv.id] = base_rev
            for fact in self.facts():
                rev_map[fact.id] = base_rev

            # Publish VALID derived claims in topological dependency waves so SharedContext verifies lineage.
            remaining = {c.id: c for c in self.valid_claims()}
            last_rev = base_rev
            while remaining:
                wave: list[Fact] = []
                wave_ids: list[str] = []
                for cid in sorted(remaining):
                    claim = remaining[cid]
                    if all(dep_id in rev_map for dep_id, _ in claim.requires):
                        shared_reqs = tuple(
                            (
                                f"invariant:{dep_id}" if dep_id in self._invariants else dep_id,
                                rev_map[dep_id],
                            )
                            for dep_id, _ in claim.requires
                        )
                        wave.append(
                            Fact(
                                key=claim.id,
                                topic="claims",
                                text=claim.claim,
                                readers=default_readers,
                                priority=25,
                                requires=shared_reqs,
                            )
                        )
                        wave_ids.append(cid)
                if not wave:
                    break
                last_rev = shared.publish(wave)
                for cid in wave_ids:
                    rev_map[cid] = last_rev
                    del remaining[cid]
            return last_rev

    def snapshot_dict(self) -> dict[str, object]:
        """Return a deterministic JSON-serializable snapshot of the epistemic working set."""
        with self._lock:
            return {
                "invariants": [
                    {
                        "id": inv.id,
                        "rev": inv.rev,
                        "predicate_desc": inv.predicate_desc,
                        "pin_hash": inv.pin_hash,
                        "tokens": inv.tokens,
                    }
                    for inv in self.invariants()
                ],
                "facts": [
                    {
                        "id": f.id,
                        "rev": f.rev,
                        "source_hash": f.source_hash,
                        "topic": f.topic,
                        "lods": [
                            {"level": s.level, "tokens": s.tokens, "scale": s.scale, "content": s.content}
                            for s in f.lod_slices
                        ],
                    }
                    for f in self.facts()
                ],
                "hypotheses": [
                    {
                        "id": h.id,
                        "rev": h.rev,
                        "status": h.status,
                        "description": h.description,
                        "falsifying_trace": h.falsifying_trace,
                        "evidence_refs": [list(r) for r in h.evidence_refs],
                    }
                    for h in self.hypotheses()
                ],
                "claims": [
                    {
                        "id": c.id,
                        "rev": c.rev,
                        "status": c.status,
                        "claim": c.claim,
                        "requires": [list(r) for r in c.requires],
                        "stale_causes": [list(sc) for sc in c.stale_causes],
                    }
                    for c in self.claims()
                ],
            }
