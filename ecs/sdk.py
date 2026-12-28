"""``ECS``: one thread-safe object over EpistemicGraph, PrefixStableSlab and HandoverCapsule."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import asyncio
import functools
import json
from threading import RLock
from time import perf_counter_ns
from typing import Callable, Sequence

from context_mmu.epistemic import (
    HYPOTHESIS_OPEN,
    DerivedClaimNode,
    EpistemicGraph,
    FactNode,
    HypothesisNode,
    InvalidationReceipt,
    InvariantNode,
    content_hash,
)
from context_mmu.handover import HandoverCapsule, NextFalsifiableProbe, compile_handover_capsule
from context_mmu.physics import CachePhysicsProfile, fenced
from context_mmu.prefix_slab import PrefixStableSlab, SlabTurnReceipt
from .tokenizer import ByteTokenizer, CodeTokenizer, Tokenizer, checked_token_ids, stable_prefix_tokens

from . import persistence
from .compute import (
    ComputeVerificationReceipt,
    ECSComputeEngine,
    KVBlockPlan,
    build_lod_slices,
    stale_cone,
)


@dataclass(frozen=True)
class FactObservationResult:
    fact: FactNode
    changed: bool
    receipt: InvalidationReceipt
    verification: ComputeVerificationReceipt | None = None

    @property
    def rev(self) -> int:
        return self.fact.rev


@dataclass(frozen=True)
class ECSTurnBundle:
    """Everything a provider adapter needs for one turn, in prefix-stable order."""

    session_id: str
    turn_index: int
    l0_text: str
    l1_text: str
    delta_text: str
    epistemic_footer: str
    query: str
    slab: SlabTurnReceipt
    kv: KVBlockPlan
    valid_claim_ids: tuple[str, ...]
    stale_claim_ids: tuple[str, ...]
    ruled_out_ids: tuple[str, ...]

    @property
    def frozen_prefix(self) -> str:
        return self.l0_text + self.l1_text

    @property
    def prompt(self) -> str:
        parts = [self.l0_text + self.l1_text + self.delta_text]
        if self.epistemic_footer:
            parts.append(self.epistemic_footer)
        if self.query:
            parts.append(f"[QUERY]\n{self.query}")
        return "\n".join(p for p in parts if p)

    def to_dict(self) -> dict[str, object]:
        return {
            "session_id": self.session_id,
            "turn_index": self.turn_index,
            "prompt_tokens": self.slab.prompt_tokens,
            "cached_tokens": self.slab.cached_tokens,
            "prefix_reuse_pct": self.slab.prefix_reuse_pct,
            "compacted": self.slab.compacted,
            "kv": self.kv.to_dict(),
            "valid_claim_ids": list(self.valid_claim_ids),
            "stale_claim_ids": list(self.stale_claim_ids),
            "ruled_out_ids": list(self.ruled_out_ids),
        }


class ECS:
    """Epistemic Causal Slab: versioned facts, causal claims, negative memory and a KV-stable prompt."""

    def __init__(
        self,
        session_id: str = "root",
        *,
        budget_tokens: int = 8192,
        page_size: int | None = None,
        profile: str | CachePhysicsProfile = "vllm_paged",
        tokenizer: Tokenizer | None = None,
        compute: ECSComputeEngine | None = None,
        cache_salt: str = "",
    ) -> None:
        if type(budget_tokens) is not int or budget_tokens < 1:
            raise ValueError("budget_tokens must be a positive int")
        self.session_id = str(session_id)
        self.budget_tokens = budget_tokens
        self.tokenizer = tokenizer if tokenizer is not None else (
            compute.planner.tokenizer if compute is not None else CodeTokenizer())
        if isinstance(profile, CachePhysicsProfile):
            self.profile = profile
        elif profile == "anthropic":
            if page_size not in (None, 1):
                raise ValueError("Anthropic uses content block boundaries (omit page_size or pass page_size=1)")
            self.profile = CachePhysicsProfile("anthropic")
        else:
            # The provider simulator accepts only its discrete page sizes.
            # The local block planner also accepts custom sizes from other SDKs.
            self.profile = CachePhysicsProfile(profile, page_size=page_size if page_size in (1, 16, 64, 128) else 64)
        eff_block_size = self.profile.page_size if self.profile.page_size > 1 else 64
        if page_size is not None and (self.profile.provider != "anthropic" or page_size != 1):
            eff_block_size = page_size
        self.graph = EpistemicGraph()
        self.slab = PrefixStableSlab(profile=self.profile, tokenizer=self.tokenizer, session_id=self.session_id)
        if compute is not None and cache_salt and compute.planner.cache_salt != cache_salt:
            raise ValueError("cache_salt disagrees with compute planner")
        self.compute = compute if compute is not None else ECSComputeEngine(
            block_size=eff_block_size, tokenizer=self.tokenizer, cache_salt=cache_salt)
        self._lock = RLock()
        self._store: persistence.Journal | None = None
        self._prefix: tuple[str, ...] | None = None
        self._annotations = {}
        # Per-transaction only. Never include an old sample in a later revision.
        self._invalidation_ns: dict[str, int] = {}
        self._in_tx = False
        self._transaction_task = None
        self._closed = False

    @classmethod
    def open(cls, path, *, session_id="root", budget_tokens=None, page_size=None,
             profile=None, tokenizer=None, cache_salt=None) -> "ECS":
        """Open a named session in a local SQLite WAL. Each successful write commits."""
        return persistence.open_slab(cls, path, session_id=session_id, budget_tokens=budget_tokens,
                                     page_size=page_size, profile=profile, tokenizer=tokenizer,
                                     cache_salt=cache_salt)

    @property
    def store_revision(self) -> int:
        return self._store.revision if self._store else 0

    @property
    def store_path(self) -> str | None:
        return self._store.path if self._store else None

    def refresh(self) -> int:
        """Adopt the latest committed graph, including its pins and prior KV plan."""
        with self._lock:
            if self._closed or self._in_tx:
                raise RuntimeError("Cannot refresh a closed slab or an active transaction")
            if self._store and not self._store.current():
                other = type(self).open(self._store.path, session_id=self.session_id, tokenizer=self.tokenizer)
                if other.store_revision < self.store_revision:
                    other.close()
                    raise persistence.InvalidSnapshot("Journal moved backwards")
                self.compute.mipmap.close()
                self.graph, self.slab, self.compute = other.graph, other.slab, other.compute
                self._store, self._prefix = other._store, other._prefix
                self._annotations = other._annotations
                self.profile, self.budget_tokens = other.profile, other.budget_tokens
            return self.store_revision

    def close(self) -> None:
        with self._lock:
            if self._in_tx:
                raise RuntimeError("Cannot close a slab during a transaction")
            self.compute.mipmap.close()
            self._closed = True

    def __enter__(self) -> "ECS":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _check_task(self):
        # An RLock excludes other threads but cannot distinguish coroutines
        # sharing one thread. Never enlist an unrelated task in an open batch.
        try:
            task = asyncio.current_task()
        except RuntimeError:  # No running event loop in this thread.
            task = None
        if self._in_tx and self._transaction_task is not task:
            raise RuntimeError("Another task owns this transaction. Use a separate ECS.open handle.")
        return task

    @contextmanager
    def transaction(self):
        """Group SDK calls into one atomic commit. Roll back memory on failure too."""
        with self._lock:
            if self._closed:
                raise RuntimeError("Slab is closed")
            task = self._check_task()
            saved = persistence.checkpoint(self)
            nested, self._in_tx = self._in_tx, True
            outer_timings, self._invalidation_ns = self._invalidation_ns, {}
            self._transaction_task = task
            try:
                yield self
                if not nested and self._store:
                    self._store.append(self, changed=persistence.modified(self, saved))
                if nested:
                    outer_timings.update(self._invalidation_ns)
            except BaseException:
                persistence.rollback(self, saved)
                raise
            finally:
                self._invalidation_ns = outer_timings
                self._in_tx = nested
                if not nested:
                    self._transaction_task = None

    @contextmanager
    def _write(self):
        with self._lock:
            if self._closed:
                raise RuntimeError("Slab is closed")
            if self._in_tx:
                self._check_task()
            if self._in_tx or not self._store:
                yield
            else:
                with self.transaction():
                    yield

    # -- writes -------------------------------------------------------------------------

    def pin_invariant(self, id: str, predicate_desc: str, *, tags: Sequence[str] = ()) -> InvariantNode:
        with self._write():
            if self.graph.get_fact(f"inv:{id}") is not None:
                raise ValueError("Invariant would shadow a fact in the prompt")
            old = self.graph.get_invariant(id)
            if old is not None and old.predicate_desc == predicate_desc:
                return old
            node = InvariantNode(
                id=id,
                rev=(old.rev + 1) if old else 1,
                predicate_desc=predicate_desc,
                pin_hash=content_hash(predicate_desc),
                tags=frozenset(tags),
            )
            measure = old is not None and self._store is not None
            if measure:
                start = perf_counter_ns()
            self.graph.pin_invariant(node)
            if measure:
                self._invalidation_ns[id] = perf_counter_ns() - start
            self.slab.put(f"inv:{id}", node.render())
            return node

    def observe_fact(
        self,
        id: str,
        content: str,
        *,
        summary: str | None = None,
        contract_slice: str | None = None,
        tags: Sequence[str] = (),
        base_prior: float = 1.0,
        auto_verify_stale: bool = False,
    ) -> FactObservationResult:
        with self._write():
            if id.startswith("inv:") and self.graph.get_invariant(id[4:]) is not None:
                raise ValueError("Fact would shadow an invariant in the prompt")
            old = self.graph.get_fact(id)
            digest = content_hash(content)
            if old is not None and old.source_hash == digest:
                return FactObservationResult(old, False, InvalidationReceipt(id, old.rev, old.rev, (), ()))
            fact = FactNode(
                id=id,
                rev=(old.rev + 1) if old else 1,
                lod_slices=build_lod_slices(content, summary=summary, contract_slice=contract_slice, tokenizer=self.tokenizer),
                source_hash=digest,
                tags=frozenset(tags),
                base_prior=base_prior,
            )
            measure = old is not None and self._store is not None
            if measure:
                start = perf_counter_ns()
            receipt = self.graph.upsert_fact(fact)
            if measure:
                self._invalidation_ns[id] = perf_counter_ns() - start
            if summary is not None:
                self._annotations[id] = (fact.rev, {"summary": summary})
            self.slab.put(id, content)
            verification = None
            if auto_verify_stale and receipt.invalidated_claim_ids:
                if self.compute.backend is None:
                    raise ValueError("auto_verify_stale needs ECSComputeEngine(backend=...)")
                verification = self.reverify_stale()
            return FactObservationResult(fact, True, receipt, verification)

    def _resolve(self, refs: Sequence[str | tuple[str, int]]) -> tuple[tuple[str, int], ...]:
        pins: dict[str, int] = {}
        if isinstance(refs, (str, bytes)):
            raise ValueError("Expected a list of dependencies")
        for ref in refs:
            if isinstance(ref, str):
                dep = ref
                rev = self.graph.current_revision(dep)
                if rev is None:
                    raise ValueError(f"unknown dependency {dep!r}")
            elif isinstance(ref, (list, tuple)) and len(ref) == 2:
                dep, rev = ref
                if not isinstance(dep, str) or type(rev) is not int or rev < 1:
                    raise ValueError("Expected a node ID and positive integer revision")
            else:
                raise ValueError("Expected a node ID or an (ID, revision) pair")
            if pins.setdefault(dep, rev) != rev:
                raise ValueError("Conflicting revisions for the same dependency")
        return tuple(pins.items())

    def derive_claim(
        self,
        id: str,
        claim: str,
        *,
        depends_on: Sequence[str | tuple[str, int]] | None = None,
        confidence: float = 1.0,
    ) -> DerivedClaimNode:
        """Omit depends_on to resolve names from a prior Autograph scan."""
        if not 0.0 <= float(confidence) <= 1.0:
            raise ValueError("confidence must be within [0, 1]")
        if depends_on is None:
            from .autograph import derive_auto_claim
            return derive_auto_claim(self, id, claim, confidence=confidence)
        with self._write():
            requires = self._resolve(depends_on)
            old = self.graph.get_claim(id)
            if old is not None:
                node = self.graph.reverify_claim(id, claim, requires)
            else:
                node = self.graph.add_claim(DerivedClaimNode(id=id, rev=1, claim=claim, requires=requires))
            self._annotations[id] = (node.rev, {"confidence": float(confidence)})
            return node

    def propose_hypothesis(self, id: str, description: str, *, evidence: Sequence[str | tuple[str, int]] = ()) -> HypothesisNode:
        with self._write():
            old = self.graph.get_hypothesis(id)
            node = HypothesisNode(
                id=id,
                status=HYPOTHESIS_OPEN,
                evidence_refs=self._resolve(evidence),
                description=description,
                rev=(old.rev + 1) if old else 1,
            )
            return self.graph.record_hypothesis(node)

    def confirm_hypothesis(self, id: str, *, evidence: Sequence[str | tuple[str, int]] = ()) -> HypothesisNode:
        with self._write():
            return self.graph.confirm_hypothesis(id, evidence_refs=self._resolve(evidence))

    def rule_out(
        self,
        id: str,
        description: str = "",
        *,
        falsifying_trace: str,
        evidence: Sequence[str | tuple[str, int]] = (),
    ) -> HypothesisNode:
        with self._write():
            return self.graph.falsify_hypothesis(
                id,
                falsifying_trace,
                evidence_refs=self._resolve(evidence),
                description=description or None,
            )

    def sync_files(self, files, *, snapshot=False, symbols=None, auto_symbols=False) -> dict:
        """Observe a file map. Omitted paths are unchanged unless snapshot=True."""
        from .repo_bridge import sync_files
        return sync_files(self, files, snapshot=snapshot, symbols=symbols, auto_symbols=auto_symbols)

    def autograph_sync(self, repo_root=".", *, rebuild=False) -> dict:
        """Link declarations, callers, tests and static claims in one source snapshot."""
        from .autograph import autograph_sync
        return autograph_sync(self, repo_root, rebuild=rebuild)

    def sync_repo(self, root, *, symbols=None, auto_symbols=False, paths=None) -> dict:
        """Scan tracked working files once. Optional paths select literal files and directories."""
        from .repo_bridge import sync_repo
        return sync_repo(self, root, symbols=symbols, auto_symbols=auto_symbols, paths=paths)

    def record_test(self, name: str, *, passed: bool, trace: str = "", hypothesis_id: str = "",
                    description: str = "", invariants=None) -> dict:
        """Record a result. An explicit hypothesis identifies what this failure disproved."""
        from .repo_bridge import record_test
        return record_test(self, name, passed=passed, trace=trace, hypothesis_id=hypothesis_id,
                           description=description, invariants=invariants)

    # -- reads / compute ----------------------------------------------------------------

    def stale_cone(self) -> tuple[str, ...]:
        with self._lock:
            self._check_task()
            return stale_cone(self.graph)

    def epistemic_footer(self) -> str:
        with self._lock:
            self._check_task()
            return self._footer()

    def _footer(self) -> str:
        lines: list[str] = []
        valid = self.graph.valid_claims()
        fresh = [c for c in valid if self.graph.is_claim_fresh(c)]
        if fresh:
            lines.append("[VALID_CLAIMS]")
            lines += [c.render() for c in fresh]
        ruled = self.graph.ruled_out_ledger()
        if ruled:
            lines.append("[RULED_OUT — do not retry]")
            lines += [h.render() for h in ruled]
        stale = [c.id for c in self.graph.claims() if not self.graph.is_claim_fresh(c)]
        if stale:
            lines.append("[STALE — re-verify before use] " + ", ".join(sorted(stale)))
        return "\n".join(lines)

    def step_prompt(self, *, query: str = "", include_epistemic_footer: bool = True) -> ECSTurnBundle:
        with self._write():
            receipt = self.slab.commit_turn()
            l0 = "".join(fenced(b.content) for b in self.slab._l0)
            l1 = "".join(fenced(b.content) for b in self.slab._l1)
            prompt = receipt.rendered_prompt
            if not prompt.startswith(l0 + l1):
                raise ValueError("slab layout does not start with its frozen L0/L1 segments")
            delta = prompt[len(l0) + len(l1):]
            footer = self.epistemic_footer() if include_epistemic_footer else ""
            parts = [l0 + l1 + delta]
            if footer:
                parts.append(footer)
            if query:
                parts.append(f"[QUERY]\n{query}")
            full_prompt = "\n".join(p for p in parts if p)
            full_token_ids = checked_token_ids(self.tokenizer.encode(full_prompt))
            frozen = stable_prefix_tokens(self.tokenizer, l0 + l1, full_token_ids)
            kv = self.compute.planner.plan(full_token_ids, frozen_prefix_tokens=frozen)
            self._prefix = kv.block_hashes[:frozen // kv.block_size]
            claims = self.graph.claims()
            fresh = tuple(c.id for c in claims if self.graph.is_claim_fresh(c))
            fresh_set = set(fresh)
            stale = tuple(c.id for c in claims if c.id not in fresh_set)
            return ECSTurnBundle(
                session_id=self.session_id,
                turn_index=receipt.turn_index,
                l0_text=l0,
                l1_text=l1,
                delta_text=delta,
                epistemic_footer=footer,
                query=query,
                slab=receipt,
                kv=kv,
                valid_claim_ids=fresh,
                stale_claim_ids=stale,
                ruled_out_ids=tuple(h.id for h in self.graph.ruled_out_ledger()),
            )

    def reverify_stale(self, *, verifier_fn: Callable | None = None) -> ComputeVerificationReceipt:
        with self._write():
            return self.compute.verifier(verifier_fn).verify(self.graph)

    def handover(
        self,
        *,
        budget_tokens: int | None = None,
        next_action: str | None = None,
        expected_signal: str = "passes check",
        falsifies_if: str = "fails check",
        target_hypothesis_id: str | None = None,
    ) -> HandoverCapsule:
        with self._lock:
            self._check_task()
            probe = None
            if next_action:
                probe = NextFalsifiableProbe(
                    probe_id=f"probe:{self.session_id}",
                    action=next_action,
                    expected_signal=expected_signal,
                    falsifies_if=falsifies_if,
                    target_hypothesis_id=target_hypothesis_id,
                )
            return compile_handover_capsule(
                self.graph,
                budget_tokens=budget_tokens or self.budget_tokens,
                next_probe=probe,
                tokenizer=ByteTokenizer(),  # Capsule signatures use the original wire byte budget.
                capsule_id=f"ecs:{self.session_id}",
            )


def tool(mem: ECS, *, fact_id: str | Callable[..., str], summary: str | None = None) -> Callable:
    """Decorator: record each call's (deterministic) output as a versioned FactNode."""

    def wrap(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def inner(*args, **kwargs):
            out = fn(*args, **kwargs)
            text = out if isinstance(out, str) else json.dumps(out, sort_keys=True, default=str)
            fid = fact_id(*args, **kwargs) if callable(fact_id) else fact_id
            mem.observe_fact(fid, text or "(empty output)", summary=summary)
            return out

        return inner

    return wrap
