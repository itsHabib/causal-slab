"""``ECS``: one thread-safe object over EpistemicGraph, PrefixStableSlab and HandoverCapsule."""

from __future__ import annotations

from dataclasses import dataclass
import functools
import json
from threading import RLock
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
from context_mmu.tokenizer import ByteTokenizer, Tokenizer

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
    ) -> None:
        if type(budget_tokens) is not int or budget_tokens < 1:
            raise ValueError("budget_tokens must be a positive int")
        self.session_id = str(session_id)
        self.budget_tokens = budget_tokens
        self.tokenizer = tokenizer if tokenizer is not None else ByteTokenizer()
        if isinstance(profile, CachePhysicsProfile):
            self.profile = profile
        elif profile == "anthropic":
            if page_size not in (None, 1):
                raise ValueError("Anthropic uses content block boundaries (omit page_size or pass page_size=1)")
            self.profile = CachePhysicsProfile("anthropic")
        else:
            self.profile = CachePhysicsProfile(profile, page_size=64 if page_size is None else page_size)
        eff_block_size = self.profile.page_size if self.profile.page_size > 1 else (page_size if page_size and page_size > 1 else 64)
        self.graph = EpistemicGraph()
        self.slab = PrefixStableSlab(profile=self.profile, tokenizer=self.tokenizer, session_id=self.session_id)
        self.compute = compute if compute is not None else ECSComputeEngine(block_size=eff_block_size, tokenizer=self.tokenizer)
        self._lock = RLock()

    # -- writes -------------------------------------------------------------------------

    def pin_invariant(self, id: str, predicate_desc: str, *, tags: Sequence[str] = ()) -> InvariantNode:
        with self._lock:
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
            self.graph.pin_invariant(node)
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
        with self._lock:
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
            receipt = self.graph.upsert_fact(fact)
            self.slab.put(id, content)
            verification = None
            if auto_verify_stale and receipt.invalidated_claim_ids:
                if self.compute.backend is None:
                    raise ValueError("auto_verify_stale needs ECSComputeEngine(backend=...)")
                verification = self.reverify_stale()
            return FactObservationResult(fact, True, receipt, verification)

    def _resolve(self, refs: Sequence[str | tuple[str, int]]) -> tuple[tuple[str, int], ...]:
        out: list[tuple[str, int]] = []
        for ref in refs:
            if isinstance(ref, str):
                rev = self.graph.current_revision(ref)
                if rev is None:
                    raise ValueError(f"unknown dependency {ref!r}")
                out.append((ref, rev))
            else:
                dep, rev = ref
                out.append((str(dep), int(rev)))
        return tuple(out)

    def derive_claim(
        self,
        id: str,
        claim: str,
        *,
        depends_on: Sequence[str | tuple[str, int]],
        confidence: float = 1.0,
    ) -> DerivedClaimNode:
        if not 0.0 <= float(confidence) <= 1.0:
            raise ValueError("confidence must be within [0, 1]")
        with self._lock:
            requires = self._resolve(depends_on)
            old = self.graph.get_claim(id)
            if old is not None:
                return self.graph.reverify_claim(id, claim, requires)
            return self.graph.add_claim(DerivedClaimNode(id=id, rev=1, claim=claim, requires=requires))

    def propose_hypothesis(self, id: str, description: str, *, evidence: Sequence[str | tuple[str, int]] = ()) -> HypothesisNode:
        with self._lock:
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
        with self._lock:
            return self.graph.confirm_hypothesis(id, evidence_refs=self._resolve(evidence))

    def rule_out(
        self,
        id: str,
        description: str = "",
        *,
        falsifying_trace: str,
        evidence: Sequence[str | tuple[str, int]] = (),
    ) -> HypothesisNode:
        with self._lock:
            return self.graph.falsify_hypothesis(
                id,
                falsifying_trace,
                evidence_refs=self._resolve(evidence),
                description=description or None,
            )

    # -- reads / compute ----------------------------------------------------------------

    def stale_cone(self) -> tuple[str, ...]:
        with self._lock:
            return stale_cone(self.graph)

    def epistemic_footer(self) -> str:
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
        with self._lock:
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
            full_token_ids = list(self.tokenizer.encode(full_prompt))
            kv = self.compute.planner.plan(full_token_ids, frozen_prefix_tokens=receipt.frozen_prefix_tokens)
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
        with self._lock:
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
                tokenizer=self.tokenizer,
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
