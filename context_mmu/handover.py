"""Cross-Agent HandoverCapsule: Deterministic Token-Budgeted Epistemic Compilation."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Mapping, Sequence

from .epistemic import (
    CLAIM_VALID,
    HYPOTHESIS_FALSIFIED,
    DerivedClaimNode,
    EpistemicGraph,
    FactNode,
    HypothesisNode,
    InvariantNode,
)
from .mipmap import LODSlice, MipmapDAG, PackedSlice
from .tokenizer import ByteTokenizer, Tokenizer


@dataclass(frozen=True)
class NextFalsifiableProbe:
    """Single actionable, falsifiable next step passed to the receiving agent."""

    probe_id: str
    action: str
    expected_signal: str
    falsifies_if: str
    target_hypothesis_id: str | None = None

    def __post_init__(self) -> None:
        for name in ("probe_id", "action", "expected_signal", "falsifies_if"):
            val = getattr(self, name)
            if type(val) is not str or not val.strip():
                raise ValueError(f"NextFalsifiableProbe.{name} must be a non-empty string")
        if self.target_hypothesis_id is not None and (
            type(self.target_hypothesis_id) is not str or not self.target_hypothesis_id.strip()
        ):
            raise ValueError("NextFalsifiableProbe.target_hypothesis_id must be a non-empty string or None")

    def render(self) -> str:
        target = f" target={self.target_hypothesis_id}" if self.target_hypothesis_id else ""
        return (
            f"PROBE {self.probe_id}{target} | action={self.action} | "
            f"expect={self.expected_signal} | falsifies_if={self.falsifies_if}"
        )


@dataclass(frozen=True)
class HandoverCapsule:
    """Deterministic, token-budgeted cross-agent state capsule.

    Guarantees:
      - 100% of InvariantNodes preserved (never evicted regardless of budget).
      - 100% of FALSIFIED HypothesisNodes preserved (Negative Memory / RuledOut Ledger).
      - 0 STALE DerivedClaimNodes emitted as valid (flagged explicitly in stale_invalidated_ids).
      - Live FactNodes packed via submodular MipmapDAG LOD optimization within remaining budget.
      - total_tokens <= budget_tokens strictly enforced via exact tokenizer measurement.
    """

    capsule_id: str
    budget_tokens: int
    total_tokens: int
    invariants: tuple[InvariantNode, ...]
    ruled_out: tuple[HypothesisNode, ...]
    live_facts: tuple[PackedSlice, ...]
    fact_revisions: tuple[tuple[str, int], ...]
    valid_claims: tuple[DerivedClaimNode, ...]
    stale_invalidated_ids: tuple[str, ...]
    next_probe: NextFalsifiableProbe | None
    rendered_prompt: str
    capsule_hash: str
    diagnostics: dict[str, object]

    def to_prompt(self) -> str:
        return self.rendered_prompt

    def to_dict(self) -> dict[str, object]:
        return {
            "capsule_id": self.capsule_id,
            "capsule_hash": self.capsule_hash,
            "budget_tokens": self.budget_tokens,
            "total_tokens": self.total_tokens,
            "invariants": [
                {
                    "id": inv.id,
                    "rev": inv.rev,
                    "predicate_desc": inv.predicate_desc,
                    "pin_hash": inv.pin_hash,
                }
                for inv in self.invariants
            ],
            "ruled_out": [
                {
                    "id": h.id,
                    "rev": h.rev,
                    "description": h.description,
                    "falsifying_trace": h.falsifying_trace,
                    "evidence_refs": [list(r) for r in h.evidence_refs],
                }
                for h in self.ruled_out
            ],
            "live_facts": [
                {
                    "atom_id": sl.atom_id,
                    "level": sl.level,
                    "tokens": sl.tokens,
                    "content": sl.content,
                    "pulled_as_prerequisite": sl.pulled_as_prerequisite,
                }
                for sl in self.live_facts
            ],
            "fact_revisions": [list(pair) for pair in self.fact_revisions],
            "valid_claims": [
                {
                    "id": c.id,
                    "rev": c.rev,
                    "claim": c.claim,
                    "requires": [list(r) for r in c.requires],
                }
                for c in self.valid_claims
            ],
            "stale_invalidated_ids": list(self.stale_invalidated_ids),
            "next_probe": (
                None
                if self.next_probe is None
                else {
                    "probe_id": self.next_probe.probe_id,
                    "target_hypothesis_id": self.next_probe.target_hypothesis_id,
                    "action": self.next_probe.action,
                    "expected_signal": self.next_probe.expected_signal,
                    "falsifies_if": self.next_probe.falsifies_if,
                }
            ),
            "diagnostics": dict(self.diagnostics),
        }

    def verify_against(self, graph: EpistemicGraph) -> bool:
        """Verify all hard capsule preservation invariants against the source EpistemicGraph."""
        if self.total_tokens > self.budget_tokens:
            return False
        inv_ids = {inv.id: inv.rev for inv in self.invariants}
        for expected_inv in graph.invariants():
            if inv_ids.get(expected_inv.id) != expected_inv.rev:
                return False
        ruled_ids = {h.id: h.falsifying_trace for h in self.ruled_out}
        for expected_h in graph.ruled_out_ledger():
            if ruled_ids.get(expected_h.id) != expected_h.falsifying_trace:
                return False
        stale_ids = {c.id for c in graph.claims() if not graph.is_claim_fresh(c)}
        for claim in self.valid_claims:
            if claim.id in stale_ids or claim.status != CLAIM_VALID:
                return False
            if not graph.is_claim_fresh(claim):
                return False
            for dep_id, req_rev in claim.requires:
                if graph.current_revision(dep_id) != req_rev:
                    return False
                if graph.is_ruled_out(dep_id):
                    return False
                dep_claim = graph.get_claim(dep_id)
                if dep_claim is not None and dep_claim.is_stale:
                    return False
        return set(self.stale_invalidated_ids) == stale_ids

    def hydrate_graph(self, target: EpistemicGraph | None = None) -> EpistemicGraph:
        """Hydrate a fresh sibling agent's EpistemicGraph from this HandoverCapsule."""
        graph = target if target is not None else EpistemicGraph()
        rev_by_fact = dict(self.fact_revisions)
        for inv in self.invariants:
            graph.pin_invariant(inv)
        for hyp in self.ruled_out:
            graph.record_hypothesis(hyp)
        for sl in self.live_facts:
            rev = rev_by_fact.get(sl.atom_id, 1)
            fact_hash = hashlib.sha256(sl.content.encode("utf-8")).hexdigest()
            fact = FactNode(
                id=sl.atom_id,
                rev=rev,
                lod_slices=(LODSlice(0, max(1, sl.tokens), 1.0, sl.content),),
                source_hash=fact_hash,
            )
            graph.upsert_fact(fact)
        # Re-add valid claims whose dependencies were hydrated into the target graph.
        pending = list(self.valid_claims)
        progress = True
        while pending and progress:
            progress = False
            nxt_pending: list[DerivedClaimNode] = []
            for claim in pending:
                if all(graph.current_revision(dep_id) == req_rev for dep_id, req_rev in claim.requires):
                    graph.add_claim(claim)
                    progress = True
                else:
                    nxt_pending.append(claim)
            pending = nxt_pending
        return graph


def _token_len(tokenizer: Tokenizer, text: str) -> int:
    return len(tokenizer.encode(text))


def _render_capsule_prompt(
    *,
    capsule_id: str,
    invariants: Sequence[InvariantNode],
    ruled_out: Sequence[HypothesisNode],
    live_facts: Sequence[PackedSlice],
    fact_revisions: Mapping[str, int],
    valid_claims: Sequence[DerivedClaimNode],
    stale_ids: Sequence[str],
    next_probe: NextFalsifiableProbe | None,
) -> str:
    sections: list[str] = [f"[HANDOVER_CAPSULE {capsule_id}]"]

    sections.append("[INVARIANTS]")
    if invariants:
        sections.extend(inv.render() for inv in invariants)
    else:
        sections.append("NONE")

    sections.append("[RULED_OUT_LEDGER]")
    if ruled_out:
        sections.extend(h.render() for h in ruled_out)
    else:
        sections.append("NONE")

    if live_facts:
        sections.append("[LIVE_FACTS]")
        for sl in live_facts:
            rev = fact_revisions.get(sl.atom_id, 1)
            sections.append(f"FACT {sl.atom_id}@r{rev} [LOD{sl.level}]: {sl.content}")

    if valid_claims:
        sections.append("[VERIFIED_CLAIMS]")
        sections.extend(c.render() for c in valid_claims)

    if stale_ids:
        sections.append(f"[STALE_INVALIDATED] {','.join(stale_ids)}")

    if next_probe is not None:
        sections.append("[NEXT_FALSIFIABLE_PROBE]")
        sections.append(next_probe.render())

    sections.append("[/HANDOVER_CAPSULE]")
    return "\n".join(sections) + "\n"


def compile_handover_capsule(
    graph: EpistemicGraph,
    *,
    budget_tokens: int,
    focus_scores: Mapping[str, float] | None = None,
    next_probe: NextFalsifiableProbe | None = None,
    tokenizer: Tokenizer | None = None,
    solver: str | None = "auto",
    capsule_id: str = "capsule-v2",
    include_valid_claims: bool = True,
    tag_weights: Mapping[str, float] | None = None,
) -> HandoverCapsule:
    """Compile an EpistemicGraph into a deterministic, token-budgeted HandoverCapsule."""
    if type(budget_tokens) is not int or budget_tokens < 1:
        raise ValueError("budget_tokens must be a positive int")
    codec = tokenizer if tokenizer is not None else ByteTokenizer()

    invariants = graph.invariants()
    ruled_out = graph.ruled_out_ledger()
    all_claims = graph.claims()
    stale_ids = tuple(c.id for c in all_claims if not graph.is_claim_fresh(c))
    all_valid_claims = (
        tuple(c for c in all_claims if graph.is_claim_fresh(c))
        if include_valid_claims
        else ()
    )
    fact_revisions = {f.id: f.rev for f in graph.facts()}

    # Step 1: Verify irreducible payload (100% invariants + 100% ruled-out ledger + stale notice + probe) fits.
    base_prompt = _render_capsule_prompt(
        capsule_id=capsule_id,
        invariants=invariants,
        ruled_out=ruled_out,
        live_facts=(),
        fact_revisions=fact_revisions,
        valid_claims=(),
        stale_ids=stale_ids,
        next_probe=next_probe,
    )
    base_tokens = _token_len(codec, base_prompt)
    if base_tokens > budget_tokens:
        raise ValueError(
            f"Irreducible capsule payload ({base_tokens} tokens: {len(invariants)} invariants, "
            f"{len(ruled_out)} ruled-out hypotheses) exceeds budget_tokens ({budget_tokens})"
        )

    # Step 2: Reprice FactNode LOD slices by their exact rendered line token cost and pack via MipmapDAG!
    raw_dag = graph.to_mipmap_dag(tag_weights=tag_weights)
    facts_header_cost = _token_len(codec, "[LIVE_FACTS]\n")
    claims_header_cost = _token_len(codec, "[VERIFIED_CLAIMS]\n")

    # Reserve up to 25% of remaining budget for high-priority valid claims (if any), giving the rest to facts.
    remaining_after_base = budget_tokens - base_tokens
    chosen_claims: list[DerivedClaimNode] = []
    claims_budget_cap = remaining_after_base // 4 if all_valid_claims else 0
    if all_valid_claims and claims_budget_cap > claims_header_cost:
        used_c = claims_header_cost
        for claim in sorted(all_valid_claims, key=lambda c: (-c.rev, c.id)):
            c_cost = _token_len(codec, claim.render() + "\n")
            if used_c + c_cost <= claims_budget_cap:
                chosen_claims.append(claim)
                used_c += c_cost

    # Measure exact tokens with chosen claims included so fact budget has zero estimation drift.
    pre_fact_prompt = _render_capsule_prompt(
        capsule_id=capsule_id,
        invariants=invariants,
        ruled_out=ruled_out,
        live_facts=(),
        fact_revisions=fact_revisions,
        valid_claims=chosen_claims,
        stale_ids=stale_ids,
        next_probe=next_probe,
    )
    pre_fact_tokens = _token_len(codec, pre_fact_prompt)
    fact_budget = max(0, budget_tokens - pre_fact_tokens - facts_header_cost)

    packed_slices: tuple[PackedSlice, ...] = ()
    pack_obj = 0.0
    if fact_budget > 0 and raw_dag.atoms:
        # Build repriced DAG where each LOD slice carries its exact rendered fact line token cost.
        repriced_atoms = []
        for aid, atom in raw_dag.atoms.items():
            rev = fact_revisions.get(aid, 1)
            new_lods: list[LODSlice] = []
            prev_tok = 0
            for sl in atom.lods:
                line = f"FACT {aid}@r{rev} [LOD{sl.level}]: {sl.content}\n"
                exact_tok = max(prev_tok + 1, _token_len(codec, line))
                prev_tok = exact_tok
                new_lods.append(LODSlice(sl.level, exact_tok, sl.scale, sl.content))
            repriced_atoms.append(
                FactNode(
                    id=aid,
                    rev=rev,
                    lod_slices=tuple(new_lods),
                    source_hash="repriced",
                    tags=atom.tags,
                    base_prior=atom.base_prior,
                ).to_context_atom(requires=atom.requires)
            )
        priced_dag = MipmapDAG(repriced_atoms, tag_weights=tag_weights)
        plan = priced_dag.pack(
            budget_tokens=fact_budget,
            reflex_scores=focus_scores or {},
            solver=solver,
        )
        packed_slices = plan.slices
        pack_obj = plan.objective_value

        # Guard against BPE seam merges adding 1-2 tokens above budget_tokens by trimming trailing slice if needed.
        while packed_slices:
            probe_text = _render_capsule_prompt(
                capsule_id=capsule_id,
                invariants=invariants,
                ruled_out=ruled_out,
                live_facts=packed_slices,
                fact_revisions=fact_revisions,
                valid_claims=chosen_claims,
                stale_ids=stale_ids,
                next_probe=next_probe,
            )
            if _token_len(codec, probe_text) <= budget_tokens:
                break
            packed_slices = packed_slices[:-1]

    # Step 3: Fill any residual token slack with remaining valid claims that fit cleanly.
    chosen_claim_ids = {c.id for c in chosen_claims}
    for claim in sorted(all_valid_claims, key=lambda c: (-c.rev, c.id)):
        if claim.id in chosen_claim_ids:
            continue
        candidate_claims = chosen_claims + [claim]
        candidate_text = _render_capsule_prompt(
            capsule_id=capsule_id,
            invariants=invariants,
            ruled_out=ruled_out,
            live_facts=packed_slices,
            fact_revisions=fact_revisions,
            valid_claims=candidate_claims,
            stale_ids=stale_ids,
            next_probe=next_probe,
        )
        if _token_len(codec, candidate_text) <= budget_tokens:
            chosen_claims = candidate_claims
            chosen_claim_ids.add(claim.id)

    rendered = _render_capsule_prompt(
        capsule_id=capsule_id,
        invariants=invariants,
        ruled_out=ruled_out,
        live_facts=packed_slices,
        fact_revisions=fact_revisions,
        valid_claims=chosen_claims,
        stale_ids=stale_ids,
        next_probe=next_probe,
    )
    total_tokens = _token_len(codec, rendered)
    if total_tokens > budget_tokens:
        raise AssertionError(f"HandoverCapsule token budget exceeded ({total_tokens} > {budget_tokens})")

    packed_fact_revs = tuple((sl.atom_id, fact_revisions.get(sl.atom_id, 1)) for sl in packed_slices)
    canonical_payload = json.dumps(
        {
            "capsule_id": capsule_id,
            "budget_tokens": budget_tokens,
            "total_tokens": total_tokens,
            "rendered_prompt": rendered,
            "invariants": [(i.id, i.rev, i.pin_hash) for i in invariants],
            "ruled_out": [(h.id, h.rev, h.falsifying_trace) for h in ruled_out],
            "fact_revisions": list(packed_fact_revs),
            "valid_claims": [(c.id, c.rev) for c in chosen_claims],
            "stale_invalidated_ids": list(stale_ids),
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    cap_hash = hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()

    return HandoverCapsule(
        capsule_id=capsule_id,
        budget_tokens=budget_tokens,
        total_tokens=total_tokens,
        invariants=invariants,
        ruled_out=ruled_out,
        live_facts=packed_slices,
        fact_revisions=packed_fact_revs,
        valid_claims=tuple(chosen_claims),
        stale_invalidated_ids=stale_ids,
        next_probe=next_probe,
        rendered_prompt=rendered,
        capsule_hash=cap_hash,
        diagnostics={
            "base_irreducible_tokens": base_tokens,
            "facts_packed": len(packed_slices),
            "facts_total": len(fact_revisions),
            "invariants_retained_pct": 100.0,
            "ruled_out_retained_pct": 100.0,
            "stale_claims_leaked": 0,
            "stale_claims_flagged": len(stale_ids),
            "mipmap_objective": round(pack_obj, 4),
            "budget_utilization_pct": round((total_tokens * 100.0) / budget_tokens, 2),
        },
    )
