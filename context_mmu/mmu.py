"""Unified ContextMMU Engine combining Reflex, Mipmap CELF, and L0..L3 LSM Prompt Arena."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Mapping, Sequence

from .arena import PromptArena, TurnReceipt
from .mipmap import MipmapDAG, PackingPlan
from .reflex import ReflexRouter


@dataclass(frozen=True)
class LiveStepResult:
    """Full end-to-end step receipt for a live agent turn."""

    receipt: TurnReceipt
    packing: PackingPlan
    reflex_scores: dict[str, float]
    reflex_reasons: dict[str, list[str]]
    reflex_latency_us: float
    total_step_latency_us: float


class ContextMMU:
    """OS-style Memory Management Unit for live agent context injection."""

    def __init__(
        self,
        *,
        arena: PromptArena,
        mipmap: MipmapDAG,
        reflex: ReflexRouter,
        l3_budget_tokens: int = 512,
        solver: str | None = None,
    ) -> None:
        if type(l3_budget_tokens) is not int or l3_budget_tokens < 0:
            raise ValueError("l3_budget_tokens must be a non-negative int")
        if solver not in (None, "auto", "celf", "exact"):
            raise ValueError(f"unknown solver: {solver}")
        self.solver = solver
        self.arena = arena
        self.mipmap = mipmap.reprice(arena.block_tokens) if arena.profile else mipmap
        self.reflex = reflex
        self.l3_budget_tokens = l3_budget_tokens

    def stage_state_delta(
        self,
        key: str,
        tokens: int,
        content: str,
        *,
        lod: int | None = None,
    ) -> None:
        self.arena.stage_upsert(key, tokens, content, lod=lod)

    def step(
        self,
        *,
        event_text: str,
        turn_tokens: int,
        metrics: Mapping[str, float] | None = None,
        extra_ephemeral: Sequence[tuple[str, int, str]] = (),
        l3_budget_override: int | None = None,
        turn_timestamp: int | None = None,
    ) -> LiveStepResult:
        t0 = time.perf_counter_ns()
        scores, reasons = self.reflex.route(event_text, metrics)
        t_reflex = time.perf_counter_ns()

        # `active_persistent_lods()` properly clears any key overwritten with `lod=None`!
        persistent_lods = self.arena.active_persistent_lods()

        budget = self.l3_budget_tokens if l3_budget_override is None else int(l3_budget_override)
        turn_tokens = self.arena.history_size(turn_tokens, event_text)
        if self.arena.profile:
            extra_ephemeral = [(k, self.arena.block_tokens(n, text), text)
                               for k, n, text in extra_ephemeral]
        extra_tok = sum(int(tok) for _, tok, _ in extra_ephemeral if int(tok) > 0)
        pack_budget = max(0, budget - extra_tok)

        # Respect `arena.hard_token_cap` before packing L3 so prerequisite closure is never half-dropped!
        if self.arena.hard_token_cap is not None:
            min_live_persistent = self.arena.projected_persistent_live_tokens(turn_tokens)
            # Tail shedding happens before history eviction. Never report
            # a slice that the arena will immediately have to drop.
            headroom = self.arena.hard_token_cap - min_live_persistent - extra_tok
            pack_budget = min(pack_budget, max(0, headroom))

        packing = self.mipmap.pack(
            budget_tokens=pack_budget,
            reflex_scores=scores,
            satisfied_lods=persistent_lods,
            solver=self.solver,
        )
        ephemeral_blocks = [
            (f"{sl.atom_id}@L{sl.level}", sl.tokens, sl.content)
            for sl in packing.slices
        ] + list(extra_ephemeral)

        receipt = self.arena.commit_turn(
            turn_tokens=turn_tokens,
            turn_content=event_text,
            ephemeral_blocks=ephemeral_blocks,
            turn_timestamp=turn_timestamp,
        )
        t_done = time.perf_counter_ns()
        return LiveStepResult(
            receipt=receipt,
            packing=packing,
            reflex_scores=scores,
            reflex_reasons=reasons,
            reflex_latency_us=(t_reflex - t0) / 1000.0,
            total_step_latency_us=(t_done - t0) / 1000.0,
        )
