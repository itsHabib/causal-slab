"""Build the Python oracle from the public wire format, without native modules."""
from copy import copy, deepcopy
from dataclasses import asdict
from fractions import Fraction

from .arena import PromptArena
from .mipmap import ContextAtom, LODSlice, MipmapDAG
from .mmu import ContextMMU
from .reflex import IntervalRule, PatternRule, ReflexRouter
from .stream import SurpriseStreamGate


def numeric(value):
    if isinstance(value, str):
        if value.lower().lstrip("+-") in {"inf", "infinity"}:
            return float(value)
        return Fraction(value)
    return value


def atom_from_dict(atom, arena=None):
    lods = []
    for raw in atom["lods"]:
        fields = dict(raw)
        if arena is not None and arena.profile:
            fields["tokens"] = arena.block_tokens(fields["tokens"], fields["content"])
        lods.append(LODSlice(**fields))
    return ContextAtom(**{**atom, "lods": tuple(lods)})


class ReferenceEngine:
    """Independent CELF oracle. Receipts intentionally omit wall-clock timings."""

    def __init__(self, config):
        arena = PromptArena(**config["arena"])
        atoms = [atom_from_dict(a, arena) for a in config.get("atoms", [])]
        rules = [PatternRule(**p) for p in config.get("patterns", [])]
        intervals = [
            IntervalRule(**{**r, "lo": numeric(r["lo"]), "hi": numeric(r["hi"])})
            for r in config.get("intervals", [])
        ]
        self.engine = ContextMMU(
            arena=arena,
            mipmap=MipmapDAG(atoms, tag_weights=config.get("tag_weights")),
            reflex=ReflexRouter(rules, intervals, case_sensitive=config.get("case_sensitive", False)),
            l3_budget_tokens=config.get("l3_budget_tokens", 512),
            solver=config.get("solver", "celf"),
        )
        self.gate = SurpriseStreamGate(**config.get("stream", {}))

    def step(self, turn):
        # Clone only mutable state. Large immutable indexes are shared.
        candidate = copy(self.engine)
        candidate.arena = self.engine.arena.fork()
        gate = deepcopy(self.gate)
        for u in turn.get("upserts", []):
            candidate.stage_state_delta(**u)
        stream = [asdict(gate.observe(x)) for x in turn.get("observations", [])]
        step = candidate.step(
            event_text=turn.get("event_text", ""),
            turn_tokens=turn.get("turn_tokens", 0),
            turn_timestamp=turn.get("turn_timestamp"),
            metrics={k: numeric(v) for k, v in sorted(turn.get("metrics", {}).items())},
            extra_ephemeral=turn.get("extra_ephemeral", ()),
            l3_budget_override=turn.get("l3_budget_override"),
        )
        self.engine = candidate
        self.gate = gate
        return {
            "receipt": asdict(step.receipt),
            "packing": asdict(step.packing),
            "reflex_scores": step.reflex_scores,
            "reflex_reasons": step.reflex_reasons,
            "stream": stream,
        }
