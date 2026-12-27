"""One dictionary interface for the in-process Rust engine and Python fallback."""
from dataclasses import asdict
from decimal import Decimal
from fractions import Fraction
from importlib.util import find_spec
import math

from .reference import ReferenceEngine

_CONFIG = {"arena", "patterns", "intervals", "case_sensitive", "atoms", "tag_weights",
           "solver", "stream", "l3_budget_tokens"}
_TURN = {"upserts", "event_text", "turn_tokens", "turn_timestamp", "metrics",
         "extra_ephemeral", "observations", "l3_budget_override"}


def _check_keys(record, allowed):
    if not isinstance(record, dict):
        raise ValueError("expected a dictionary")
    unknown = record.keys() - allowed
    if unknown:
        raise ValueError(f"unknown fields: {sorted(unknown)}")


def _count(value, name):
    if type(value) is not int or not 0 <= value < 2**64:
        raise ValueError(f"{name} requires a non-negative integer")


def _metric(value):
    if isinstance(value, (Decimal, Fraction)) or (isinstance(value, int) and abs(value) >= 2**63):
        return str(value)
    if type(value) not in (str, float, int) or (isinstance(value, float) and not math.isfinite(value)):
        raise ValueError("expected finite numeric telemetry or an exact string")
    return value


def _config(config):
    _check_keys(config, _CONFIG)
    if "arena" not in config:
        raise ValueError("arena configuration required")
    settings = {"solver":"auto", **config}
    if settings["solver"] not in ("celf", "auto", "exact"):
        raise ValueError("unknown solver")
    if "l3_budget_tokens" in settings:
        _count(settings["l3_budget_tokens"], "l3_budget_tokens")
    for _, count, _ in settings["arena"]["boot_blocks"]:
        _count(count, "boot block size")
    for atom in settings.get("atoms", []):
        for lod in atom["lods"]:
            _count(lod["level"], "LOD level")
            _count(lod["tokens"], "LOD size")
    settings["intervals"] = [
        {**r, "lo":_metric(r["lo"]), "hi":_metric(r["hi"])} for r in settings.get("intervals", [])
    ]
    return settings


def _plan(plan):
    result = asdict(plan)
    result["slices"] = list(result["slices"])
    return result


class Engine:
    """One session, with an explicit choice of auto, rust or python backend."""

    def __init__(self, config, *, backend="auto"):
        if backend not in {"auto", "rust", "python"}:
            raise ValueError(f"unknown backend {backend!r}")
        settings = _config(config)
        if backend == "auto":
            backend = "rust" if find_spec("context_mmu._native") else "python"
        self.backend = backend
        self.solver = settings["solver"]
        if backend == "python":
            self._inner = ReferenceEngine(settings)
        else:
            from ._native import NativeEngine
            self._inner = NativeEngine(settings)

    def step(self, turn):
        _check_keys(turn, _TURN)
        for name in ("turn_tokens", "turn_timestamp", "l3_budget_override"):
            if name in turn and turn[name] is not None:
                _count(turn[name], name)
        for u in turn.get("upserts", ()):
            _count(u["tokens"], "upsert size")
            if u.get("lod") is not None:
                _count(u["lod"], "upsert LOD")
        for _, count, _ in turn.get("extra_ephemeral", ()):
            _count(count, "ephemeral size")
        metrics = {k:_metric(v) for k,v in turn.get("metrics", {}).items()}
        result = self._inner.step({**turn, "metrics":metrics})
        if self.backend == "python":
            receipt = result["receipt"]
            result["packing"]["slices"] = list(result["packing"]["slices"])
            receipt["blocks"] = list(receipt["blocks"])
            if receipt["cache"]:
                for field in ("token_ids", "raw_seam_merges", "breakpoints"):
                    receipt["cache"][field] = list(receipt["cache"][field])
        return result

    def pack(self, budget_tokens, reflex_scores=None, *, satisfied_lods=None, solver=None):
        _count(budget_tokens, "budget_tokens")
        scores, satisfied = reflex_scores or {}, satisfied_lods or {}
        for level in satisfied.values():
            _count(level, "satisfied LOD")
        for value in scores.values():
            if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                raise ValueError("scores must be finite and non-negative")
        choice = self.solver if solver is None else solver
        if choice not in ("auto", "exact", "celf"):
            raise ValueError("unknown solver")
        if self.backend == "rust":
            return self._inner.pack(budget_tokens, scores, satisfied, choice)
        return _plan(self._inner.engine.mipmap.pack(
            budget_tokens, scores, satisfied_lods=satisfied, solver=choice))
