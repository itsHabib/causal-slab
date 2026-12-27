"""Isolated, bounded handoff from deterministic Cascade decisions to a teacher."""

from dataclasses import dataclass, replace
from threading import Lock
from typing import Callable

from .arena import PromptArena
from .mipmap import MipmapDAG
from .mmu import ContextMMU
from .physics import CachePhysicsProfile
from .reflex import ReflexRouter
from .tokenizer import ByteTokenizer, Tokenizer


_SIGNALS = ("violated_constraints", "conformal_top2", "twin_repairs")
_INSTRUCTION = "Resolve the task using the abstention evidence and supporting context. Return one answer."


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be nonempty text")
    return value


@dataclass(frozen=True)
class CascadeDecision:
    """A local answer or a single abstention with its supporting evidence."""

    tier: int
    answer: str | None = None
    violated_constraints: tuple[str, ...] = ()
    conformal_top2: tuple[str, ...] = ()
    twin_repairs: tuple[str, ...] = ()

    def __post_init__(self):
        if type(self.tier) is not int or self.tier not in range(3):
            raise ValueError("expected a decision from tier 0, 1 or 2")
        if self.answer is not None:
            _text(self.answer, "answer")
        for name in _SIGNALS:
            values = getattr(self, name)
            if not isinstance(values, (list, tuple)):
                raise ValueError(f"{name} must be a list or tuple of strings")
            values = tuple(_text(v, name) for v in values)
            if values and name != "violated_constraints" and (len(values) != 2 or len(set(values)) != 2):
                raise ValueError(f"{name} requires two distinct options")
            object.__setattr__(self, name, values)
        outcomes = (self.answer is not None) + sum(bool(getattr(self, s)) for s in _SIGNALS)
        if outcomes != 1:
            raise ValueError("expected exactly one local answer or abstention")

    @property
    def reason(self) -> str | None:
        return next((key for key in _SIGNALS if getattr(self, key)), None)


@dataclass(frozen=True)
class Tier3Request:
    """The entire input and the generation limit to enforce at the model."""

    prompt: str
    input_tokens: int
    max_output_tokens: int


@dataclass(frozen=True)
class CascadeReceipt:
    """Attribution for physically supplied evidence, in prompt order."""

    task: str
    decision: CascadeDecision
    answer: str
    selection: tuple[tuple[str, int], ...] = ()
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def tier(self) -> int:
        return self.decision.tier if self.decision.answer is not None else 3

    @property
    def used_atoms(self) -> tuple[str, ...]:
        return tuple(atom_id for atom_id, _ in self.selection)

    @property
    def lods(self) -> dict[str, int]:
        return dict(self.selection)

    def teacher_row(self) -> dict:
        """JSON-ready input, teacher label and evidence IDs for @evaporate."""
        reason = self.decision.reason
        if reason is None:
            raise ValueError("a local decision has no teacher label")
        return {
            "input": {"task": self.task, "source_tier": self.decision.tier,
                      reason: list(getattr(self.decision, reason))},
            "teacher_output": self.answer,
            "used_atoms": list(self.used_atoms),
            "lods": self.lods,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
        }


class CascadeEscalationMMU:
    """One shared attempt budget, one clean prompt per abstention, no retries."""

    def __init__(
        self, *, mipmap: MipmapDAG, reflex: ReflexRouter,
        teacher: Callable[[Tier3Request], str], max_calls: int = 1,
        max_input_tokens: int = 2048, max_output_tokens: int = 128,
        tokenizer: Tokenizer | None = None,
    ):
        if not callable(teacher):
            raise ValueError("teacher must be a callable")
        if type(max_calls) is not int or max_calls < 0:
            raise ValueError("max_calls must be a non-negative integer")
        for limit in (max_input_tokens, max_output_tokens):
            if type(limit) is not int or limit < 1:
                raise ValueError("token budgets must be positive integers")
        self._teacher = teacher
        self._tokenizer = tokenizer if tokenizer is not None else ByteTokenizer()
        self._max_input = max_input_tokens
        self._max_output = max_output_tokens
        self._max_calls = max_calls
        self._calls = 0
        self._lock = Lock()
        self._reflex = reflex
        self._graph = mipmap

    @property
    def calls_used(self) -> int:
        with self._lock:
            return self._calls

    def _evidence_graph(self, scores: dict[str, float]) -> MipmapDAG:
        # Reprice only the reachable subgraph. Prerequisites are independent
        # of target LOD. Use only the literal scores as this turn's prior.
        # A prerequisite gets no utility unless it was directly triggered.
        reachable = set()
        for key in scores:
            if key in self._graph.atoms:
                reachable.update(self._graph.transitive_closure(key, 0, {}))
        if not reachable:
            raise ValueError("no indexed evidence matched the abstention")
        return MipmapDAG([
            replace(self._graph.atoms[k], base_prior=scores.get(k, 0.0), tags=frozenset()) for k in sorted(reachable)
        ])

    def resolve(self, decision: CascadeDecision, *, task: str) -> CascadeReceipt:
        """Return local answers directly. A failed callback still spends its attempt."""
        _text(task, "task")
        if decision.answer is not None:
            return CascadeReceipt(task, decision, decision.answer)

        # Keep the task out of lexical routing. Only structured abstention
        # evidence determines which parts of the project can be disclosed.
        reason = decision.reason
        if reason is None:
            raise ValueError("missing abstention evidence")
        evidence = getattr(decision, reason)
        scores, _ = self._reflex.route_fields((reason, *evidence))
        # Render once for the teacher. No formatting characters enter the index.
        signal = reason + "".join(f"\n- {value}" for value in evidence)
        arena = PromptArena(
            [("instruction", 1, _INSTRUCTION), ("task", 1, task)],
            profile=CachePhysicsProfile("vllm_paged"),
            tokenizer=self._tokenizer, hard_token_cap=self._max_input,
        )
        mmu = ContextMMU(arena=arena, mipmap=self._evidence_graph(scores), reflex=ReflexRouter(),
                         l3_budget_tokens=self._max_input, solver="auto")
        result = mmu.step(event_text=signal, turn_tokens=1)
        receipt = result.receipt
        selection = tuple((sl.atom_id, sl.level) for sl in result.packing.slices)
        if not any(key in scores for key, _ in selection):
            raise ValueError("no triggered context and its prerequisites fit the input budget")
        if receipt.cache is None or receipt.dropped_l3_tokens:
            raise RuntimeError("teacher prompt failed physical attribution")
        request = Tier3Request(receipt.cache.rendered_prompt, receipt.prompt_tokens, self._max_output)
        with self._lock:
            if self._calls >= self._max_calls:
                raise RuntimeError("Tier 3 call budget exhausted")
            self._calls += 1

        answer = _text(self._teacher(request), "teacher response")
        output_tokens = len(self._tokenizer.encode(answer))
        if not 0 < output_tokens <= self._max_output:
            raise ValueError("teacher response outside output token budget")
        return CascadeReceipt(task, decision, answer, selection, request.input_tokens, output_tokens)
