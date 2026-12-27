"""Sub-50us deterministic Reflex Router: Aho-Corasick trie + Augmented Interval Tree."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
import math
import numbers
import string
from typing import Any, Mapping, Sequence


def _coerce_numeric(val: Any) -> int | float | Fraction | None:
    """Coerce int/float/Decimal/numpy scalars cleanly while preserving exact int & Decimal precision."""
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        return None if math.isnan(val) else val
    if isinstance(val, Fraction):
        return val
    if isinstance(val, Decimal):
        return None if val.is_nan() else (
            math.inf if val == Decimal("Infinity") else (-math.inf if val == Decimal("-Infinity") else Fraction(val))
        )
    if isinstance(val, numbers.Real):
        fval = float(val)
        return None if math.isnan(fval) else fval
    return None


_ASCII_FOLD = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)


def _fold_ascii(text: str) -> str:
    """1-to-1 codepoint-length-preserving ASCII lowercase (immune to Unicode 'İ' expansion)."""
    return text.translate(_ASCII_FOLD)


def _is_word_char(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


@dataclass(frozen=True)
class PatternRule:
    """Exact lexical pattern trigger mapped to a target ContextAtom ID."""

    pattern: str
    atom_id: str
    weight: float = 1.0
    whole_token: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.pattern, str) or not self.pattern:
            raise ValueError("PatternRule.pattern must be a non-empty string")
        if not isinstance(self.atom_id, str) or not self.atom_id:
            raise ValueError("PatternRule.atom_id must be a non-empty string")
        if isinstance(self.weight, bool) or not isinstance(self.weight, numbers.Real) or not math.isfinite(float(self.weight)) or float(self.weight) <= 0.0:
            raise ValueError("PatternRule.weight must be a finite positive number")


@dataclass(frozen=True)
class IntervalRule:
    """Numeric telemetry interval [lo, hi] mapped to a target ContextAtom ID."""

    metric: str
    lo: int | float
    hi: int | float
    atom_id: str
    weight: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.metric, str) or not self.metric:
            raise ValueError("IntervalRule.metric must be a non-empty string")
        if not isinstance(self.atom_id, str) or not self.atom_id:
            raise ValueError("IntervalRule.atom_id must be a non-empty string")
        lo_c = _coerce_numeric(self.lo)
        hi_c = _coerce_numeric(self.hi)
        if lo_c is None or hi_c is None or lo_c > hi_c:
            raise ValueError(f"Invalid interval bounds [{self.lo}, {self.hi}]")
        object.__setattr__(self, "lo", lo_c)
        object.__setattr__(self, "hi", hi_c)
        if isinstance(self.weight, bool) or not isinstance(self.weight, numbers.Real) or not math.isfinite(float(self.weight)) or float(self.weight) <= 0.0:
            raise ValueError("IntervalRule.weight must be a finite positive number")


@dataclass(frozen=True)
class ReflexHit:
    """Single deterministic trigger match produced by ReflexRouter."""

    atom_id: str
    weight: float
    reason: str
    dedupe_key: str


class AhoCorasickAutomaton:
    """Compiled Aho-Corasick multi-pattern finite-state automaton.

    Uses length-preserving ASCII case folding so `len(probe) == len(text)` holds
    for arbitrary Unicode inputs while scanning in O(|text| + matches).
    """

    def __init__(self, rules: Sequence[PatternRule], *, case_sensitive: bool = False) -> None:
        self.case_sensitive = bool(case_sensitive)
        self._next: list[dict[str, int]] = [{}]
        self._fail: list[int] = [0]
        self._out_link: list[int] = [0]
        self._outputs: list[list[tuple[int, str, PatternRule]]] = [[]]

        for rule in rules:
            key = rule.pattern if self.case_sensitive else _fold_ascii(rule.pattern)
            state = 0
            for ch in key:
                nxt = self._next[state].get(ch)
                if nxt is None:
                    nxt = len(self._next)
                    self._next[state][ch] = nxt
                    self._next.append({})
                    self._fail.append(0)
                    self._out_link.append(0)
                    self._outputs.append([])
                state = nxt
            self._outputs[state].append((len(key), key, rule))

        queue: deque[int] = deque()
        for ch, nxt in self._next[0].items():
            self._fail[nxt] = 0
            self._out_link[nxt] = 0
            queue.append(nxt)

        while queue:
            u = queue.popleft()
            for ch, v in self._next[u].items():
                queue.append(v)
                f = self._fail[u]
                while f != 0 and ch not in self._next[f]:
                    f = self._fail[f]
                fail_target = self._next[f].get(ch, 0)
                self._fail[v] = fail_target
                self._out_link[v] = fail_target if self._outputs[fail_target] else self._out_link[fail_target]

    @property
    def state_count(self) -> int:
        return len(self._next)

    def scan(self, text: str) -> list[ReflexHit]:
        if not text:
            return []
        probe = text if self.case_sensitive else _fold_ascii(text)
        n = len(text)
        state = 0
        hits: list[ReflexHit] = []

        for idx, ch in enumerate(probe):
            while state != 0 and ch not in self._next[state]:
                state = self._fail[state]
            state = self._next[state].get(ch, 0)

            cur = state if self._outputs[state] else self._out_link[state]
            while cur != 0:
                for pat_len, norm_key, rule in self._outputs[cur]:
                    start = idx - pat_len + 1
                    if rule.whole_token:
                        # Check word boundaries on original Unicode `text` (exact 1:1 index parity).
                        left_bad = start > 0 and _is_word_char(text[start - 1]) and _is_word_char(text[start])
                        right_bad = (idx + 1 < n) and _is_word_char(text[idx]) and _is_word_char(text[idx + 1])
                        if left_bad or right_bad:
                            continue
                    hits.append(
                        ReflexHit(
                            atom_id=rule.atom_id,
                            weight=float(rule.weight),
                            reason=f"lex:{rule.pattern}",
                            dedupe_key=f"lex:{norm_key}:{int(rule.whole_token)}",
                        )
                    )
                cur = self._out_link[cur]
        return hits


@dataclass
class _IntervalNode:
    lo: numbers.Real
    hi: numbers.Real
    max_hi: numbers.Real
    rule_idx: int
    rule: IntervalRule
    left: _IntervalNode | None = None
    right: _IntervalNode | None = None


class NumericIntervalIndex:
    """Per-metric augmented binary interval trees with exact int/float/Decimal comparisons."""

    def __init__(self, rules: Sequence[IntervalRule]) -> None:
        by_metric: dict[str, list[tuple[int, IntervalRule]]] = {}
        for idx, rule in enumerate(rules):
            by_metric.setdefault(rule.metric, []).append((idx, rule))
        self._roots: dict[str, _IntervalNode | None] = {
            metric: self._build(sorted(items, key=lambda pair: (pair[1].lo, pair[1].hi, pair[0])))
            for metric, items in by_metric.items()
        }

    @classmethod
    def _build(cls, ordered: list[tuple[int, IntervalRule]]) -> _IntervalNode | None:
        if not ordered:
            return None
        mid = len(ordered) // 2
        r_idx, rule = ordered[mid]
        left = cls._build(ordered[:mid])
        right = cls._build(ordered[mid + 1 :])
        max_hi: numbers.Real = rule.hi
        if left is not None and left.max_hi > max_hi:
            max_hi = left.max_hi
        if right is not None and right.max_hi > max_hi:
            max_hi = right.max_hi
        return _IntervalNode(lo=rule.lo, hi=rule.hi, max_hi=max_hi, rule_idx=r_idx, rule=rule, left=left, right=right)

    @staticmethod
    def _stab(node: _IntervalNode | None, val: numbers.Real, out: list[ReflexHit]) -> None:
        if node is None or val > node.max_hi:
            return
        if node.left is not None:
            NumericIntervalIndex._stab(node.left, val, out)
        if node.lo <= val <= node.hi:
            r = node.rule
            out.append(
                ReflexHit(
                    atom_id=r.atom_id,
                    weight=float(r.weight),
                    reason=f"metric:{r.metric}[{r.lo},{r.hi}]",
                    dedupe_key=f"interval:{node.rule_idx}",
                )
            )
        if val >= node.lo and node.right is not None:
            NumericIntervalIndex._stab(node.right, val, out)

    def query(self, metrics: Mapping[str, Any]) -> list[ReflexHit]:
        hits: list[ReflexHit] = []
        for name, raw in metrics.items():
            cval = _coerce_numeric(raw)
            if cval is None:
                continue
            root = self._roots.get(name)
            if root is not None:
                self._stab(root, cval, hits)
        return hits


class ReflexRouter:
    """Combined lexical + numeric page-fault router producing aggregated atom reflex scores."""

    def __init__(
        self,
        patterns: Sequence[PatternRule] = (),
        intervals: Sequence[IntervalRule] = (),
        *,
        case_sensitive: bool = False,
    ) -> None:
        self.automaton = AhoCorasickAutomaton(patterns, case_sensitive=case_sensitive)
        self.intervals = NumericIntervalIndex(intervals)

    def route(
        self,
        text: str = "",
        metrics: Mapping[str, numbers.Real] | None = None,
    ) -> tuple[dict[str, float], dict[str, list[str]]]:
        """Return (atom_scores, atom_reasons).

        Case-variant duplicate lexical rules (e.g. 'Timeout' and 'timeout') keep max weight per
        (atom_id, normalized_pattern) rather than double-counting, while distinct interval rules
        remain additive.
        """
        return self.route_fields((text,), metrics)

    def route_fields(
        self, fields: Sequence[str], metrics: Mapping[str, numbers.Real] | None = None,
    ) -> tuple[dict[str, float], dict[str, list[str]]]:
        """Aggregate hits across independent text fields without lexical joins."""
        best_by_key: dict[tuple[str, str], tuple[float, str]] = {}

        all_hits = [hit for field in fields for hit in self.automaton.scan(field)]
        if metrics:
            all_hits.extend(self.intervals.query(metrics))

        for hit in all_hits:
            k = (hit.atom_id, hit.dedupe_key)
            prev = best_by_key.get(k)
            if prev is None or hit.weight > prev[0]:
                best_by_key[k] = (hit.weight, hit.reason)

        scores: dict[str, float] = {}
        reasons: dict[str, list[str]] = {}
        for (aid, _dkey), (w, reason) in best_by_key.items():
            scores[aid] = scores.get(aid, 0.0) + w
            reasons.setdefault(aid, []).append(reason)
        if not all(math.isfinite(v) for v in scores.values()):
            raise ValueError("aggregated reflex score overflow")
        return scores, reasons
