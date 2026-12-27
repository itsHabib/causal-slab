"""Optimal placement of up to four explicit prefix-cache markers."""
from collections import deque
from typing import NamedTuple, Sequence

_LIMIT = 4
_WINDOW = 20
_BPS = 10_000
_MAX_END = (1 << 64) - 1


def _validate_ends(ends: Sequence[int]) -> None:
    last = 0
    for end in ends:
        if type(end) is not int or not last < end <= _MAX_END:
            raise ValueError("expected positive, strictly increasing token ends")
        last = end


def _validate_positions(ends: Sequence[int], markers: Sequence[int], minimum: int) -> None:
    if len(markers) > _LIMIT:
        raise ValueError("at most four cache markers are supported")
    last = -1
    for i in markers:
        if type(i) is not int or not last < i < len(ends) or ends[i] < minimum:
            raise ValueError("cache markers must be increasing, eligible block indices")
        last = i


def _hit(ends: Sequence[int], previous: Sequence[int], marker: int) -> int:
    for i in reversed(previous):
        if i <= marker:
            return ends[i] if marker - i < _WINDOW else 0
    return 0


def reachable_hit(ends: Sequence[int], previous: Sequence[int], selected: Sequence[int]) -> int:
    """Longest already-matching prefix reachable by looking back 20 blocks inclusive."""
    _validate_ends(ends)
    _validate_positions(ends, previous, 0)
    _validate_positions(ends, selected, 0)
    return max((_hit(ends, previous, i) for i in selected), default=0)


class _Line(NamedTuple):
    end: int
    score: int
    path: tuple[int, ...]
    start: int


class _Hull:
    """Best predecessor for each increasing query x = -survival * (100 - read)."""

    def __init__(self):
        self.lines: deque[_Line] = deque()

    def add(self, end: int, score: int, path: tuple[int, ...]) -> None:
        # The new line has greater slope. Compute the first integer x where
        # it wins, including an exact tie only for a lexicographically earlier path.
        while self.lines:
            last = self.lines[-1]
            start, rem = divmod(last.score - score, end - last.end)
            if rem or last.path <= path:
                start += 1
            if start > last.start:
                break
            self.lines.pop()
        if not self.lines:
            start = -_BPS * 100
        self.lines.append(_Line(end, score, path, start))

    def extend(self, i: int, end: int, x: int) -> tuple[int, tuple[int, ...]]:
        while len(self.lines) > 1 and self.lines[1].start <= x:
            self.lines.popleft()
        best = self.lines[0]
        return best.score + (best.end - end) * x, best.path + (i,)


def optimal_breakpoints(
    ends: Sequence[int],
    survival_bps: Sequence[int],
    previous: Sequence[int],
    minimum: int,
    read_pct: int,
    write_pct: int,
) -> list[int]:
    """Return zero-based persistent block indices, excluding the ephemeral tail.

    Each candidate earns its newly covered number of tokens times the forecast
    that the prefix through it survives, times the read discount. A plan also
    receives the longest hit's write-to-read savings now and pays the write
    premium through its last marker. Forecasts are nonincreasing basis points.
    Supply only previous markers with a matching prefix. Exact integer ties
    prefer fewer markers and then the lexicographically earliest positions.

    For every length keep two envelopes, one without a hit and one with the
    best hit. Appending a marker either keeps the previous hit or takes the
    current one. Only the previous end affects the next coverage gain. Each
    predecessor enters and leaves its envelope once, giving linear time.
    """
    if type(minimum) is not int or not 0 <= minimum <= _MAX_END:
        raise ValueError("minimum must be a nonnegative token count")
    if (type(read_pct) is not int or not 0 <= read_pct <= 100 or
            type(write_pct) is not int or not 100 <= write_pct < 1 << 32):
        raise ValueError("expected a read discount and a write premium in percent")
    _validate_ends(ends)
    _validate_positions(ends, previous, minimum)
    if len(ends) != len(survival_bps):
        raise ValueError("expected one survival forecast per end")
    last = _BPS
    for p in survival_bps:
        if type(p) is not int or not 0 <= p <= last:
            raise ValueError("expected nonincreasing survival in basis points")
        last = p

    layers = [(_Hull(), _Hull()) for _ in range(_LIMIT)]
    for hull in layers[0]:
        hull.add(0, 0, ())
    best_score, best_path = 0, ()
    for i, end in enumerate(ends):
        if end < minimum:
            continue
        x = -survival_bps[i] * (100 - read_pct)
        bonus = _hit(ends, previous, i) * (write_pct - read_pct) * _BPS
        premium = end * (write_pct - 100) * _BPS
        # Descending lengths prevent selecting this block twice.
        for count in range(_LIMIT - 1, -1, -1):
            plain, credited = layers[count]
            if not plain.lines:
                continue
            value, path = plain.extend(i, end, x)
            score, chosen = credited.extend(i, end, x)
            if value + bonus > score or (value + bonus == score and path < chosen):
                score, chosen = value + bonus, path
            if count + 1 < _LIMIT:
                layers[count + 1][0].add(end, value, path)
                layers[count + 1][1].add(end, score, chosen)
            total = score - premium
            if total > best_score or (
                total == best_score and (len(chosen), chosen) < (len(best_path), best_path)
            ):
                best_score, best_path = total, chosen
    return list(best_path)
