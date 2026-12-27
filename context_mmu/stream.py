"""Streaming Telemetry Filters: DGIM Sliding-Window Histogram + Outlier-Resistant Surprise Gate."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math


@dataclass
class _DGIMBucket:
    end_tick: int
    count: int  # Power of 2: 1, 2, 4, 8, ...


class DGIMWindow:
    """Datar-Gionis-Indyk-Motwani O(log^2 W) exponential sliding-window event counter."""

    def __init__(self, window_ticks: int, *, max_per_level: int = 2) -> None:
        if type(window_ticks) is not int or window_ticks < 1:
            raise ValueError("window_ticks must be a positive int")
        if type(max_per_level) is not int or max_per_level < 2:
            raise ValueError("max_per_level must be an int >= 2")
        self.window_ticks = window_ticks
        self.max_per_level = max_per_level
        self._tick: int = 0
        self._buckets: deque[_DGIMBucket] = deque()

    @property
    def tick(self) -> int:
        return self._tick

    @property
    def bucket_count(self) -> int:
        return len(self._buckets)

    def _expire(self, cutoff_inclusive: int) -> None:
        while self._buckets and self._buckets[0].end_tick <= cutoff_inclusive:
            self._buckets.popleft()

    def record(self, event: bool) -> int:
        """Advance stream by 1 tick, recording whether an anomaly/event bit occurred."""
        self._tick += 1
        self._expire(self._tick - self.window_ticks)
        if not event:
            return self._tick

        self._buckets.append(_DGIMBucket(end_tick=self._tick, count=1))
        items = list(self._buckets)
        idx = len(items) - 1
        changed = False
        while idx >= 0:
            target_size = items[idx].count
            run_start = idx
            while run_start > 0 and items[run_start - 1].count == target_size:
                run_start -= 1
            if idx - run_start + 1 > self.max_per_level:
                merged = _DGIMBucket(
                    end_tick=items[run_start + 1].end_tick,
                    count=target_size * 2,
                )
                items[run_start : run_start + 2] = [merged]
                changed = True
                idx = run_start
            else:
                idx = run_start - 1

        if changed:
            self._buckets = deque(items)
        return self._tick

    def estimate(self, lookback_ticks: int | None = None) -> int:
        """Estimate 1-bits in `(self.tick - k, self.tick]` within guaranteed DGIM factor."""
        k = self.window_ticks if lookback_ticks is None else int(lookback_ticks)
        if k <= 0:
            return 0
        if k > self.window_ticks:
            raise ValueError("lookback_ticks cannot exceed window_ticks")

        cutoff = self._tick - k
        total = 0
        oldest_contributing: _DGIMBucket | None = None
        for b in reversed(self._buckets):
            if b.end_tick <= cutoff:
                break
            total += b.count
            oldest_contributing = b
        if oldest_contributing is not None:
            total -= oldest_contributing.count // 2
        return total


@dataclass(frozen=True)
class StreamVerdict:
    """Decision on whether a high-frequency live telemetry tick warrants context injection."""

    admit_to_context: bool
    z_score: float
    window_anomalies: int
    reason: str


class SurpriseStreamGate:
    """Filters stationary live ticks via outlier-winsorized EWMA moments + DGIM burst counting.

    Fixes three classic streaming detector traps:
      1. Never logs a synthetic anomaly bit on tick 1 (`[0,0,0,0,0,1]` counts 1 anomaly, not 2).
      2. Checks spikes even during early warmup ticks (`n >= 2`) so a massive warmup incident
         (`[0, 0, 0, 0, 1000]`) is never swallowed as `warmup_stationary`.
      3. Winsorizes outlier updates to the running baseline scale + floors `std >= min_abs_delta`
         so neither micro-jitter (`[100]*5 + [100.001]`) false-fires nor one huge `50x` spike
         blinds the detector to a subsequent `5x` spike.
    """

    def __init__(
        self,
        *,
        window_ticks: int = 256,
        z_threshold: float = 2.5,
        min_abs_delta: float = 0.05,
        ewma_alpha: float = 0.12,
        burst_threshold: int = 3,
    ) -> None:
        if z_threshold <= 0.0 or not math.isfinite(z_threshold):
            raise ValueError("z_threshold must be finite and > 0")
        if min_abs_delta <= 0.0 or not math.isfinite(min_abs_delta):
            raise ValueError("min_abs_delta must be finite and > 0")
        if not (0.0 < ewma_alpha <= 1.0):
            raise ValueError("ewma_alpha must be in (0, 1]")
        self.z_threshold = float(z_threshold)
        self.min_abs_delta = float(min_abs_delta)
        self.ewma_alpha = float(ewma_alpha)
        self.burst_threshold = int(burst_threshold)

        self.dgim = DGIMWindow(window_ticks)
        self._n: int = 0
        self._mean: float = 0.0
        self._ewma_var: float = 0.0
        self._last_admitted_val: float | None = None

    def observe(self, value: float) -> StreamVerdict:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError("observe requires a finite numeric value")
        x = float(value)

        if self._n == 0:
            self._n = 1
            self._mean = x
            self._ewma_var = self.min_abs_delta * self.min_abs_delta
            self._last_admitted_val = x
            self.dgim.record(False)
            return StreamVerdict(True, 0.0, self.dgim.estimate(), "initial_anchor")

        std = max(math.sqrt(self._ewma_var), self.min_abs_delta)
        diff = x - self._mean
        z = abs(diff) / std
        abs_move = 0.0 if self._last_admitted_val is None else abs(x - self._last_admitted_val)
        is_spike = z >= self.z_threshold and abs_move >= self.min_abs_delta

        # Winsorize outlier innovation at `z_threshold * std` when updating baseline moments
        # so one giant spike cannot inflate variance and mask future medium spikes!
        clamped_diff = max(-self.z_threshold * std, min(self.z_threshold * std, diff))
        alpha = self.ewma_alpha if not is_spike else (self.ewma_alpha * 0.25)
        self._n += 1
        self._mean += alpha * clamped_diff
        self._ewma_var = (1.0 - alpha) * self._ewma_var + alpha * (clamped_diff * clamped_diff)

        self.dgim.record(is_spike)
        recent_burst = self.dgim.estimate()
        if is_spike:
            self._last_admitted_val = x
            reason = "burst_regime_shift" if recent_burst >= self.burst_threshold else "step_surprise"
            return StreamVerdict(True, z, recent_burst, reason)
        return StreamVerdict(False, z, recent_burst, "stationary_suppressed")
