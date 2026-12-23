"""Streaming concept drift detectors: Page-Hinkley and ADWIN."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence


@dataclass(frozen=True)
class DriftEvent:
    """Record emitted when a streaming concept drift detector fires."""

    detector: str
    index: int
    value: float
    statistic: float
    direction: str
    window_size: int


class PageHinkleyDetector:
    """Sequential Page-Hinkley change-point detector for streaming residuals/errors."""

    def __init__(
        self,
        delta: float = 0.005,
        threshold: float = 50.0,
        min_instances: int = 30,
        direction: str = "increase",
    ) -> None:
        if delta < 0.0:
            raise ValueError("delta must be non-negative.")
        if threshold <= 0.0:
            raise ValueError("threshold must be strictly positive.")
        if min_instances < 1:
            raise ValueError("min_instances must be >= 1.")
        if direction not in ("increase", "decrease", "both"):
            raise ValueError("direction must be 'increase', 'decrease', or 'both'.")
        self.delta = delta
        self.threshold = threshold
        self.min_instances = min_instances
        self.direction = direction
        self.reset()

    def reset(self) -> None:
        self._n: int = 0
        self._mean: float = 0.0
        self._sum_pos: float = 0.0
        self._min_pos: float = 0.0
        self._sum_neg: float = 0.0
        self._min_neg: float = 0.0
        self.drift_detected: bool = False
        self.events: List[DriftEvent] = []

    def update(self, value: float) -> Optional[DriftEvent]:
        """Process one observation and return a DriftEvent if drift is detected."""
        x = float(value)
        if not math.isfinite(x):
            raise ValueError("Stream values must be finite.")

        self._n += 1
        self._mean += (x - self._mean) / self._n
        diff = x - self._mean

        self._sum_pos += diff - self.delta
        if self._sum_pos < self._min_pos:
            self._min_pos = self._sum_pos

        self._sum_neg += -diff - self.delta
        if self._sum_neg < self._min_neg:
            self._min_neg = self._sum_neg

        ph_pos = self._sum_pos - self._min_pos
        ph_neg = self._sum_neg - self._min_neg
        self.drift_detected = False

        if self._n < self.min_instances:
            return None

        event: Optional[DriftEvent] = None
        if self.direction in ("increase", "both") and ph_pos > self.threshold:
            event = DriftEvent(
                detector="page_hinkley",
                index=self._n - 1,
                value=x,
                statistic=ph_pos,
                direction="increase",
                window_size=self._n,
            )
        elif self.direction in ("decrease", "both") and ph_neg > self.threshold:
            event = DriftEvent(
                detector="page_hinkley",
                index=self._n - 1,
                value=x,
                statistic=ph_neg,
                direction="decrease",
                window_size=self._n,
            )

        if event is not None:
            self.drift_detected = True
            self.events.append(event)
            # Re-center accumulators after firing while preserving event history.
            self._n = 0
            self._mean = 0.0
            self._sum_pos = 0.0
            self._min_pos = 0.0
            self._sum_neg = 0.0
            self._min_neg = 0.0
        return event

    @property
    def statistic(self) -> float:
        return max(self._sum_pos - self._min_pos, self._sum_neg - self._min_neg)


class ADWINDetector:
    """Adaptive Windowing (ADWIN) drift detector using variance-aware cut bounds."""

    def __init__(
        self,
        delta: float = 0.002,
        min_window_length: int = 10,
        max_window_length: int = 2000,
    ) -> None:
        if not (0.0 < delta < 1.0):
            raise ValueError("delta must lie strictly between 0 and 1.")
        if min_window_length < 2:
            raise ValueError("min_window_length must be >= 2.")
        if max_window_length < min_window_length:
            raise ValueError("max_window_length must be >= min_window_length.")
        self.delta = delta
        self.min_window_length = min_window_length
        self.max_window_length = max_window_length
        self.reset()

    def reset(self) -> None:
        self._window: List[float] = []
        self._total_seen: int = 0
        self.drift_detected: bool = False
        self.events: List[DriftEvent] = []

    @property
    def window_size(self) -> int:
        return len(self._window)

    @property
    def estimation(self) -> float:
        return sum(self._window) / len(self._window) if self._window else 0.0

    def _check_cut(self) -> Optional[int]:
        n = len(self._window)
        if n < self.min_window_length:
            return None

        total_sum = sum(self._window)
        total_sq = sum(v * v for v in self._window)
        mean_all = total_sum / n
        variance = max(0.0, (total_sq / n) - mean_all * mean_all)
        delta_prime = self.delta / math.log(max(n, 2) + 1.0)
        ln_term = math.log(2.0 / delta_prime)

        left_sum = 0.0
        min_sub = max(2, self.min_window_length // 2)
        best_cut: Optional[int] = None
        for idx in range(1, n):
            left_sum += self._window[idx - 1]
            n0 = idx
            n1 = n - idx
            if n0 < min_sub or n1 < min_sub:
                continue
            m = (n0 * n1) / n
            eps = math.sqrt((2.0 / m) * variance * ln_term) + (2.0 / (3.0 * m)) * ln_term
            mean0 = left_sum / n0
            mean1 = (total_sum - left_sum) / n1
            if abs(mean0 - mean1) >= eps:
                best_cut = idx
                break
        return best_cut

    def update(self, value: float) -> Optional[DriftEvent]:
        """Append one observation, test window splits, and shrink on drift."""
        x = float(value)
        if not math.isfinite(x):
            raise ValueError("Stream values must be finite.")

        self._window.append(x)
        self._total_seen += 1
        if len(self._window) > self.max_window_length:
            self._window.pop(0)

        self.drift_detected = False
        cut = self._check_cut()
        if cut is None:
            return None

        old_mean = sum(self._window[:cut]) / cut
        new_mean = sum(self._window[cut:]) / (len(self._window) - cut)
        direction = "increase" if new_mean >= old_mean else "decrease"
        diff = abs(new_mean - old_mean)
        # Drop the stale prefix up to the detected change point.
        self._window = self._window[cut:]
        event = DriftEvent(
            detector="adwin",
            index=self._total_seen - 1,
            value=x,
            statistic=diff,
            direction=direction,
            window_size=len(self._window),
        )
        self.drift_detected = True
        self.events.append(event)
        return event


def monitor_error_stream(
    errors: Sequence[float],
    detector: str = "page_hinkley",
    **kwargs: float,
) -> Dict[str, object]:
    """Run a streaming drift detector across a historical error sequence."""
    if detector == "page_hinkley":
        det: PageHinkleyDetector | ADWINDetector = PageHinkleyDetector(**kwargs)  # type: ignore[arg-type]
    elif detector == "adwin":
        det = ADWINDetector(**kwargs)  # type: ignore[arg-type]
    else:
        raise ValueError(f"Unsupported detector: {detector!r}.")

    events: List[DriftEvent] = []
    for err in errors:
        evt = det.update(err)
        if evt is not None:
            events.append(evt)
    return {
        "detector": detector,
        "n_samples": len(errors),
        "n_events": len(events),
        "drift_indices": [e.index for e in events],
        "events": events,
    }
