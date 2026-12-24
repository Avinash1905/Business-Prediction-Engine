"""Latency profiler computing percentile summaries and SLA compliance."""

from __future__ import annotations

import math
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterator, List, Sequence


@dataclass(frozen=True)
class LatencySummary:
    """Percentile and throughput summary computed from timing samples (ms)."""

    name: str
    count: int
    mean_ms: float
    min_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float
    throughput_qps: float
    sla_passed: bool


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    """Linear-interpolated percentile over a sorted non-empty sequence."""
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return sorted_vals[lo]
    weight = rank - lo
    return sorted_vals[lo] * (1.0 - weight) + sorted_vals[hi] * weight


@dataclass
class LatencyProfiler:
    """Collects per-stage execution timings and computes percentile summaries."""

    samples_ms: Dict[str, List[float]] = field(default_factory=dict)

    def record(self, stage: str, elapsed_ms: float) -> None:
        """Record a single timing observation in milliseconds."""
        self.samples_ms.setdefault(stage, []).append(max(0.0, float(elapsed_ms)))

    @contextmanager
    def measure(self, stage: str) -> Iterator[None]:
        """Context manager recording elapsed wall time for a code block."""
        start = time.perf_counter()
        try:
            yield
        finally:
            self.record(stage, (time.perf_counter() - start) * 1000.0)

    def time_callable(
        self,
        stage: str,
        fn: Callable[[], object],
        iterations: int = 50,
        warmup: int = 5,
        p95_sla_ms: float | None = None,
    ) -> LatencySummary:
        """Warm up and benchmark a zero-arg callable for a fixed iteration count."""
        if iterations <= 0:
            raise ValueError("iterations must be positive")
        for _ in range(max(0, warmup)):
            fn()
        for _ in range(iterations):
            with self.measure(stage):
                fn()
        return self.summarize(stage, p95_sla_ms=p95_sla_ms)

    def summarize(self, stage: str, p95_sla_ms: float | None = None) -> LatencySummary:
        """Compute percentile statistics for a recorded stage."""
        raw = self.samples_ms.get(stage, [])
        if not raw:
            raise KeyError(f"No samples recorded for stage '{stage}'")
        ordered = sorted(raw)
        total_ms = sum(ordered)
        mean_ms = total_ms / len(ordered)
        p50 = _percentile(ordered, 50.0)
        p95 = _percentile(ordered, 95.0)
        p99 = _percentile(ordered, 99.0)
        qps = (len(ordered) / (total_ms / 1000.0)) if total_ms > 0 else 0.0
        sla_ok = True if p95_sla_ms is None else p95 <= p95_sla_ms

        return LatencySummary(
            name=stage,
            count=len(ordered),
            mean_ms=round(mean_ms, 4),
            min_ms=round(ordered[0], 4),
            p50_ms=round(p50, 4),
            p95_ms=round(p95, 4),
            p99_ms=round(p99, 4),
            max_ms=round(ordered[-1], 4),
            throughput_qps=round(qps, 2),
            sla_passed=sla_ok,
        )

    def summarize_all(self) -> Dict[str, LatencySummary]:
        """Return summaries for every recorded stage."""
        return {name: self.summarize(name) for name in sorted(self.samples_ms)}
