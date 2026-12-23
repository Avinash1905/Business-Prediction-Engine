"""Latency SLA monitoring and bounded ring-buffer prediction logging."""

from __future__ import annotations

import json
import math
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile for q in [0, 100]."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = (q / 100.0) * (len(sorted_values) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo])


@dataclass(frozen=True)
class PredictionLogEntry:
    """Structured inference log event stored in the prediction ring buffer."""

    request_id: str
    model_name: str
    model_version: str
    latency_ms: float
    prediction: Any
    features: Dict[str, Any] = field(default_factory=dict)
    status: str = "ok"
    error: Optional[str] = None
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class PredictionLogBuffer:
    """Thread-safe bounded ring buffer for online prediction audit logs."""

    def __init__(self, maxlen: int = 10_000) -> None:
        if maxlen < 1:
            raise ValueError("maxlen must be >= 1.")
        self._lock = threading.RLock()
        self._buffer: Deque[PredictionLogEntry] = deque(maxlen=maxlen)
        self._total_appended: int = 0

    def append(self, entry: PredictionLogEntry) -> None:
        with self._lock:
            self._buffer.append(entry)
            self._total_appended += 1

    def __len__(self) -> int:
        with self._lock:
            return len(self._buffer)

    @property
    def total_appended(self) -> int:
        with self._lock:
            return self._total_appended

    def snapshot(self, limit: Optional[int] = None) -> List[PredictionLogEntry]:
        with self._lock:
            items = list(self._buffer)
            if limit is not None:
                return items[-limit:]
            return items

    def drain(self) -> List[PredictionLogEntry]:
        with self._lock:
            items = list(self._buffer)
            self._buffer.clear()
            return items

    def flush_jsonl(self, path: str | Path, drain: bool = False) -> int:
        entries = self.drain() if drain else self.snapshot()
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as fh:
            for entry in entries:
                fh.write(json.dumps(entry.to_dict(), default=str) + "\n")
        return len(entries)


@dataclass(frozen=True)
class SLAThresholds:
    """Service-level objective thresholds for online model inference."""

    p50_ms: Optional[float] = None
    p95_ms: float = 100.0
    p99_ms: float = 250.0
    max_error_rate: float = 0.01


@dataclass(frozen=True)
class SLAReport:
    """Rolling snapshot of latency percentiles, error rate, and SLA compliance."""

    window_requests: int
    error_count: int
    error_rate: float
    mean_ms: float
    min_ms: float
    max_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    throughput_rps: float
    healthy: bool
    breaches: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class LatencySLAMonitor:
    """Tracks rolling inference latencies and evaluates SLA compliance."""

    def __init__(
        self,
        thresholds: Optional[SLAThresholds] = None,
        window_size: int = 1000,
    ) -> None:
        if window_size < 1:
            raise ValueError("window_size must be >= 1.")
        self._lock = threading.RLock()
        self.thresholds = thresholds or SLAThresholds()
        self.window_size = window_size
        self._samples: Deque[tuple[float, float, bool]] = deque(maxlen=window_size)

    def record(self, latency_ms: float, ok: bool = True, timestamp: Optional[float] = None) -> None:
        ts = time.time() if timestamp is None else float(timestamp)
        lat = float(latency_ms)
        if lat < 0.0 or not math.isfinite(lat):
            raise ValueError("latency_ms must be finite and non-negative.")
        with self._lock:
            self._samples.append((ts, lat, bool(ok)))

    def report(self) -> SLAReport:
        with self._lock:
            items = list(self._samples)

        if not items:
            return SLAReport(
                window_requests=0,
                error_count=0,
                error_rate=0.0,
                mean_ms=0.0,
                min_ms=0.0,
                max_ms=0.0,
                p50_ms=0.0,
                p95_ms=0.0,
                p99_ms=0.0,
                throughput_rps=0.0,
                healthy=True,
                breaches=[],
            )

        latencies = sorted(lat for _, lat, _ in items)
        errors = sum(1 for _, _, ok in items if not ok)
        error_rate = errors / len(items)
        span = max(items[-1][0] - items[0][0], 1e-6)
        rps = len(items) / span

        p50 = _percentile(latencies, 50.0)
        p95 = _percentile(latencies, 95.0)
        p99 = _percentile(latencies, 99.0)

        breaches: List[str] = []
        if self.thresholds.p50_ms is not None and p50 > self.thresholds.p50_ms:
            breaches.append(f"p50 {p50:.2f}ms > {self.thresholds.p50_ms:.2f}ms")
        if p95 > self.thresholds.p95_ms:
            breaches.append(f"p95 {p95:.2f}ms > {self.thresholds.p95_ms:.2f}ms")
        if p99 > self.thresholds.p99_ms:
            breaches.append(f"p99 {p99:.2f}ms > {self.thresholds.p99_ms:.2f}ms")
        if error_rate > self.thresholds.max_error_rate:
            breaches.append(
                f"error_rate {error_rate:.4f} > {self.thresholds.max_error_rate:.4f}"
            )

        return SLAReport(
            window_requests=len(items),
            error_count=errors,
            error_rate=error_rate,
            mean_ms=sum(latencies) / len(latencies),
            min_ms=latencies[0],
            max_ms=latencies[-1],
            p50_ms=p50,
            p95_ms=p95,
            p99_ms=p99,
            throughput_rps=rps,
            healthy=len(breaches) == 0,
            breaches=breaches,
        )

    def reset(self) -> None:
        with self._lock:
            self._samples.clear()
