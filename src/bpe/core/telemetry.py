"""Thread-safe metrics collector and lightweight tracing spans for ``bpe``."""

from __future__ import annotations

import functools
import threading
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Mapping, TypeVar
from uuid import uuid4

from bpe.core.linalg import quantile

F = TypeVar("F", bound=Callable[..., Any])
LabelKey = tuple[tuple[str, str], ...]


def _normalize_labels(labels: Mapping[str, Any] | None) -> LabelKey:
    if not labels:
        return ()
    return tuple(sorted((str(k), str(v)) for k, v in labels.items()))


def _format_label_key(key: LabelKey) -> str:
    if not key:
        return ""
    parts = ",".join(f'{k}="{v}"' for k, v in key)
    return "{" + parts + "}"


class Counter:
    """Monotonically increasing counter supporting optional key/value labels."""

    def __init__(self, name: str, description: str = "") -> None:
        self.name = name
        self.description = description
        self._lock = threading.Lock()
        self._values: dict[LabelKey, float] = {}

    def inc(self, amount: float = 1.0, labels: Mapping[str, Any] | None = None) -> float:
        """Increment the counter by a non-negative ``amount``."""
        if amount < 0:
            raise ValueError(f"Counter increment must be >= 0, got {amount}")
        key = _normalize_labels(labels)
        with self._lock:
            self._values[key] = self._values.get(key, 0.0) + amount
            return self._values[key]

    def value(self, labels: Mapping[str, Any] | None = None) -> float:
        """Read the current counter value for ``labels``."""
        key = _normalize_labels(labels)
        with self._lock:
            return self._values.get(key, 0.0)

    def snapshot(self) -> dict[LabelKey, float]:
        """Return a thread-safe copy of all label series."""
        with self._lock:
            return dict(self._values)


class Gauge:
    """Point-in-time numeric gauge supporting set, increment, and decrement."""

    def __init__(self, name: str, description: str = "") -> None:
        self.name = name
        self.description = description
        self._lock = threading.Lock()
        self._values: dict[LabelKey, float] = {}

    def set(self, value: float, labels: Mapping[str, Any] | None = None) -> None:
        key = _normalize_labels(labels)
        with self._lock:
            self._values[key] = float(value)

    def inc(self, amount: float = 1.0, labels: Mapping[str, Any] | None = None) -> float:
        key = _normalize_labels(labels)
        with self._lock:
            self._values[key] = self._values.get(key, 0.0) + amount
            return self._values[key]

    def dec(self, amount: float = 1.0, labels: Mapping[str, Any] | None = None) -> float:
        return self.inc(-amount, labels=labels)

    def value(self, labels: Mapping[str, Any] | None = None) -> float:
        key = _normalize_labels(labels)
        with self._lock:
            return self._values.get(key, 0.0)

    def snapshot(self) -> dict[LabelKey, float]:
        with self._lock:
            return dict(self._values)


class Histogram:
    """Rolling-window histogram computing count, sum, and summary quantiles."""

    def __init__(self, name: str, description: str = "", *, max_samples: int = 2048) -> None:
        self.name = name
        self.description = description
        self._max_samples = max(16, max_samples)
        self._lock = threading.Lock()
        self._samples: dict[LabelKey, deque[float]] = {}
        self._counts: dict[LabelKey, int] = {}
        self._sums: dict[LabelKey, float] = {}

    def observe(self, value: float, labels: Mapping[str, Any] | None = None) -> None:
        key = _normalize_labels(labels)
        with self._lock:
            buf = self._samples.setdefault(key, deque(maxlen=self._max_samples))
            buf.append(float(value))
            self._counts[key] = self._counts.get(key, 0) + 1
            self._sums[key] = self._sums.get(key, 0.0) + float(value)

    def summary(self, labels: Mapping[str, Any] | None = None) -> dict[str, float]:
        key = _normalize_labels(labels)
        with self._lock:
            samples = list(self._samples.get(key, ()))
            count = self._counts.get(key, 0)
            total = self._sums.get(key, 0.0)
        if not samples:
            return {"count": 0, "sum": 0.0, "min": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
        return {
            "count": float(count),
            "sum": total,
            "min": min(samples),
            "p50": quantile(samples, 0.50),
            "p95": quantile(samples, 0.95),
            "p99": quantile(samples, 0.99),
            "max": max(samples),
        }

    def snapshot(self) -> dict[LabelKey, dict[str, float]]:
        with self._lock:
            keys = list(self._counts.keys())
        return {key: self.summary(dict(key)) for key in keys}


@dataclass(slots=True)
class Span:
    """Recorded execution span for profiling nested pipeline operations."""

    name: str
    trace_id: str = field(default_factory=lambda: uuid4().hex[:16])
    span_id: str = field(default_factory=lambda: uuid4().hex[:12])
    parent_id: str | None = None
    start_time: float = field(default_factory=time.perf_counter)
    end_time: float | None = None
    tags: dict[str, Any] = field(default_factory=dict)
    status: str = "ok"
    error: str | None = None

    @property
    def duration_ms(self) -> float:
        """Elapsed wall-clock time in milliseconds."""
        stop = self.end_time if self.end_time is not None else time.perf_counter()
        return (stop - self.start_time) * 1000.0

    def finish(self, *, error: BaseException | None = None) -> None:
        self.end_time = time.perf_counter()
        if error is not None:
            self.status = "error"
            self.error = f"{type(error).__name__}: {error}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_id": self.parent_id,
            "duration_ms": round(self.duration_ms, 3),
            "status": self.status,
            "error": self.error,
            "tags": dict(self.tags),
        }


class TelemetryRegistry:
    """Central registry managing metrics and recent tracing spans."""

    def __init__(self, *, max_spans: int = 500) -> None:
        self._lock = threading.Lock()
        self._counters: dict[str, Counter] = {}
        self._gauges: dict[str, Gauge] = {}
        self._histograms: dict[str, Histogram] = {}
        self._spans: deque[Span] = deque(maxlen=max_spans)

    def counter(self, name: str, description: str = "") -> Counter:
        with self._lock:
            if name not in self._counters:
                self._counters[name] = Counter(name, description)
            return self._counters[name]

    def gauge(self, name: str, description: str = "") -> Gauge:
        with self._lock:
            if name not in self._gauges:
                self._gauges[name] = Gauge(name, description)
            return self._gauges[name]

    def histogram(self, name: str, description: str = "", *, max_samples: int = 2048) -> Histogram:
        with self._lock:
            if name not in self._histograms:
                self._histograms[name] = Histogram(name, description, max_samples=max_samples)
            return self._histograms[name]

    def record_span(self, span: Span) -> None:
        with self._lock:
            self._spans.append(span)

    def recent_spans(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._spans)[-max(0, limit) :]
        return [span.to_dict() for span in items]

    def snapshot(self) -> dict[str, Any]:
        """Return a structured dictionary of all recorded metrics."""
        with self._lock:
            counters = dict(self._counters)
            gauges = dict(self._gauges)
            histograms = dict(self._histograms)
        return {
            "counters": {
                name: {(_format_label_key(k) or "default"): v for k, v in c.snapshot().items()}
                for name, c in counters.items()
            },
            "gauges": {
                name: {(_format_label_key(k) or "default"): v for k, v in g.snapshot().items()}
                for name, g in gauges.items()
            },
            "histograms": {
                name: {(_format_label_key(k) or "default"): v for k, v in h.snapshot().items()}
                for name, h in histograms.items()
            },
        }

    def export_prometheus(self) -> str:
        """Render registered counters, gauges, and histograms in Prometheus text format."""
        lines: list[str] = []
        with self._lock:
            counters = dict(self._counters)
            gauges = dict(self._gauges)
            histograms = dict(self._histograms)
        for name, c in sorted(counters.items()):
            lines.append(f"# TYPE {name} counter")
            for k, val in sorted(c.snapshot().items()):
                lines.append(f"{name}{_format_label_key(k)} {val}")
        for name, g in sorted(gauges.items()):
            lines.append(f"# TYPE {name} gauge")
            for k, val in sorted(g.snapshot().items()):
                lines.append(f"{name}{_format_label_key(k)} {val}")
        for name, h in sorted(histograms.items()):
            lines.append(f"# TYPE {name} summary")
            for k, stats in sorted(h.snapshot().items()):
                lbl = _format_label_key(k)
                lines.append(f"{name}_count{lbl} {int(stats['count'])}")
                lines.append(f"{name}_sum{lbl} {stats['sum']}")
        return "\n".join(lines) + ("\n" if lines else "")

    def reset(self) -> None:
        with self._lock:
            self._counters.clear()
            self._gauges.clear()
            self._histograms.clear()
            self._spans.clear()


_DEFAULT_REGISTRY = TelemetryRegistry()


def get_telemetry() -> TelemetryRegistry:
    """Return the process-wide default ``TelemetryRegistry``."""
    return _DEFAULT_REGISTRY


@contextmanager
def trace_span(
    name: str,
    *,
    registry: TelemetryRegistry | None = None,
    parent: Span | None = None,
    **tags: Any,
) -> Iterator[Span]:
    """Measure and record a tracing span and corresponding duration histogram."""
    reg = registry or _DEFAULT_REGISTRY
    span = Span(
        name=name,
        trace_id=parent.trace_id if parent else uuid4().hex[:16],
        parent_id=parent.span_id if parent else None,
        tags=dict(tags),
    )
    try:
        yield span
    except Exception as exc:
        span.finish(error=exc)
        reg.record_span(span)
        reg.counter("bpe_span_errors_total").inc(labels={"span": name})
        reg.histogram("bpe_span_duration_ms").observe(span.duration_ms, labels={"span": name})
        raise
    else:
        span.finish()
        reg.record_span(span)
        reg.histogram("bpe_span_duration_ms").observe(span.duration_ms, labels={"span": name})


def timed(metric_name: str, *, registry: TelemetryRegistry | None = None) -> Callable[[F], F]:
    """Decorator recording call duration (ms) in a histogram metric."""

    def decorator(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            reg = registry or _DEFAULT_REGISTRY
            start = time.perf_counter()
            try:
                return func(*args, **kwargs)
            finally:
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                reg.histogram(metric_name).observe(elapsed_ms, labels={"func": func.__name__})

        return wrapper  # type: ignore[return-value]

    return decorator


__all__ = [
    "Counter",
    "Gauge",
    "Histogram",
    "Span",
    "TelemetryRegistry",
    "get_telemetry",
    "timed",
    "trace_span",
]
