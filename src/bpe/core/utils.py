"""Date-grid, frequency inference, alignment, and validation utilities."""

from __future__ import annotations

import calendar
import math
from datetime import date, datetime, timedelta, timezone
from typing import Any, Iterable, Iterator, Mapping, Sequence, TypeVar

from bpe.core.models import Frequency, TimeSeries

T = TypeVar("T")


def parse_timestamp(value: str | date | datetime, *, default_tz: timezone | None = None) -> datetime:
    """Parse an ISO-8601 string, ``date``, or ``datetime`` into a ``datetime``."""
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, date):
        dt = datetime(value.year, value.month, value.day)
    elif isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Timestamp string must not be empty")
        if cleaned.endswith("Z"):
            cleaned = cleaned[:-1] + "+00:00"
        if len(cleaned) == 10 and cleaned[4] == "-" and cleaned[7] == "-":
            parsed_date = date.fromisoformat(cleaned)
            dt = datetime(parsed_date.year, parsed_date.month, parsed_date.day)
        else:
            dt = datetime.fromisoformat(cleaned)
    else:
        raise TypeError(f"Unsupported timestamp type: {type(value).__name__}")
    if dt.tzinfo is None and default_tz is not None:
        return dt.replace(tzinfo=default_tz)
    return dt


def add_months(dt: datetime, months: int) -> datetime:
    """Shift ``dt`` forward or backward by ``months``, clamping day-of-month."""
    total_months = (dt.year * 12 + (dt.month - 1)) + months
    year = total_months // 12
    month = (total_months % 12) + 1
    last_day = calendar.monthrange(year, month)[1]
    return dt.replace(year=year, month=month, day=min(dt.day, last_day))


def step_timestamp(dt: datetime, frequency: Frequency, steps: int = 1) -> datetime:
    """Advance ``dt`` by ``steps`` intervals of ``frequency``."""
    if frequency is Frequency.HOURLY:
        return dt + timedelta(hours=steps)
    if frequency is Frequency.DAILY or frequency is Frequency.IRREGULAR:
        return dt + timedelta(days=steps)
    if frequency is Frequency.BUSINESS_DAILY:
        current = dt
        direction = 1 if steps >= 0 else -1
        remaining = abs(steps)
        while remaining > 0:
            current += timedelta(days=direction)
            if current.weekday() < 5:
                remaining -= 1
        return current
    if frequency is Frequency.WEEKLY:
        return dt + timedelta(weeks=steps)
    if frequency is Frequency.MONTHLY:
        return add_months(dt, steps)
    if frequency is Frequency.QUARTERLY:
        return add_months(dt, steps * 3)
    if frequency is Frequency.YEARLY:
        return add_months(dt, steps * 12)
    raise ValueError(f"Unsupported frequency: {frequency!r}")


def infer_frequency(timestamps: Sequence[datetime]) -> Frequency:
    """Infer the dominant ``Frequency`` from an ordered or unordered sequence."""
    if len(timestamps) < 2:
        return Frequency.IRREGULAR
    ordered = sorted(set(timestamps))
    if len(ordered) < 2:
        return Frequency.IRREGULAR
    deltas_hours = [
        (ordered[i] - ordered[i - 1]).total_seconds() / 3600.0 for i in range(1, len(ordered))
    ]
    deltas_hours.sort()
    mid = len(deltas_hours) // 2
    median_hours = deltas_hours[mid] if len(deltas_hours) % 2 else (
        deltas_hours[mid - 1] + deltas_hours[mid]
    ) / 2.0

    if 0.8 <= median_hours <= 1.2:
        return Frequency.HOURLY
    days = median_hours / 24.0
    if 0.9 <= days <= 1.1:
        has_weekend = any(ts.weekday() >= 5 for ts in ordered)
        return Frequency.DAILY if has_weekend else Frequency.BUSINESS_DAILY
    if 6.5 <= days <= 7.5:
        return Frequency.WEEKLY
    if 27.0 <= days <= 32.0:
        return Frequency.MONTHLY
    if 88.0 <= days <= 95.0:
        return Frequency.QUARTERLY
    if 360.0 <= days <= 370.0:
        return Frequency.YEARLY
    return Frequency.IRREGULAR


def generate_date_grid(
    start: datetime,
    end: datetime,
    frequency: Frequency,
    *,
    max_steps: int = 100_000,
) -> list[datetime]:
    """Generate an inclusive timestamp grid from ``start`` to ``end``."""
    if end < start:
        return []
    grid: list[datetime] = []
    current = start
    if frequency is Frequency.BUSINESS_DAILY and current.weekday() >= 5:
        current = step_timestamp(current, Frequency.BUSINESS_DAILY, 1)
    while current <= end:
        grid.append(current)
        if len(grid) >= max_steps:
            break
        current = step_timestamp(current, frequency, 1)
    return grid


def find_missing_timestamps(
    timestamps: Sequence[datetime],
    frequency: Frequency | None = None,
) -> list[datetime]:
    """Identify expected grid timestamps absent from ``timestamps``."""
    if len(timestamps) < 2:
        return []
    ordered = sorted(set(timestamps))
    freq = frequency or infer_frequency(ordered)
    if freq is Frequency.IRREGULAR:
        return []
    expected = generate_date_grid(ordered[0], ordered[-1], freq)
    present = set(ordered)
    return [ts for ts in expected if ts not in present]


def align_series(
    series_list: Sequence[TimeSeries],
    *,
    fill_value: float | None = None,
) -> tuple[list[datetime], dict[str, list[float | None]]]:
    """Align multiple ``TimeSeries`` onto the sorted union of their timestamps."""
    all_ts = sorted({pt.timestamp for ts in series_list for pt in ts.points})
    aligned: dict[str, list[float | None]] = {}
    for ts in series_list:
        lookup = {pt.timestamp: pt.value for pt in ts.points}
        aligned[ts.name] = [lookup.get(t, fill_value) for t in all_ts]
    return all_ts, aligned


def ensure_finite(value: float, name: str = "value") -> float:
    """Validate that ``value`` is neither NaN nor infinite."""
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return float(value)


def ensure_positive(value: float, name: str = "value", *, allow_zero: bool = False) -> float:
    """Validate that ``value`` is positive (or non-negative if ``allow_zero``)."""
    ensure_finite(value, name)
    if allow_zero:
        if value < 0:
            raise ValueError(f"{name} must be >= 0, got {value}")
    elif value <= 0:
        raise ValueError(f"{name} must be > 0, got {value}")
    return float(value)


def ensure_non_empty(items: Sequence[T], name: str = "sequence") -> Sequence[T]:
    """Raise ``ValueError`` when ``items`` is empty."""
    if not items:
        raise ValueError(f"{name} must not be empty")
    return items


def clamp(value: float, minimum: float, maximum: float) -> float:
    """Clamp ``value`` into the closed interval ``[minimum, maximum]``."""
    if minimum > maximum:
        raise ValueError(f"minimum ({minimum}) cannot exceed maximum ({maximum})")
    return max(minimum, min(maximum, value))


def safe_div(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Divide ``numerator`` by ``denominator``, returning ``default`` if zero."""
    if denominator == 0.0:
        return default
    return numerator / denominator


def chunked(iterable: Iterable[T], size: int) -> Iterator[list[T]]:
    """Yield consecutive lists of up to ``size`` items from ``iterable``."""
    if size < 1:
        raise ValueError(f"chunk size must be >= 1, got {size}")
    batch: list[T] = []
    for item in iterable:
        batch.append(item)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge two mappings without mutating either input."""
    result = dict(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], Mapping) and isinstance(value, Mapping):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def flatten_dict(mapping: Mapping[str, Any], *, sep: str = ".", prefix: str = "") -> dict[str, Any]:
    """Flatten a nested mapping into single-level dotted keys."""
    flat: dict[str, Any] = {}
    for key, value in mapping.items():
        full_key = f"{prefix}{sep}{key}" if prefix else str(key)
        if isinstance(value, Mapping):
            flat.update(flatten_dict(value, sep=sep, prefix=full_key))
        else:
            flat[full_key] = value
    return flat


__all__ = [
    "add_months",
    "align_series",
    "chunked",
    "clamp",
    "deep_merge",
    "ensure_finite",
    "ensure_non_empty",
    "ensure_positive",
    "find_missing_timestamps",
    "flatten_dict",
    "generate_date_grid",
    "infer_frequency",
    "parse_timestamp",
    "safe_div",
    "step_timestamp",
]
