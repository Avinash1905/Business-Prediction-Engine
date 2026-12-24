"""Validator for time-series ordering, cadence, missingness, and anomalies."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Sequence


@dataclass(frozen=True)
class TimeSeriesRules:
    """Constraint rules applied to a timestamped numeric series."""

    min_length: int = 8
    max_missing_ratio: float = 0.05
    expected_step: Optional[timedelta] = None
    allow_negative: bool = True
    require_monotonic: bool = True
    outlier_z_threshold: float = 4.0


@dataclass(frozen=True)
class SeriesIssue:
    """Single time-series data quality issue."""

    code: str
    severity: str
    index: int
    message: str


@dataclass
class TimeSeriesValidationResult:
    """Aggregate result returned by validate_timeseries."""

    ok: bool
    length: int
    missing_count: int
    gap_count: int
    outlier_indices: List[int] = field(default_factory=list)
    issues: List[SeriesIssue] = field(default_factory=list)


def _check_timestamps(
    timestamps: Sequence[datetime],
    rules: TimeSeriesRules,
) -> tuple[List[SeriesIssue], int]:
    """Validate monotonic order, duplicate timestamps, and expected cadence."""
    issues: List[SeriesIssue] = []
    gap_count = 0
    for idx in range(1, len(timestamps)):
        prev_ts = timestamps[idx - 1]
        cur_ts = timestamps[idx]
        if cur_ts == prev_ts:
            issues.append(SeriesIssue("DUPLICATE_TIMESTAMP", "error", idx, f"Duplicate timestamp {cur_ts.isoformat()}"))
        elif rules.require_monotonic and cur_ts < prev_ts:
            issues.append(SeriesIssue("OUT_OF_ORDER", "error", idx, "Timestamps must be strictly increasing"))
        elif rules.expected_step is not None and (cur_ts - prev_ts) != rules.expected_step:
            gap_count += 1
            issues.append(
                SeriesIssue(
                    "CADENCE_GAP",
                    "warning",
                    idx,
                    f"Expected step {rules.expected_step}, got {cur_ts - prev_ts}",
                )
            )
    return issues, gap_count


def _detect_outliers(values: Sequence[float | None], z_threshold: float) -> List[int]:
    """Detect extreme z-score outliers among finite numeric observations."""
    finite = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if len(finite) < 4:
        return []
    mean = sum(finite) / len(finite)
    var = sum((x - mean) ** 2 for x in finite) / max(len(finite) - 1, 1)
    std = math.sqrt(var)
    if std < 1e-9:
        return []
    outliers: List[int] = []
    for idx, val in enumerate(values):
        if val is None or not math.isfinite(float(val)):
            continue
        if abs((float(val) - mean) / std) > z_threshold:
            outliers.append(idx)
    return outliers


def validate_timeseries(
    timestamps: Sequence[datetime],
    values: Sequence[float | None],
    rules: TimeSeriesRules | None = None,
) -> TimeSeriesValidationResult:
    """Validate a paired timestamp and value series against TimeSeriesRules."""
    cfg = rules or TimeSeriesRules()
    issues: List[SeriesIssue] = []

    if len(timestamps) != len(values):
        issues.append(SeriesIssue("LENGTH_MISMATCH", "error", -1, "timestamps and values must match in length"))
        return TimeSeriesValidationResult(ok=False, length=len(values), missing_count=0, gap_count=0, issues=issues)

    n = len(values)
    if n < cfg.min_length:
        issues.append(SeriesIssue("TOO_SHORT", "error", -1, f"Length {n} is below minimum {cfg.min_length}"))

    ts_issues, gap_count = _check_timestamps(timestamps, cfg)
    issues.extend(ts_issues)

    missing_count = 0
    for idx, val in enumerate(values):
        if val is None or not math.isfinite(float(val)):
            missing_count += 1
        elif not cfg.allow_negative and float(val) < 0.0:
            issues.append(SeriesIssue("NEGATIVE_VALUE", "error", idx, f"Negative value {val} disallowed"))

    missing_ratio = (missing_count / float(n)) if n > 0 else 1.0
    if missing_ratio > cfg.max_missing_ratio:
        issues.append(
            SeriesIssue(
                "EXCESS_MISSING",
                "error",
                -1,
                f"Missing ratio {missing_ratio:.2%} exceeds limit {cfg.max_missing_ratio:.2%}",
            )
        )

    outliers = _detect_outliers(values, cfg.outlier_z_threshold)
    for idx in outliers:
        issues.append(SeriesIssue("OUTLIER_SPIKE", "warning", idx, f"Potential outlier at index {idx}"))

    has_error = any(item.severity == "error" for item in issues)
    return TimeSeriesValidationResult(
        ok=not has_error,
        length=n,
        missing_count=missing_count,
        gap_count=gap_count,
        outlier_indices=outliers,
        issues=issues,
    )
