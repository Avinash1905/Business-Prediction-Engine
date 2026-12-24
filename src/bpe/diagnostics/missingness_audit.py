"""Missingness audit identifying null rates, streaks, and co-missing patterns."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Sequence, Tuple


@dataclass(frozen=True)
class ColumnMissingStats:
    """Missingness metrics for a single dataset column."""

    column: str
    total_rows: int
    missing_count: int
    missing_ratio: float
    longest_null_streak: int
    severity: str


@dataclass
class MissingnessAuditReport:
    """Dataset-wide missingness summary including complete-case ratio."""

    total_rows: int
    complete_row_ratio: float
    columns: List[ColumnMissingStats] = field(default_factory=list)
    high_missing_columns: List[str] = field(default_factory=list)
    co_missing_pairs: List[Tuple[str, str, int]] = field(default_factory=list)


def _is_missing(value: object) -> bool:
    """Classify None, empty/whitespace string, and NaN/Inf as missing."""
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == "" or value.strip().lower() in ("null", "none", "nan", "na")
    if isinstance(value, float):
        return not math.isfinite(value)
    return False


def _longest_streak(flags: Sequence[bool]) -> int:
    """Compute longest consecutive run of True values."""
    best = 0
    current = 0
    for flag in flags:
        if flag:
            current += 1
            if current > best:
                best = current
        else:
            current = 0
    return best


def _classify_severity(ratio: float, warn_threshold: float, critical_threshold: float) -> str:
    """Assign ok/warning/critical severity based on missing fraction."""
    if ratio >= critical_threshold:
        return "critical"
    if ratio >= warn_threshold:
        return "warning"
    return "ok"


def audit_missingness(
    rows: Sequence[Mapping[str, object]],
    columns: Sequence[str] | None = None,
    warn_threshold: float = 0.05,
    critical_threshold: float = 0.25,
) -> MissingnessAuditReport:
    """Audit column missingness, null streaks, complete cases, and co-missingness."""
    if not rows:
        return MissingnessAuditReport(total_rows=0, complete_row_ratio=0.0)

    cols = list(columns) if columns is not None else sorted({str(k) for r in rows for k in r.keys()})
    n_rows = len(rows)
    null_masks: Dict[str, List[bool]] = {col: [] for col in cols}
    complete_rows = 0

    for row in rows:
        row_missing = False
        for col in cols:
            miss = _is_missing(row.get(col))
            null_masks[col].append(miss)
            if miss:
                row_missing = True
        if not row_missing:
            complete_rows += 1

    col_stats: List[ColumnMissingStats] = []
    high_cols: List[str] = []
    for col in cols:
        mask = null_masks[col]
        miss_count = sum(mask)
        ratio = miss_count / float(n_rows)
        streak = _longest_streak(mask)
        severity = _classify_severity(ratio, warn_threshold, critical_threshold)
        if severity != "ok":
            high_cols.append(col)
        col_stats.append(
            ColumnMissingStats(
                column=col,
                total_rows=n_rows,
                missing_count=miss_count,
                missing_ratio=round(ratio, 4),
                longest_null_streak=streak,
                severity=severity,
            )
        )

    col_stats.sort(key=lambda item: item.missing_ratio, reverse=True)

    co_pairs: List[Tuple[str, str, int]] = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            a, b = cols[i], cols[j]
            joint = sum(1 for ma, mb in zip(null_masks[a], null_masks[b]) if ma and mb)
            if joint >= 2:
                co_pairs.append((a, b, joint))
    co_pairs.sort(key=lambda item: item[2], reverse=True)

    return MissingnessAuditReport(
        total_rows=n_rows,
        complete_row_ratio=round(complete_rows / float(n_rows), 4),
        columns=col_stats,
        high_missing_columns=high_cols,
        co_missing_pairs=co_pairs[:10],
    )
