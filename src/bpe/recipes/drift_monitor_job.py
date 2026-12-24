"""Scheduled drift monitoring job recipe producing severity-ranked alerts."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence


@dataclass(frozen=True)
class DriftPolicy:
    """Threshold configuration for feature drift alerts."""

    psi_warn: float = 0.10
    psi_critical: float = 0.25
    mean_shift_z_warn: float = 1.5
    mean_shift_z_critical: float = 2.5
    bins: int = 10


@dataclass(frozen=True)
class FeatureDriftAlert:
    """Computed drift metrics and alert severity for a single feature."""

    feature: str
    psi: float
    mean_shift_z: float
    missing_rate_delta: float
    severity: str
    message: str


@dataclass(frozen=True)
class DriftMonitorResult:
    """Job output summarizing drift status across monitored features."""

    alerts: List[FeatureDriftAlert]
    overall_status: str
    retrain_recommended: bool
    critical_features: List[str]


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    """Return mean and sample standard deviation for finite numeric values."""
    if not values:
        return 0.0, 0.0
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / max(len(values) - 1, 1)
    return mean, math.sqrt(var)


def _psi(reference: Sequence[float], current: Sequence[float], bins: int) -> float:
    """Calculate Population Stability Index between reference and current samples."""
    lo = min(min(reference), min(current))
    hi = max(max(reference), max(current))
    if math.isclose(lo, hi):
        return 0.0
    width = (hi - lo) / bins
    eps = 1e-6

    def _dist(seq: Sequence[float]) -> List[float]:
        counts = [0] * bins
        for v in seq:
            idx = min(int((v - lo) / width), bins - 1)
            counts[idx] += 1
        n = float(len(seq))
        return [max(c / n, eps) for c in counts]

    r_dist = _dist(reference)
    c_dist = _dist(current)
    return sum((c - r) * math.log(c / r) for r, c in zip(r_dist, c_dist))


def _filter_finite(values: Sequence[float | None]) -> tuple[List[float], float]:
    """Separate finite numeric values and compute missing rate."""
    if not values:
        return [], 0.0
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    missing_rate = 1.0 - (len(clean) / float(len(values)))
    return clean, missing_rate


def run_drift_monitor_recipe(
    reference: Mapping[str, Sequence[float | None]],
    current: Mapping[str, Sequence[float | None]],
    policy: DriftPolicy | None = None,
) -> DriftMonitorResult:
    """Evaluate drift across features present in both reference and current batches."""
    pol = policy or DriftPolicy()
    alerts: List[FeatureDriftAlert] = []
    critical: List[str] = []
    has_warn = False

    for name in sorted(reference):
        if name not in current:
            continue
        ref_clean, ref_miss = _filter_finite(reference[name])
        cur_clean, cur_miss = _filter_finite(current[name])
        if not ref_clean or not cur_clean:
            alerts.append(
                FeatureDriftAlert(name, 0.0, 0.0, round(cur_miss - ref_miss, 4), "critical", "All values missing")
            )
            critical.append(name)
            continue

        psi_val = _psi(ref_clean, cur_clean, pol.bins)
        ref_mean, ref_std = _mean_std(ref_clean)
        cur_mean, _ = _mean_std(cur_clean)
        z_shift = abs(cur_mean - ref_mean) / max(ref_std, 1e-6)
        miss_delta = cur_miss - ref_miss

        if psi_val >= pol.psi_critical or z_shift >= pol.mean_shift_z_critical or miss_delta >= 0.10:
            severity = "critical"
            msg = f"Critical drift (psi={psi_val:.3f}, z={z_shift:.2f})"
            critical.append(name)
        elif psi_val >= pol.psi_warn or z_shift >= pol.mean_shift_z_warn or miss_delta >= 0.05:
            severity = "warning"
            msg = f"Moderate drift (psi={psi_val:.3f}, z={z_shift:.2f})"
            has_warn = True
        else:
            severity = "ok"
            msg = "Stable distribution"

        alerts.append(
            FeatureDriftAlert(
                feature=name,
                psi=round(psi_val, 4),
                mean_shift_z=round(z_shift, 4),
                missing_rate_delta=round(miss_delta, 4),
                severity=severity,
                message=msg,
            )
        )

    if critical:
        overall = "critical"
    elif has_warn:
        overall = "warning"
    else:
        overall = "ok"

    return DriftMonitorResult(
        alerts=alerts,
        overall_status=overall,
        retrain_recommended=bool(critical),
        critical_features=critical,
    )
