"""KPI anomaly detection and early-warning alert evaluation."""

from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import median
from typing import Dict, List, Sequence


@dataclass(frozen=True)
class KPIAlert:
    """Detected KPI anomaly with baseline context and alert severity."""

    metric: str
    index: int
    value: float
    baseline: float
    deviation: float
    score: float
    direction: str
    severity: str
    method: str
    message: str


@dataclass(frozen=True)
class ThresholdRule:
    """Business SLA rule specifying acceptable bounds for a KPI."""

    metric: str
    min_value: float | None = None
    max_value: float | None = None
    warning_margin_pct: float = 0.05
    severity: str = "high"


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    n = len(values)
    mean = sum(values) / n
    var = sum((x - mean) ** 2 for x in values) / max(1, n - 1)
    return mean, math.sqrt(var)


def _severity_from_score(score: float, warn: float, crit: float) -> str:
    abs_score = abs(score)
    if abs_score >= crit:
        return "critical"
    if abs_score >= warn:
        return "warning"
    return "info"


def detect_rolling_zscore(
    metric: str,
    values: Sequence[float],
    window: int = 14,
    z_warning: float = 2.5,
    z_critical: float = 3.5,
) -> List[KPIAlert]:
    """Detect KPI spikes/drops using trailing rolling mean and sample std."""
    if window < 2:
        raise ValueError("window must be at least 2")
    if not (0.0 < z_warning < z_critical):
        raise ValueError("require 0 < z_warning < z_critical")

    alerts: List[KPIAlert] = []
    for idx in range(window, len(values)):
        hist = values[idx - window : idx]
        mean, std = _mean_std(hist)
        val = values[idx]
        if std <= 1e-12:
            if abs(val - mean) > 1e-12:
                direction = "high" if val > mean else "low"
                alerts.append(
                    KPIAlert(
                        metric=metric,
                        index=idx,
                        value=val,
                        baseline=mean,
                        deviation=val - mean,
                        score=math.inf if val > mean else -math.inf,
                        direction=direction,
                        severity="critical",
                        method="rolling_zscore",
                        message=f"{metric} stepped away from flat baseline {mean:.4g} to {val:.4g}",
                    )
                )
            continue

        z = (val - mean) / std
        if abs(z) >= z_warning:
            direction = "high" if z > 0.0 else "low"
            severity = _severity_from_score(z, z_warning, z_critical)
            alerts.append(
                KPIAlert(
                    metric=metric,
                    index=idx,
                    value=val,
                    baseline=mean,
                    deviation=val - mean,
                    score=z,
                    direction=direction,
                    severity=severity,
                    method="rolling_zscore",
                    message=f"{metric} z-score {z:.2f} ({direction}) at index {idx}",
                )
            )
    return alerts


def detect_mad_anomalies(
    metric: str,
    values: Sequence[float],
    threshold: float = 3.5,
    critical_threshold: float = 5.0,
) -> List[KPIAlert]:
    """Detect outliers via modified z-score using median absolute deviation (MAD)."""
    if len(values) < 3:
        return []
    med = median(values)
    abs_devs = [abs(x - med) for x in values]
    mad = median(abs_devs)
    if mad <= 1e-12:
        return []

    alerts: List[KPIAlert] = []
    for idx, val in enumerate(values):
        mod_z = 0.6745 * (val - med) / mad
        if abs(mod_z) >= threshold:
            direction = "high" if mod_z > 0.0 else "low"
            severity = _severity_from_score(mod_z, threshold, critical_threshold)
            alerts.append(
                KPIAlert(
                    metric=metric,
                    index=idx,
                    value=val,
                    baseline=med,
                    deviation=val - med,
                    score=mod_z,
                    direction=direction,
                    severity=severity,
                    method="mad",
                    message=f"{metric} modified z-score {mod_z:.2f} ({direction}) at index {idx}",
                )
            )
    return alerts


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    pos = (len(sorted_vals) - 1) * pct
    low = int(pos)
    high = min(len(sorted_vals) - 1, low + 1)
    frac = pos - low
    return sorted_vals[low] * (1.0 - frac) + sorted_vals[high] * frac


def detect_iqr_anomalies(
    metric: str,
    values: Sequence[float],
    multiplier: float = 1.5,
) -> List[KPIAlert]:
    """Detect anomalies outside Tukey IQR fences ``[Q1 - k*IQR, Q3 + k*IQR]``."""
    if len(values) < 4:
        return []
    if multiplier <= 0.0:
        raise ValueError("multiplier must be positive")
    svals = sorted(values)
    q1 = _percentile(svals, 0.25)
    q3 = _percentile(svals, 0.75)
    iqr = q3 - q1
    if iqr <= 1e-12:
        return []
    lower = q1 - multiplier * iqr
    upper = q3 + multiplier * iqr
    med = _percentile(svals, 0.50)

    alerts: List[KPIAlert] = []
    for idx, val in enumerate(values):
        if val < lower or val > upper:
            direction = "high" if val > upper else "low"
            dist = (val - upper) / iqr if val > upper else (val - lower) / iqr
            severity = "critical" if abs(dist) >= 1.5 else "warning"
            alerts.append(
                KPIAlert(
                    metric=metric,
                    index=idx,
                    value=val,
                    baseline=med,
                    deviation=val - med,
                    score=dist,
                    direction=direction,
                    severity=severity,
                    method="iqr",
                    message=f"{metric} value {val:.4g} breached IQR fence [{lower:.4g}, {upper:.4g}]",
                )
            )
    return alerts


def detect_ewma_control_breaches(
    metric: str,
    values: Sequence[float],
    alpha: float = 0.25,
    l_factor: float = 3.0,
    warmup: int = 10,
) -> List[KPIAlert]:
    """Detect sustained drifts using an EWMA statistical process control chart."""
    if not (0.0 < alpha <= 1.0):
        raise ValueError("alpha must be in (0, 1]")
    if warmup < 2 or len(values) <= warmup:
        return []

    mu, sigma = _mean_std(values[:warmup])
    if sigma <= 1e-12:
        return []

    ewma = mu
    alerts: List[KPIAlert] = []
    for t_offset, val in enumerate(values[warmup:], start=1):
        idx = warmup + t_offset - 1
        ewma = alpha * val + (1.0 - alpha) * ewma
        scale = math.sqrt((alpha / (2.0 - alpha)) * (1.0 - (1.0 - alpha) ** (2 * t_offset)))
        limit = l_factor * sigma * scale
        if abs(ewma - mu) > limit:
            direction = "high" if ewma > mu else "low"
            ratio = (ewma - mu) / max(1e-12, sigma * scale)
            alerts.append(
                KPIAlert(
                    metric=metric,
                    index=idx,
                    value=val,
                    baseline=mu,
                    deviation=ewma - mu,
                    score=ratio,
                    direction=direction,
                    severity="warning" if abs(ratio) < l_factor * 1.4 else "critical",
                    method="ewma_spc",
                    message=f"{metric} EWMA drift {ewma:.4g} vs target {mu:.4g} ({direction})",
                )
            )
    return alerts


def evaluate_threshold_rule(
    rule: ThresholdRule,
    current_value: float,
    index: int = 0,
) -> KPIAlert | None:
    """Evaluate a hard or early-warning SLA threshold against a current KPI reading."""
    if rule.min_value is not None:
        if current_value < rule.min_value:
            return KPIAlert(
                metric=rule.metric,
                index=index,
                value=current_value,
                baseline=rule.min_value,
                deviation=current_value - rule.min_value,
                score=-1.0,
                direction="low",
                severity="critical",
                method="threshold",
                message=f"{rule.metric} breached minimum SLA {rule.min_value:.4g}",
            )
        warn_low = rule.min_value * (1.0 + rule.warning_margin_pct)
        if rule.min_value > 0.0 and current_value < warn_low:
            return KPIAlert(
                metric=rule.metric,
                index=index,
                value=current_value,
                baseline=rule.min_value,
                deviation=current_value - warn_low,
                score=-0.5,
                direction="low",
                severity="warning",
                method="early_warning",
                message=f"{rule.metric} approaching minimum SLA {rule.min_value:.4g}",
            )

    if rule.max_value is not None:
        if current_value > rule.max_value:
            return KPIAlert(
                metric=rule.metric,
                index=index,
                value=current_value,
                baseline=rule.max_value,
                deviation=current_value - rule.max_value,
                score=1.0,
                direction="high",
                severity="critical",
                method="threshold",
                message=f"{rule.metric} breached maximum SLA {rule.max_value:.4g}",
            )
        warn_high = rule.max_value * (1.0 - rule.warning_margin_pct)
        if rule.max_value > 0.0 and current_value > warn_high:
            return KPIAlert(
                metric=rule.metric,
                index=index,
                value=current_value,
                baseline=rule.max_value,
                deviation=current_value - warn_high,
                score=0.5,
                direction="high",
                severity="warning",
                method="early_warning",
                message=f"{rule.metric} approaching maximum SLA {rule.max_value:.4g}",
            )
    return None


def summarize_alerts(alerts: Sequence[KPIAlert]) -> Dict[str, int]:
    """Count alerts by severity."""
    counts = {"critical": 0, "warning": 0, "info": 0}
    for alert in alerts:
        counts[alert.severity] = counts.get(alert.severity, 0) + 1
    counts["total"] = len(alerts)
    return counts
