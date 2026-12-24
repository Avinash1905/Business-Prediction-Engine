"""Lightweight stationarity diagnostic report for business time series."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Sequence


@dataclass(frozen=True)
class StationarityReport:
    """Diagnostic summary assessing mean stability, variance stability, and trend."""

    n_obs: int
    window_means: List[float]
    window_stds: List[float]
    mean_drift_ratio: float
    variance_ratio: float
    lag1_autocorr: float
    linear_trend_slope: float
    likely_stationary: bool
    recommendations: List[str]


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    """Compute sample mean and standard deviation."""
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    mean = sum(values) / n
    var = sum((x - mean) ** 2 for x in values) / max(n - 1, 1)
    return mean, math.sqrt(var)


def _lag1_autocorrelation(values: Sequence[float]) -> float:
    """Compute lag-1 Pearson autocorrelation."""
    n = len(values)
    if n < 3:
        return 0.0
    mean, _ = _mean_std(values)
    denom = sum((x - mean) ** 2 for x in values)
    if denom < 1e-12:
        return 0.0
    num = sum((values[i] - mean) * (values[i - 1] - mean) for i in range(1, n))
    return max(-1.0, min(1.0, num / denom))


def _ols_slope(values: Sequence[float]) -> float:
    """Compute linear trend slope against index 0..n-1."""
    n = len(values)
    if n < 2:
        return 0.0
    mx = (n - 1) / 2.0
    my = sum(values) / n
    sxx = sum((i - mx) ** 2 for i in range(n))
    if sxx < 1e-12:
        return 0.0
    sxy = sum((i - mx) * (y - my) for i, y in enumerate(values))
    return sxy / sxx


def analyze_stationarity(
    series: Sequence[float],
    windows: int = 3,
) -> StationarityReport:
    """Assess mean, variance, trend, and autocorrelation stability across windows."""
    if windows < 2:
        raise ValueError("windows must be >= 2")
    if len(series) < windows * 2:
        raise ValueError("series is too short for requested number of windows")

    chunk_size = len(series) // windows
    w_means: List[float] = []
    w_stds: List[float] = []
    for idx in range(windows):
        start = idx * chunk_size
        end = len(series) if idx == windows - 1 else start + chunk_size
        m, s = _mean_std(series[start:end])
        w_means.append(round(m, 4))
        w_stds.append(round(s, 4))

    _, global_std = _mean_std(series)
    mean_spread = max(w_means) - min(w_means)
    mean_drift_ratio = mean_spread / max(global_std, 1e-9)

    min_std = max(min(w_stds), 1e-9)
    variance_ratio = max(w_stds) / min_std
    lag1 = _lag1_autocorrelation(series)
    slope = _ols_slope(series)

    recommendations: List[str] = []
    if mean_drift_ratio > 1.2 or abs(slope) * len(series) > max(global_std, 1e-6) * 1.5:
        recommendations.append("Apply first-order differencing or detrending before AR modeling.")
    if variance_ratio > 2.5:
        recommendations.append("Consider log or Box-Cox variance-stabilizing transformation.")
    if lag1 > 0.85:
        recommendations.append("High lag-1 persistence detected; check for unit root / non-stationarity.")

    stationary = len(recommendations) == 0
    if stationary:
        recommendations.append("Series exhibits stable mean and variance across split windows.")

    return StationarityReport(
        n_obs=len(series),
        window_means=w_means,
        window_stds=w_stds,
        mean_drift_ratio=round(mean_drift_ratio, 4),
        variance_ratio=round(variance_ratio, 4),
        lag1_autocorr=round(lag1, 4),
        linear_trend_slope=round(slope, 6),
        likely_stationary=stationary,
        recommendations=recommendations,
    )
