"""Classical and STL-style additive/multiplicative time-series decomposition."""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Literal, Sequence

from bpe.forecasting.baselines import validate_series

DecompModel = Literal["additive", "multiplicative"]


@dataclass(frozen=True)
class DecompositionResult:
    """Output components of a seasonal-trend-residual decomposition."""

    observed: list[float]
    trend: list[float]
    seasonal: list[float]
    residual: list[float]
    period: int
    model: DecompModel
    trend_strength: float
    seasonal_strength: float

    def reconstruct(self) -> list[float]:
        """Recombine trend, seasonal, and residual components."""
        out: list[float] = []
        for t, s, r in zip(self.trend, self.seasonal, self.residual):
            if not (math.isfinite(t) and math.isfinite(s) and math.isfinite(r)):
                out.append(math.nan)
            elif self.model == "additive":
                out.append(t + s + r)
            else:
                out.append(t * s * r)
        return out


def _variance(values: Sequence[float]) -> float:
    finite = [v for v in values if math.isfinite(v)]
    if len(finite) < 2:
        return 0.0
    mean = math.fsum(finite) / len(finite)
    return math.fsum((v - mean) ** 2 for v in finite) / (len(finite) - 1)


def _compute_strengths(
    trend: Sequence[float],
    seasonal: Sequence[float],
    residual: Sequence[float],
    model: DecompModel,
) -> tuple[float, float]:
    """Compute Hyndman-Athanasopoulos trend and seasonal strength scores in [0, 1]."""
    res_var = _variance(residual)
    if model == "additive":
        tr_pair = [t + r for t, r in zip(trend, residual) if math.isfinite(t) and math.isfinite(r)]
        sr_pair = [
            s + r for s, r in zip(seasonal, residual) if math.isfinite(s) and math.isfinite(r)
        ]
    else:
        tr_pair = [t * r for t, r in zip(trend, residual) if math.isfinite(t) and math.isfinite(r)]
        sr_pair = [
            s * r for s, r in zip(seasonal, residual) if math.isfinite(s) and math.isfinite(r)
        ]

    tr_var = _variance(tr_pair)
    sr_var = _variance(sr_pair)
    trend_strength = max(0.0, 1.0 - res_var / tr_var) if tr_var > 1e-12 else 0.0
    seasonal_strength = max(0.0, 1.0 - res_var / sr_var) if sr_var > 1e-12 else 0.0
    return min(1.0, trend_strength), min(1.0, seasonal_strength)


def centered_moving_average(series: Sequence[float], period: int) -> list[float]:
    """Compute centered moving average using a 2xM window for even periods."""
    if period < 2:
        raise ValueError(f"period must be >= 2, got {period}")
    n = len(series)
    trend = [math.nan] * n
    half = period // 2
    if period % 2 == 1:
        for i in range(half, n - half):
            trend[i] = math.fsum(series[i - half : i + half + 1]) / period
    else:
        for i in range(half, n - half):
            inner = math.fsum(series[i - half + 1 : i + half])
            edges = 0.5 * (series[i - half] + series[i + half])
            trend[i] = (inner + edges) / period
    return trend


def _loess_smooth(
    y: Sequence[float],
    window: int,
    robust_weights: Sequence[float] | None = None,
) -> list[float]:
    """1D tricube-weighted local linear regression (LOESS) smoother."""
    n = len(y)
    if n == 0:
        return []
    k = max(2, min(n, window))
    weights_base = robust_weights if robust_weights is not None else [1.0] * n
    smoothed: list[float] = []

    for x0 in range(n):
        dists = sorted((abs(i - x0), i) for i in range(n))
        neighbors = dists[:k]
        max_dist = max(d for d, _ in neighbors)
        if max_dist <= 0.0:
            smoothed.append(y[x0])
            continue

        sw = swx = swy = swxx = swxy = 0.0
        for d, idx in neighbors:
            u = d / (max_dist + 1e-12)
            tricube = (1.0 - u**3) ** 3 if u < 1.0 else 0.0
            w = tricube * weights_base[idx]
            dx = float(idx - x0)
            yi = y[idx]
            sw += w
            swx += w * dx
            swy += w * yi
            swxx += w * dx * dx
            swxy += w * dx * yi

        denom = sw * swxx - swx * swx
        if abs(denom) < 1e-12 or sw < 1e-12:
            smoothed.append(swy / sw if sw > 1e-12 else y[x0])
        else:
            intercept = (swxx * swy - swx * swxy) / denom
            smoothed.append(intercept)
    return smoothed


def _extrapolate_edges(values: list[float]) -> list[float]:
    """Fill leading/trailing NaNs with nearest finite value."""
    out = list(values)
    finite_idx = [i for i, v in enumerate(out) if math.isfinite(v)]
    if not finite_idx:
        return [0.0 for _ in out]
    first, last = finite_idx[0], finite_idx[-1]
    for i in range(first):
        out[i] = out[first]
    for i in range(last + 1, len(out)):
        out[i] = out[last]
    return out


class ClassicalDecomposition:
    """Classical moving-average decomposition (additive or multiplicative)."""

    def __init__(
        self,
        period: int,
        model: DecompModel = "additive",
        extrapolate_trend: bool = False,
    ) -> None:
        if period < 2:
            raise ValueError(f"period must be >= 2, got {period}")
        if model not in ("additive", "multiplicative"):
            raise ValueError(f"model must be 'additive' or 'multiplicative', got {model!r}")
        self.period = period
        self.model: DecompModel = model
        self.extrapolate_trend = extrapolate_trend

    def decompose(self, series: Sequence[float]) -> DecompositionResult:
        """Separate ``series`` into trend, seasonal, and residual components."""
        values = validate_series(series, min_length=2 * self.period)
        if self.model == "multiplicative" and any(v <= 0.0 for v in values):
            raise ValueError("multiplicative decomposition requires strictly positive values")

        trend = centered_moving_average(values, self.period)
        if self.extrapolate_trend:
            trend = _extrapolate_edges(trend)

        n = len(values)
        m = self.period
        detrended = [math.nan] * n
        for i in range(n):
            if math.isfinite(trend[i]):
                if self.model == "additive":
                    detrended[i] = values[i] - trend[i]
                else:
                    detrended[i] = values[i] / trend[i] if abs(trend[i]) > 1e-12 else math.nan

        pattern: list[float] = []
        for j in range(m):
            bucket = [detrended[i] for i in range(j, n, m) if math.isfinite(detrended[i])]
            if not bucket:
                pattern.append(0.0 if self.model == "additive" else 1.0)
            else:
                pattern.append(math.fsum(bucket) / len(bucket))

        if self.model == "additive":
            center = math.fsum(pattern) / m
            pattern = [p - center for p in pattern]
        else:
            center = math.fsum(pattern) / m
            safe_center = center if abs(center) > 1e-12 else 1.0
            pattern = [p / safe_center for p in pattern]

        seasonal = [pattern[i % m] for i in range(n)]
        residual = [math.nan] * n
        for i in range(n):
            if math.isfinite(trend[i]):
                if self.model == "additive":
                    residual[i] = values[i] - trend[i] - seasonal[i]
                else:
                    denom = trend[i] * seasonal[i]
                    residual[i] = values[i] / denom if abs(denom) > 1e-12 else math.nan

        t_str, s_str = _compute_strengths(trend, seasonal, residual, self.model)
        return DecompositionResult(
            observed=values,
            trend=trend,
            seasonal=seasonal,
            residual=residual,
            period=m,
            model=self.model,
            trend_strength=t_str,
            seasonal_strength=s_str,
        )


class STLStyleDecomposition:
    """Iterative STL-like decomposition using LOESS smoothing and bisquare robustness."""

    def __init__(
        self,
        period: int,
        seasonal_window: int | None = None,
        trend_window: int | None = None,
        inner_iterations: int = 2,
        outer_iterations: int = 2,
    ) -> None:
        if period < 2:
            raise ValueError(f"period must be >= 2, got {period}")
        self.period = period
        s_win = seasonal_window if seasonal_window is not None else max(7, period | 1)
        self.seasonal_window = s_win if s_win % 2 == 1 else s_win + 1
        default_t = int(math.ceil(1.5 * period / (1.0 - 1.5 / self.seasonal_window)))
        t_win = trend_window if trend_window is not None else max(3, default_t)
        self.trend_window = t_win if t_win % 2 == 1 else t_win + 1
        self.inner_iterations = max(1, inner_iterations)
        self.outer_iterations = max(1, outer_iterations)

    def decompose(self, series: Sequence[float]) -> DecompositionResult:
        """Perform additive STL-style decomposition on ``series``."""
        values = validate_series(series, min_length=2 * self.period)
        n = len(values)
        m = self.period

        trend = [0.0] * n
        seasonal = [0.0] * n
        robust_weights = [1.0] * n

        for _ in range(self.outer_iterations):
            for _ in range(self.inner_iterations):
                detrended = [values[i] - trend[i] for i in range(n)]
                raw_seasonal = [0.0] * n
                for phase in range(m):
                    idxs = list(range(phase, n, m))
                    sub = [detrended[i] for i in idxs]
                    sub_w = [robust_weights[i] for i in idxs]
                    smoothed_sub = _loess_smooth(sub, self.seasonal_window, sub_w)
                    for idx, val in zip(idxs, smoothed_sub):
                        raw_seasonal[idx] = val

                # Remove low-frequency drift from seasonal component.
                low_pass = centered_moving_average(raw_seasonal, m)
                low_pass = _extrapolate_edges(low_pass)
                seasonal = [raw_seasonal[i] - low_pass[i] for i in range(n)]

                deseasonalized = [values[i] - seasonal[i] for i in range(n)]
                trend = _loess_smooth(deseasonalized, self.trend_window, robust_weights)

            residual = [values[i] - trend[i] - seasonal[i] for i in range(n)]
            abs_res = [abs(r) for r in residual]
            scale = 6.0 * float(statistics.median(abs_res))
            if scale <= 1e-12:
                robust_weights = [1.0] * n
            else:
                robust_weights = [
                    (1.0 - (ar / scale) ** 2) ** 2 if ar < scale else 0.0 for ar in abs_res
                ]

        residual = [values[i] - trend[i] - seasonal[i] for i in range(n)]
        t_str, s_str = _compute_strengths(trend, seasonal, residual, "additive")
        return DecompositionResult(
            observed=values,
            trend=trend,
            seasonal=seasonal,
            residual=residual,
            period=m,
            model="additive",
            trend_strength=t_str,
            seasonal_strength=s_str,
        )
