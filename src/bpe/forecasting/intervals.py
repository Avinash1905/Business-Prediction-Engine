"""Bootstrap, parametric, and conformal prediction intervals for forecasters."""

from __future__ import annotations

import copy
import math
import random
from statistics import NormalDist
from typing import Callable, Sequence

from bpe.forecasting.baselines import (
    Forecaster,
    ForecastResult,
    validate_horizon,
    validate_series,
)


def quantile(values: Sequence[float], q: float) -> float:
    """Linearly interpolated empirical quantile for ``q`` in [0, 1]."""
    if not values:
        raise ValueError("values must be non-empty")
    if not (0.0 <= q <= 1.0):
        raise ValueError(f"q must be in [0, 1], got {q}")
    ordered = sorted(float(v) for v in values)
    pos = q * (len(ordered) - 1)
    low = int(math.floor(pos))
    high = min(len(ordered) - 1, low + 1)
    frac = pos - low
    return ordered[low] * (1.0 - frac) + ordered[high] * frac


def _validate_level(level: float) -> float:
    if not (0.0 < level < 1.0):
        raise ValueError(f"level must be strictly between 0 and 1, got {level}")
    return level


def empirical_coverage(
    actuals: Sequence[float], lower: Sequence[float], upper: Sequence[float]
) -> float:
    """Fraction of actual observations lying inside ``[lower, upper]``."""
    if not (len(actuals) == len(lower) == len(upper)) or not actuals:
        raise ValueError("actuals, lower, and upper must be non-empty and equal length")
    covered = sum(1 for y, lo, hi in zip(actuals, lower, upper) if lo <= y <= hi)
    return covered / len(actuals)


def winkler_score(
    actuals: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
    level: float = 0.9,
) -> float:
    """Mean Winkler interval score (lower is better; penalizes width and misses)."""
    _validate_level(level)
    if not (len(actuals) == len(lower) == len(upper)) or not actuals:
        raise ValueError("actuals, lower, and upper must be non-empty and equal length")
    alpha = 1.0 - level
    scores: list[float] = []
    for y, lo, hi in zip(actuals, lower, upper):
        width = hi - lo
        if y < lo:
            scores.append(width + (2.0 / alpha) * (lo - y))
        elif y > hi:
            scores.append(width + (2.0 / alpha) * (y - hi))
        else:
            scores.append(width)
    return math.fsum(scores) / len(scores)


def parametric_intervals(
    result: ForecastResult,
    residuals: Sequence[float],
    level: float = 0.9,
) -> ForecastResult:
    """Attach Gaussian random-walk-scaled prediction intervals to ``result``."""
    _validate_level(level)
    finite = [float(r) for r in residuals if math.isfinite(r)]
    if len(finite) < 2:
        raise ValueError("Need at least 2 finite residuals for parametric intervals")
    mean_r = math.fsum(finite) / len(finite)
    sigma = math.sqrt(math.fsum((r - mean_r) ** 2 for r in finite) / (len(finite) - 1))
    z = NormalDist().inv_cdf(0.5 + level / 2.0)

    lower: list[float] = []
    upper: list[float] = []
    for step, pred in enumerate(result.point, start=1):
        half_width = z * sigma * math.sqrt(step)
        lower.append(pred - half_width)
        upper.append(pred + half_width)

    meta = dict(result.metadata)
    meta.update({"interval_method": "parametric_gaussian", "level": level, "sigma": sigma})
    return ForecastResult(
        point=list(result.point),
        horizon=result.horizon,
        model_name=result.model_name,
        lower=lower,
        upper=upper,
        fitted=result.fitted,
        metadata=meta,
    )


def bootstrap_intervals(
    result: ForecastResult,
    residuals: Sequence[float],
    level: float = 0.9,
    n_samples: int = 1000,
    block_size: int = 1,
    seed: int = 42,
) -> ForecastResult:
    """Build prediction intervals via i.i.d. or moving-block residual bootstrap."""
    _validate_level(level)
    if n_samples < 50:
        raise ValueError(f"n_samples must be >= 50, got {n_samples}")
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")
    finite = [float(r) for r in residuals if math.isfinite(r)]
    if len(finite) < block_size:
        raise ValueError("Insufficient finite residuals for requested block_size")

    mean_r = math.fsum(finite) / len(finite)
    centered = [r - mean_r for r in finite]
    rng = random.Random(seed)
    h = result.horizon
    paths: list[list[float]] = [[] for _ in range(h)]
    n_res = len(centered)
    max_start = max(0, n_res - block_size)

    for _ in range(n_samples):
        sampled: list[float] = []
        while len(sampled) < h:
            start = rng.randint(0, max_start)
            sampled.extend(centered[start : start + block_size])
        cum_noise = 0.0
        for step in range(h):
            cum_noise += sampled[step]
            paths[step].append(result.point[step] + cum_noise)

    alpha_half = (1.0 - level) / 2.0
    lower = [quantile(paths[step], alpha_half) for step in range(h)]
    upper = [quantile(paths[step], 1.0 - alpha_half) for step in range(h)]

    meta = dict(result.metadata)
    meta.update(
        {
            "interval_method": "bootstrap",
            "level": level,
            "n_samples": n_samples,
            "block_size": block_size,
        }
    )
    return ForecastResult(
        point=list(result.point),
        horizon=h,
        model_name=result.model_name,
        lower=lower,
        upper=upper,
        fitted=result.fitted,
        metadata=meta,
    )


def conformal_intervals(
    model_factory: Callable[[], Forecaster],
    series: Sequence[float],
    horizon: int,
    level: float = 0.9,
    min_train_size: int | None = None,
    max_origins: int = 30,
) -> ForecastResult:
    """Compute rolling split-conformal prediction intervals for a forecaster."""
    _validate_level(level)
    h = validate_horizon(horizon)
    values = validate_series(series, min_length=h + 4)

    n = len(values)
    start_train = min_train_size if min_train_size is not None else max(4, n // 2)
    last_origin = n - h
    if start_train > last_origin:
        raise ValueError(
            f"series length {n} is too short for min_train_size={start_train} and horizon={h}"
        )

    origins = list(range(start_train, last_origin + 1))
    if len(origins) > max_origins:
        stride = max(1, len(origins) // max_origins)
        origins = origins[-max_origins * stride :][::stride]

    nonconformity: list[list[float]] = [[] for _ in range(h)]
    for origin in origins:
        model = model_factory()
        fc = model.fit_predict(values[:origin], h)
        for step in range(h):
            err = abs(values[origin + step] - fc.point[step])
            nonconformity[step].append(err)

    final_model = model_factory()
    final_fc = final_model.fit_predict(values, h)

    alpha = 1.0 - level
    lower: list[float] = []
    upper: list[float] = []
    radii: list[float] = []
    for step in range(h):
        scores = nonconformity[step]
        m = len(scores)
        adj_q = min(1.0, math.ceil((1.0 - alpha) * (m + 1)) / m)
        radius = quantile(scores, adj_q)
        radii.append(radius)
        lower.append(final_fc.point[step] - radius)
        upper.append(final_fc.point[step] + radius)

    meta = copy.deepcopy(final_fc.metadata)
    meta.update(
        {
            "interval_method": "conformal_rolling",
            "level": level,
            "n_origins": len(origins),
            "conformal_radii": radii,
        }
    )
    return ForecastResult(
        point=list(final_fc.point),
        horizon=h,
        model_name=final_fc.model_name,
        lower=lower,
        upper=upper,
        fitted=final_fc.fitted,
        metadata=meta,
    )
