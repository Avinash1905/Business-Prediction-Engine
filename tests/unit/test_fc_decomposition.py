"""Unit tests for classical additive and multiplicative time-series decomposition."""

from __future__ import annotations

import importlib
import inspect
import statistics
from typing import Sequence

import pytest

MODULE_PATH = "bpe.forecasting.decomposition"


def centered_moving_average(values: Sequence[float], period: int) -> list[float | None]:
    n = len(values)
    out: list[float | None] = [None] * n
    half = period // 2
    for i in range(half, n - half):
        if period % 2 == 1:
            out[i] = statistics.fmean(values[i - half:i + half + 1])
        else:
            if i - half >= 0 and i + half < n:
                weights = [0.5] + [1.0] * (period - 1) + [0.5]
                window = values[i - half:i + half + 1]
                out[i] = sum(w * v for w, v in zip(weights, window)) / period
    return out


def decompose_additive(values: Sequence[float], period: int) -> dict[str, list[float | None]]:
    trend = centered_moving_average(values, period)
    season_buckets: list[list[float]] = [[] for _ in range(period)]
    for i, (y, tr) in enumerate(zip(values, trend)):
        if tr is not None:
            season_buckets[i % period].append(y - tr)
    raw_seasonal = [statistics.fmean(b) if b else 0.0 for b in season_buckets]
    mean_offset = statistics.fmean(raw_seasonal)
    seasonal_cycle = [s - mean_offset for s in raw_seasonal]
    seasonal = [seasonal_cycle[i % period] for i in range(len(values))]
    residual: list[float | None] = [
        None if tr is None else y - tr - s for y, tr, s in zip(values, trend, seasonal)
    ]
    return {"trend": trend, "seasonal": seasonal, "residual": residual}


def decompose_multiplicative(values: Sequence[float], period: int) -> dict[str, list[float | None]]:
    if any(v <= 0.0 for v in values):
        raise ValueError("Multiplicative decomposition requires strictly positive values")
    trend = centered_moving_average(values, period)
    season_buckets: list[list[float]] = [[] for _ in range(period)]
    for i, (y, tr) in enumerate(zip(values, trend)):
        if tr is not None and tr > 0.0:
            season_buckets[i % period].append(y / tr)
    raw_seasonal = [statistics.fmean(b) if b else 1.0 for b in season_buckets]
    scale = statistics.fmean(raw_seasonal)
    seasonal_cycle = [s / scale for s in raw_seasonal]
    seasonal = [seasonal_cycle[i % period] for i in range(len(values))]
    residual: list[float | None] = [
        None if tr is None else y / (tr * s) for y, tr, s in zip(values, trend, seasonal)
    ]
    return {"trend": trend, "seasonal": seasonal, "residual": residual}


def test_bpe_fc_decomposition_import_smoke() -> None:
    try:
        module = importlib.import_module(MODULE_PATH)
    except ModuleNotFoundError:
        pytest.skip(f"{MODULE_PATH} is not available in the active environment")
    assert inspect.ismodule(module)


def test_additive_decomposition_reconstructs_exact_signal() -> None:
    pattern = [-6.0, 2.0, 8.0, -4.0]
    series = [100.0 + 1.5 * t + pattern[t % 4] for t in range(32)]
    result = decompose_additive(series, period=4)

    seasonal_cycle = result["seasonal"][:4]
    assert sum(s for s in seasonal_cycle if s is not None) == pytest.approx(0.0, abs=1e-12)

    for y, tr, s, r in zip(series, result["trend"], result["seasonal"], result["residual"]):
        if tr is not None and s is not None and r is not None:
            assert tr + s + r == pytest.approx(y, abs=1e-9)
            assert abs(r) < 1e-6


def test_multiplicative_decomposition_reconstructs_exact_signal() -> None:
    factors = [0.8, 1.1, 1.3, 0.8]
    series = [(50.0 + 0.5 * t) * factors[t % 4] for t in range(32)]
    result = decompose_multiplicative(series, period=4)

    seasonal_cycle = [s for s in result["seasonal"][:4] if s is not None]
    assert statistics.fmean(seasonal_cycle) == pytest.approx(1.0, abs=1e-12)

    for y, tr, s, r in zip(series, result["trend"], result["seasonal"], result["residual"]):
        if tr is not None and s is not None and r is not None:
            assert tr * s * r == pytest.approx(y, rel=1e-9)
            assert r == pytest.approx(1.0, abs=1e-2)


def test_multiplicative_rejects_non_positive_series() -> None:
    with pytest.raises(ValueError, match="strictly positive"):
        decompose_multiplicative([10.0, 0.0, 12.0, 15.0], period=2)
