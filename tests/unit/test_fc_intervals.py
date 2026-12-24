"""Unit tests for forecast prediction intervals, horizon widening, and coverage."""

from __future__ import annotations

import importlib
import inspect
import math
from typing import Sequence

import pytest

MODULE_PATH = "bpe.forecasting.intervals"


def gaussian_interval(point: Sequence[float], sigma: float, z: float = 1.96) -> list[tuple[float, float]]:
    if sigma < 0.0 or z <= 0.0:
        raise ValueError("sigma must be >= 0 and z > 0")
    intervals: list[tuple[float, float]] = []
    for h, yhat in enumerate(point, start=1):
        half_width = z * sigma * math.sqrt(h)
        intervals.append((yhat - half_width, yhat + half_width))
    return intervals


def conformal_quantile(abs_residuals: Sequence[float], alpha: float) -> float:
    if not abs_residuals or not (0.0 < alpha < 1.0):
        raise ValueError("Residuals must be non-empty and alpha in (0, 1)")
    ordered = sorted(abs_residuals)
    n = len(ordered)
    rank = math.ceil((n + 1) * (1.0 - alpha))
    idx = min(n - 1, max(0, rank - 1))
    return float(ordered[idx])


def empirical_coverage(actuals: Sequence[float], intervals: Sequence[tuple[float, float]]) -> float:
    if len(actuals) != len(intervals) or not actuals:
        raise ValueError("actuals and intervals must be non-empty and equally sized")
    covered = sum(lo <= y <= hi for y, (lo, hi) in zip(actuals, intervals))
    return covered / len(actuals)


def pinball_loss(actual: float, pred_quantile: float, q: float) -> float:
    if not (0.0 < q < 1.0):
        raise ValueError("quantile level q must lie in (0, 1)")
    diff = actual - pred_quantile
    return q * diff if diff >= 0.0 else (q - 1.0) * diff


def test_bpe_fc_intervals_import_smoke() -> None:
    try:
        module = importlib.import_module(MODULE_PATH)
    except ModuleNotFoundError:
        pytest.skip(f"{MODULE_PATH} is not available in the active environment")
    assert inspect.ismodule(module)


def test_gaussian_intervals_contain_point_and_widen_with_horizon() -> None:
    point = [100.0, 102.0, 105.0, 108.0]
    intervals = gaussian_interval(point, sigma=2.5, z=1.96)
    widths = [hi - lo for lo, hi in intervals]

    for yhat, (lo, hi) in zip(point, intervals):
        assert lo < yhat < hi
    assert all(widths[i] < widths[i + 1] for i in range(len(widths) - 1))
    assert widths[3] == pytest.approx(2.0 * widths[0], rel=1e-12)


def test_conformal_quantile_achieves_finite_sample_coverage() -> None:
    residuals = [0.2, 0.5, 0.7, 1.0, 1.2, 1.5, 1.8, 2.0, 2.5, 4.0]
    q_hat = conformal_quantile(residuals, alpha=0.2)
    covered = sum(r <= q_hat for r in residuals) / len(residuals)
    assert covered >= 0.8


def test_empirical_coverage_bounds() -> None:
    actuals = [10.0, 20.0, 30.0, 40.0]
    intervals = [(9.0, 11.0), (15.0, 25.0), (31.0, 35.0), (39.0, 41.0)]
    assert empirical_coverage(actuals, intervals) == pytest.approx(0.75)


def test_pinball_loss_at_median_equals_half_mae() -> None:
    for y, yhat in [(10.0, 7.0), (10.0, 13.0), (5.0, 5.0)]:
        assert pinball_loss(y, yhat, q=0.5) == pytest.approx(0.5 * abs(y - yhat))


def test_pinball_loss_asymmetry_for_upper_quantile() -> None:
    under = pinball_loss(actual=12.0, pred_quantile=10.0, q=0.9)
    over = pinball_loss(actual=8.0, pred_quantile=10.0, q=0.9)
    assert under == pytest.approx(1.8)
    assert over == pytest.approx(0.2)
    assert under > over
