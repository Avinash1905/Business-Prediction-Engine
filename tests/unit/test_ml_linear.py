"""Unit tests for linear and Ridge regression analytical invariants."""

from __future__ import annotations

import importlib
import inspect
import math
import statistics
from typing import Sequence

import pytest

MODULE_PATH = "bpe.ml.linear"


def fit_simple_ols(x: Sequence[float], y: Sequence[float]) -> tuple[float, float]:
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("x and y must have matching length >= 2")
    mx = statistics.fmean(x)
    my = statistics.fmean(y)
    cov = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y))
    var = sum((xi - mx) ** 2 for xi in x)
    if var < 1e-12:
        raise ValueError("Feature variance must be positive")
    slope = cov / var
    intercept = my - slope * mx
    return intercept, slope


def fit_simple_ridge(x: Sequence[float], y: Sequence[float], lam: float) -> tuple[float, float]:
    if lam < 0.0:
        raise ValueError("Regularization strength lam must be >= 0")
    mx = statistics.fmean(x)
    my = statistics.fmean(y)
    cov = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y))
    var = sum((xi - mx) ** 2 for xi in x)
    slope = cov / (var + lam)
    intercept = my - slope * mx
    return intercept, slope


def r2_score(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    my = statistics.fmean(y_true)
    ss_tot = sum((y - my) ** 2 for y in y_true)
    ss_res = sum((y - yh) ** 2 for y, yh in zip(y_true, y_pred))
    return 1.0 if ss_tot < 1e-12 else 1.0 - ss_res / ss_tot


def test_bpe_ml_linear_import_smoke() -> None:
    try:
        module = importlib.import_module(MODULE_PATH)
    except ModuleNotFoundError:
        pytest.skip(f"{MODULE_PATH} is not available in the active environment")
    assert inspect.ismodule(module)


def test_ols_recovers_exact_line_and_unit_r2() -> None:
    x = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    y = [3.5 + 2.2 * xi for xi in x]
    intercept, slope = fit_simple_ols(x, y)
    assert intercept == pytest.approx(3.5, abs=1e-12)
    assert slope == pytest.approx(2.2, abs=1e-12)
    preds = [intercept + slope * xi for xi in x]
    assert r2_score(y, preds) == pytest.approx(1.0, abs=1e-12)


def test_ols_residuals_have_zero_sum_and_orthogonality() -> None:
    x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    y = [2.1, 3.9, 6.3, 7.8, 10.4, 11.7]
    intercept, slope = fit_simple_ols(x, y)
    residuals = [yi - (intercept + slope * xi) for xi, yi in zip(x, y)]
    assert sum(residuals) == pytest.approx(0.0, abs=1e-10)
    assert sum(xi * ri for xi, ri in zip(x, residuals)) == pytest.approx(0.0, abs=1e-10)


def test_ridge_shrinks_slope_monotonically_with_lambda() -> None:
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    y = [2.0, 4.5, 5.5, 8.2, 10.1]
    _, s0 = fit_simple_ridge(x, y, lam=0.0)
    _, s1 = fit_simple_ridge(x, y, lam=1.0)
    _, s10 = fit_simple_ridge(x, y, lam=10.0)
    assert abs(s10) < abs(s1) < abs(s0)
    assert math.isfinite(s10)


def test_ols_rejects_constant_feature() -> None:
    with pytest.raises(ValueError, match="variance"):
        fit_simple_ols([5.0, 5.0, 5.0], [1.0, 2.0, 3.0])
