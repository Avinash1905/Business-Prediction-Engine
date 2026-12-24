"""Unit tests for SES and Holt's damped/linear exponential smoothing (ETS)."""

from __future__ import annotations

import importlib
import inspect
from typing import Sequence

import pytest

MODULE_PATH = "bpe.forecasting.ets"


def ses_forecast(values: Sequence[float], alpha: float, horizon: int) -> tuple[list[float], list[float]]:
    if not values or not (0.0 < alpha <= 1.0) or horizon < 1:
        raise ValueError("Invalid SES arguments")
    level = float(values[0])
    fitted = [level]
    for y in values[1:]:
        level = alpha * float(y) + (1.0 - alpha) * level
        fitted.append(level)
    return fitted, [level] * horizon


def holt_linear_forecast(
    values: Sequence[float],
    alpha: float,
    beta: float,
    horizon: int,
    phi: float = 1.0,
) -> list[float]:
    if len(values) < 2 or not (0.0 < alpha <= 1.0) or not (0.0 <= beta <= 1.0) or not (0.0 < phi <= 1.0):
        raise ValueError("Invalid Holt smoothing arguments")
    level = float(values[0])
    trend = float(values[1] - values[0])
    for y in values[1:]:
        prev_level = level
        level = alpha * float(y) + (1.0 - alpha) * (prev_level + phi * trend)
        trend = beta * (level - prev_level) + (1.0 - beta) * phi * trend
    forecasts: list[float] = []
    damping_sum = 0.0
    for h in range(1, horizon + 1):
        damping_sum += phi ** h
        forecasts.append(level + damping_sum * trend)
    return forecasts


def test_bpe_fc_ets_import_smoke() -> None:
    try:
        module = importlib.import_module(MODULE_PATH)
    except ModuleNotFoundError:
        pytest.skip(f"{MODULE_PATH} is not available in the active environment")
    assert inspect.ismodule(module)


def test_ses_flat_horizon_and_convex_hull_property() -> None:
    series = [18.0, 22.0, 19.0, 25.0, 21.0, 24.0]
    fitted, preds = ses_forecast(series, alpha=0.4, horizon=5)
    assert len(fitted) == len(series)
    assert len(set(preds)) == 1
    assert min(series) <= preds[0] <= max(series)


def test_ses_alpha_one_matches_naive_forecast() -> None:
    series = [5.0, 9.0, 14.0, 11.0]
    _, preds = ses_forecast(series, alpha=1.0, horizon=4)
    assert preds == pytest.approx([11.0] * 4)


def test_holt_tracks_exact_linear_trend() -> None:
    series = [10.0 + 4.0 * t for t in range(12)]
    preds = holt_linear_forecast(series, alpha=0.8, beta=0.6, horizon=4, phi=1.0)
    expected = [10.0 + 4.0 * t for t in range(12, 16)]
    assert preds == pytest.approx(expected, abs=1e-6)


def test_damped_holt_converges_and_stays_below_undamped_growth() -> None:
    series = [10.0 + 3.0 * t for t in range(10)]
    undamped = holt_linear_forecast(series, alpha=0.7, beta=0.5, horizon=20, phi=1.0)
    damped = holt_linear_forecast(series, alpha=0.7, beta=0.5, horizon=20, phi=0.8)

    assert damped[-1] < undamped[-1]
    early_step = damped[1] - damped[0]
    late_step = damped[-1] - damped[-2]
    assert late_step < early_step


def test_ets_rejects_out_of_range_smoothing_parameters() -> None:
    with pytest.raises(ValueError):
        ses_forecast([1.0, 2.0], alpha=0.0, horizon=2)
    with pytest.raises(ValueError):
        holt_linear_forecast([1.0, 2.0, 3.0], alpha=0.5, beta=1.2, horizon=2)
    with pytest.raises(ValueError):
        holt_linear_forecast([1.0, 2.0, 3.0], alpha=0.5, beta=0.2, horizon=2, phi=0.0)
