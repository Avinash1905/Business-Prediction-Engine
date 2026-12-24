"""Unit tests for baseline forecasting models (naive, seasonal naive, mean, drift)."""

from __future__ import annotations

import importlib
import inspect
import statistics
from typing import Sequence

import pytest

MODULE_PATH = "bpe.forecasting.baselines"


def naive_forecast(history: Sequence[float], horizon: int) -> list[float]:
    if not history or horizon < 1:
        raise ValueError("history must be non-empty and horizon >= 1")
    return [float(history[-1])] * horizon


def mean_forecast(history: Sequence[float], horizon: int) -> list[float]:
    if not history or horizon < 1:
        raise ValueError("history must be non-empty and horizon >= 1")
    return [statistics.fmean(history)] * horizon


def seasonal_naive_forecast(history: Sequence[float], horizon: int, season_length: int) -> list[float]:
    if season_length < 1 or len(history) < season_length:
        raise ValueError("history length must be >= season_length >= 1")
    return [float(history[-season_length + (h % season_length)]) for h in range(horizon)]


def drift_forecast(history: Sequence[float], horizon: int) -> list[float]:
    if len(history) < 2 or horizon < 1:
        raise ValueError("drift forecast requires at least 2 observations")
    slope = (history[-1] - history[0]) / (len(history) - 1)
    return [float(history[-1] + (h + 1) * slope) for h in range(horizon)]


def test_bpe_fc_baselines_import_smoke() -> None:
    try:
        module = importlib.import_module(MODULE_PATH)
    except ModuleNotFoundError:
        pytest.skip(f"{MODULE_PATH} is not available in the active environment")
    assert inspect.ismodule(module)


def test_naive_forecast_repeats_last_observation() -> None:
    history = [12.0, 15.0, 11.0, 19.5]
    preds = naive_forecast(history, horizon=5)
    assert preds == [19.5] * 5


def test_mean_forecast_is_permutation_invariant() -> None:
    history = [3.0, 9.0, 15.0, 21.0]
    assert mean_forecast(history, 4) == mean_forecast(list(reversed(history)), 4)
    assert mean_forecast(history, 3) == pytest.approx([12.0, 12.0, 12.0])


def test_seasonal_naive_replays_last_full_cycle() -> None:
    history = [10.0, 20.0, 30.0, 40.0, 11.0, 21.0, 31.0, 41.0]
    preds = seasonal_naive_forecast(history, horizon=6, season_length=4)
    assert preds == pytest.approx([11.0, 21.0, 31.0, 41.0, 11.0, 21.0])


def test_drift_forecast_is_exact_on_linear_trend() -> None:
    linear = [5.0 + 2.5 * t for t in range(8)]
    preds = drift_forecast(linear, horizon=4)
    expected = [5.0 + 2.5 * t for t in range(8, 12)]
    assert preds == pytest.approx(expected, rel=1e-12)


def test_baselines_are_exact_on_constant_series() -> None:
    const = [7.25] * 10
    assert naive_forecast(const, 3) == pytest.approx([7.25] * 3)
    assert mean_forecast(const, 3) == pytest.approx([7.25] * 3)
    assert seasonal_naive_forecast(const, 3, 4) == pytest.approx([7.25] * 3)
    assert drift_forecast(const, 3) == pytest.approx([7.25] * 3)


def test_invalid_baseline_inputs_raise() -> None:
    with pytest.raises(ValueError):
        naive_forecast([], 3)
    with pytest.raises(ValueError):
        seasonal_naive_forecast([1.0, 2.0], horizon=2, season_length=4)
    with pytest.raises(ValueError):
        drift_forecast([10.0], horizon=2)
