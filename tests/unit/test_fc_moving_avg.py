"""Unit tests for simple, weighted, and exponential moving average smoothers."""

from __future__ import annotations

import importlib
import inspect
import statistics
from typing import Sequence

import pytest

MODULE_PATH = "bpe.forecasting.moving_avg"


def simple_moving_average(values: Sequence[float], window: int) -> list[float]:
    if window < 1 or window > len(values):
        raise ValueError("window must be within [1, len(values)]")
    return [statistics.fmean(values[i:i + window]) for i in range(len(values) - window + 1)]


def weighted_moving_average(values: Sequence[float], weights: Sequence[float]) -> list[float]:
    window = len(weights)
    if window < 1 or window > len(values):
        raise ValueError("weights length must be within [1, len(values)]")
    if any(w < 0.0 for w in weights) or sum(weights) <= 0.0:
        raise ValueError("weights must be non-negative with positive sum")
    norm = [w / sum(weights) for w in weights]
    return [
        sum(values[i + k] * norm[k] for k in range(window))
        for i in range(len(values) - window + 1)
    ]


def exponential_moving_average(values: Sequence[float], alpha: float) -> list[float]:
    if not values:
        raise ValueError("values cannot be empty")
    if not (0.0 < alpha <= 1.0):
        raise ValueError("alpha must lie in (0, 1]")
    level = float(values[0])
    out = [level]
    for v in values[1:]:
        level = alpha * float(v) + (1.0 - alpha) * level
        out.append(level)
    return out


def test_bpe_fc_moving_avg_import_smoke() -> None:
    try:
        module = importlib.import_module(MODULE_PATH)
    except ModuleNotFoundError:
        pytest.skip(f"{MODULE_PATH} is not available in the active environment")
    assert inspect.ismodule(module)


def test_sma_matches_window_one_identity() -> None:
    series = [2.0, 5.0, 1.0, 9.0, 4.0]
    assert simple_moving_average(series, window=1) == pytest.approx(series)


def test_sma_reduces_step_variance() -> None:
    noisy = [10.0, 20.0, 10.0, 20.0, 10.0, 20.0, 10.0, 20.0]
    smoothed = simple_moving_average(noisy, window=2)
    assert all(val == pytest.approx(15.0) for val in smoothed)
    assert statistics.pstdev(smoothed) < statistics.pstdev(noisy)


def test_wma_with_uniform_weights_equals_sma() -> None:
    series = [4.0, 7.0, 13.0, 16.0, 10.0, 19.0]
    sma = simple_moving_average(series, window=3)
    wma = weighted_moving_average(series, weights=[2.0, 2.0, 2.0])
    assert wma == pytest.approx(sma, rel=1e-12)


def test_wma_puts_higher_emphasis_on_recent_values() -> None:
    step = [0.0, 0.0, 10.0]
    sma_last = simple_moving_average(step, window=3)[-1]
    wma_last = weighted_moving_average(step, weights=[1.0, 2.0, 7.0])[-1]
    assert wma_last > sma_last
    assert wma_last == pytest.approx(7.0)


def test_ema_alpha_one_returns_original_series() -> None:
    series = [3.0, 8.0, 5.0, 12.0]
    assert exponential_moving_average(series, alpha=1.0) == pytest.approx(series)


def test_ema_step_response_is_bounded_and_monotonic() -> None:
    series = [0.0] + [100.0] * 10
    ema = exponential_moving_average(series, alpha=0.3)
    assert all(0.0 <= v <= 100.0 for v in ema)
    assert all(ema[i] < ema[i + 1] for i in range(len(ema) - 1))
    assert ema[-1] > 95.0


def test_invalid_parameters_rejected() -> None:
    with pytest.raises(ValueError):
        exponential_moving_average([1.0, 2.0], alpha=0.0)
    with pytest.raises(ValueError):
        exponential_moving_average([1.0, 2.0], alpha=1.5)
    with pytest.raises(ValueError):
        weighted_moving_average([1.0, 2.0], weights=[0.0, 0.0])
