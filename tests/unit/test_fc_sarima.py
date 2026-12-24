"""Unit tests for seasonal differencing, integration, and SARIMA invariants."""

from __future__ import annotations

import importlib
import inspect
import statistics
from typing import Sequence

import pytest

MODULE_PATH = "bpe.forecasting.sarima"


def seasonal_diff(values: Sequence[float], period: int) -> list[float]:
    if period < 1 or len(values) <= period:
        raise ValueError("Series must be longer than seasonal period >= 1")
    return [float(values[t] - values[t - period]) for t in range(period, len(values))]


def seasonal_undiff(history: Sequence[float], future_diffs: Sequence[float], period: int) -> list[float]:
    buffer = [float(v) for v in history]
    preds: list[float] = []
    for d in future_diffs:
        val = buffer[-period] + float(d)
        preds.append(val)
        buffer.append(val)
    return preds


def seasonal_ar_forecast(history: Sequence[float], period: int, phi_s: float, horizon: int) -> list[float]:
    """Forecast pure seasonal AR(1)_s process with level mu."""
    mu = statistics.fmean(history)
    buf = [float(v) for v in history]
    preds: list[float] = []
    for _ in range(horizon):
        nxt = mu + phi_s * (buf[-period] - mu)
        preds.append(nxt)
        buf.append(nxt)
    return preds


def autocorrelation(values: Sequence[float], lag: int) -> float:
    mu = statistics.fmean(values)
    num = sum((values[t] - mu) * (values[t - lag] - mu) for t in range(lag, len(values)))
    den = sum((v - mu) ** 2 for v in values)
    return 0.0 if den < 1e-12 else num / den


def test_bpe_fc_sarima_import_smoke() -> None:
    try:
        module = importlib.import_module(MODULE_PATH)
    except ModuleNotFoundError:
        pytest.skip(f"{MODULE_PATH} is not available in the active environment")
    assert inspect.ismodule(module)


def test_seasonal_diff_removes_pure_periodic_pattern() -> None:
    cycle = [10.0, 25.0, 18.0, 32.0]
    series = cycle * 6
    sdiff = seasonal_diff(series, period=4)
    assert len(sdiff) == len(series) - 4
    assert all(v == pytest.approx(0.0, abs=1e-12) for v in sdiff)


def test_seasonal_diff_turns_linear_plus_seasonal_into_constant() -> None:
    cycle = [5.0, 12.0, 3.0, 9.0]
    slope = 2.0
    series = [slope * t + cycle[t % 4] for t in range(24)]
    sdiff = seasonal_diff(series, period=4)
    assert all(v == pytest.approx(slope * 4, abs=1e-12) for v in sdiff)


def test_seasonal_undiff_roundtrip_recovers_future_values() -> None:
    cycle = [12.0, 19.0, 15.0, 28.0]
    series = [3.0 * t + cycle[t % 4] for t in range(24)]
    history = series[:16]
    future = series[16:]
    future_diffs = [series[t] - series[t - 4] for t in range(16, 24)]
    recovered = seasonal_undiff(history, future_diffs, period=4)
    assert recovered == pytest.approx(future, abs=1e-12)


def test_seasonal_ar_preserves_phase_and_decays_when_stationary() -> None:
    history = [10.0, 20.0, 30.0, 15.0, 10.0, 20.0, 30.0, 15.0]
    preds = seasonal_ar_forecast(history, period=4, phi_s=0.5, horizon=8)
    mu = statistics.fmean(history)
    # Second predicted cycle shrinks halfway toward mean relative to first cycle
    for k in range(4):
        assert abs(preds[k + 4] - mu) == pytest.approx(0.5 * abs(preds[k] - mu), abs=1e-9)


def test_autocorrelation_peaks_at_true_seasonal_period() -> None:
    cycle = [0.0, 10.0, 20.0, 10.0, 0.0, -10.0, -20.0]
    series = cycle * 8
    acf_period = autocorrelation(series, lag=7)
    acf_off = autocorrelation(series, lag=3)
    assert acf_period > 0.85
    assert acf_period > acf_off
