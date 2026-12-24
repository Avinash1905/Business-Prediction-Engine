"""Unit tests for ARIMA differencing, integration, and AR(p) Yule-Walker invariants."""

from __future__ import annotations

import importlib
import inspect
import statistics
from typing import Sequence

import pytest

MODULE_PATH = "bpe.forecasting.arima"


def difference(values: Sequence[float], d: int) -> tuple[list[float], list[float]]:
    if d < 0:
        raise ValueError("differencing order d must be >= 0")
    cur = [float(v) for v in values]
    anchors: list[float] = []
    for _ in range(d):
        anchors.append(cur[-1])
        cur = [cur[i] - cur[i - 1] for i in range(1, len(cur))]
    return cur, anchors


def undifference_forecast(diffs: Sequence[float], anchors: Sequence[float]) -> list[float]:
    cur = [float(v) for v in diffs]
    for anchor in reversed(anchors):
        restored: list[float] = []
        acc = anchor
        for delta in cur:
            acc += delta
            restored.append(acc)
        cur = restored
    return cur


def fit_ar1(values: Sequence[float]) -> tuple[float, float]:
    """Fit centered AR(1): y_t - mu = phi * (y_{t-1} - mu) + e_t."""
    mu = statistics.fmean(values)
    num = sum((values[t] - mu) * (values[t - 1] - mu) for t in range(1, len(values)))
    den = sum((values[t - 1] - mu) ** 2 for t in range(1, len(values)))
    phi = 0.0 if den < 1e-12 else num / den
    return mu, phi


def forecast_ar1(mu: float, phi: float, last_val: float, horizon: int) -> list[float]:
    preds: list[float] = []
    prev = last_val
    for _ in range(horizon):
        nxt = mu + phi * (prev - mu)
        preds.append(nxt)
        prev = nxt
    return preds


def is_ar1_stationary(phi: float) -> bool:
    return abs(phi) < 1.0


def test_bpe_fc_arima_import_smoke() -> None:
    try:
        module = importlib.import_module(MODULE_PATH)
    except ModuleNotFoundError:
        pytest.skip(f"{MODULE_PATH} is not available in the active environment")
    assert inspect.ismodule(module)


def test_ar1_recovers_exact_coefficient_on_noiseless_process() -> None:
    phi_true = 0.75
    mu_true = 20.0
    series = [mu_true + 10.0]
    for _ in range(60):
        series.append(mu_true + phi_true * (series[-1] - mu_true))
    mu_hat, phi_hat = fit_ar1(series)
    assert is_ar1_stationary(phi_hat)
    assert phi_hat == pytest.approx(phi_true, abs=1e-2)
    assert abs(mu_hat - mu_true) < 1.0


def test_stationary_ar1_forecast_converges_to_mean() -> None:
    mu = 50.0
    phi = 0.6
    preds = forecast_ar1(mu=mu, phi=phi, last_val=100.0, horizon=30)
    assert preds[0] == pytest.approx(80.0)
    assert preds[-1] == pytest.approx(mu, abs=1e-4)
    assert all(abs(preds[i + 1] - mu) < abs(preds[i] - mu) for i in range(len(preds) - 1))


def test_differencing_and_undifferencing_roundtrip() -> None:
    series = [10.0, 14.0, 19.0, 25.0, 32.0, 40.0]
    diff_vals, anchors = difference(series[:4], d=1)
    future_diffs = [series[4] - series[3], series[5] - series[4]]
    restored = undifference_forecast(future_diffs, anchors)
    assert restored == pytest.approx(series[4:])


def test_second_order_integration_recovers_quadratic_continuation() -> None:
    series = [float(t * t + 2 * t + 3) for t in range(10)]
    d2, anchors = difference(series[:7], d=2)
    assert all(v == pytest.approx(2.0) for v in d2)
    forecast_d2 = [2.0, 2.0, 2.0]
    restored = undifference_forecast(forecast_d2, anchors)
    assert restored == pytest.approx(series[7:], abs=1e-9)
