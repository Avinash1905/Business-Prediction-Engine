"""Unit tests for ETS, Holt, AR(1), Croston intermittent demand, and intervals."""

from __future__ import annotations

import math
from typing import List, Tuple

import pytest

from bpe.api.routes_predict import run_forecast
from bpe.api.schemas import ForecastRequest


def _croston_sba(demand: List[float], alpha: float = 0.2) -> float:
    """Syntetos-Boylan approximation for intermittent demand rate."""
    non_zero = [(i, d) for i, d in enumerate(demand) if d > 0]
    if not non_zero:
        return 0.0
    if len(non_zero) == 1:
        return non_zero[0][1] / max(1, len(demand))

    level = non_zero[0][1]
    interval = float(non_zero[1][0] - non_zero[0][0])
    prev_idx = non_zero[0][0]
    for idx, val in non_zero[1:]:
        q = float(idx - prev_idx)
        level = alpha * val + (1.0 - alpha) * level
        interval = alpha * q + (1.0 - alpha) * interval
        prev_idx = idx
    return (1.0 - alpha / 2.0) * (level / max(interval, 1e-9))


def _fit_ar1(series: List[float]) -> Tuple[float, float]:
    xs = series[:-1]
    ys = series[1:]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    phi = num / den if den > 0 else 0.0
    c = my - phi * mx
    return c, phi


def test_ets_constant_series_has_zero_width_intervals() -> None:
    resp = run_forecast(ForecastRequest(series=[50.0] * 12, horizon=5, method="ets", alpha=0.4))
    assert len(resp.points) == 5
    for pt in resp.points:
        assert pt.point == pytest.approx(50.0)
        assert pt.lower == pytest.approx(50.0)
        assert pt.upper == pytest.approx(50.0)


def test_holt_captures_linear_trend() -> None:
    series = [10.0 + 2.0 * t for t in range(15)]
    resp = run_forecast(
        ForecastRequest(series=series, horizon=4, method="holt", alpha=0.5, beta=0.3)
    )
    preds = [pt.point for pt in resp.points]
    expected = [10.0 + 2.0 * (15 + h) for h in range(4)]
    for pred, exp in zip(preds, expected):
        assert pred == pytest.approx(exp, abs=0.25)
    assert preds == sorted(preds)


def test_seasonal_naive_reproduces_exact_period(seasonal_series: List[float]) -> None:
    resp = run_forecast(
        ForecastRequest(series=seasonal_series, horizon=4, method="seasonal_naive", season_length=4)
    )
    preds = [pt.point for pt in resp.points]
    assert preds == [10.0, 25.0, 15.0, 30.0]
    assert resp.residuals_std == pytest.approx(0.0)


def test_prediction_intervals_expand_with_horizon(trending_series: List[float]) -> None:
    resp = run_forecast(
        ForecastRequest(series=trending_series, horizon=8, method="ets", confidence_level=0.95)
    )
    widths = [pt.upper - pt.lower for pt in resp.points]
    assert all(w > 0 for w in widths)
    for earlier, later in zip(widths, widths[1:]):
        assert later >= earlier
    assert all(pt.lower <= pt.point <= pt.upper for pt in resp.points)


def test_wider_confidence_level_produces_wider_intervals(trending_series: List[float]) -> None:
    r90 = run_forecast(
        ForecastRequest(series=trending_series, horizon=4, method="naive", confidence_level=0.90)
    )
    r99 = run_forecast(
        ForecastRequest(series=trending_series, horizon=4, method="naive", confidence_level=0.99)
    )
    w90 = r90.points[-1].upper - r90.points[-1].lower
    w99 = r99.points[-1].upper - r99.points[-1].lower
    assert w99 > w90


def test_ar1_recovers_positive_autocorrelation() -> None:
    series = [1.0]
    for _ in range(80):
        series.append(2.0 + 0.7 * series[-1])
    c, phi = _fit_ar1(series)
    assert phi == pytest.approx(0.7, abs=1e-6)
    assert c == pytest.approx(2.0, abs=1e-6)


def test_croston_handles_intermittent_and_zero_demand() -> None:
    assert _croston_sba([0.0, 0.0, 0.0, 0.0]) == 0.0
    intermittent = [0.0, 0.0, 12.0, 0.0, 0.0, 12.0, 0.0, 0.0, 12.0]
    rate = _croston_sba(intermittent, alpha=0.2)
    assert rate == pytest.approx(3.6, abs=0.2)
    assert math.isfinite(rate)


def test_forecast_rejects_short_series() -> None:
    with pytest.raises(ValueError):
        run_forecast(ForecastRequest(series=[10.0], horizon=3, method="ets"))
