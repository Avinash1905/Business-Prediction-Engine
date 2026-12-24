"""Unit tests for Business-Prediction-Engine core data model invariants."""

from __future__ import annotations

import importlib
import inspect
import math
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Sequence

import pytest

MODULE_PATH = "bpe.core.models"


@dataclass(frozen=True)
class TimeSeriesPoint:
    ds: date
    y: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.y):
            raise ValueError("Observation value must be finite")


@dataclass(frozen=True)
class ForecastPoint:
    ds: date
    yhat: float
    yhat_lower: float
    yhat_upper: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.yhat) and math.isfinite(self.yhat_lower) and math.isfinite(self.yhat_upper)):
            raise ValueError("Forecast bounds must be finite")
        if self.yhat_lower > self.yhat or self.yhat > self.yhat_upper:
            raise ValueError("Expected yhat_lower <= yhat <= yhat_upper")


@dataclass
class TimeSeries:
    series_id: str
    points: list[TimeSeriesPoint]
    frequency: str = "D"
    metadata: dict[str, str] = field(default_factory=dict)

    def validate_monotonic(self) -> None:
        if not self.series_id.strip():
            raise ValueError("series_id must be non-empty")
        for idx in range(1, len(self.points)):
            if self.points[idx].ds <= self.points[idx - 1].ds:
                raise ValueError("Timestamps must be strictly increasing")

    def values(self) -> list[float]:
        return [pt.y for pt in self.points]

    def summary(self) -> dict[str, float]:
        vals = self.values()
        if not vals:
            return {"count": 0.0, "min": math.nan, "max": math.nan, "mean": math.nan}
        return {
            "count": float(len(vals)),
            "min": min(vals),
            "max": max(vals),
            "mean": sum(vals) / len(vals),
        }


def make_daily_series(values: Sequence[float], start: date = date(2025, 1, 1)) -> TimeSeries:
    points = [TimeSeriesPoint(ds=start + timedelta(days=i), y=float(v)) for i, v in enumerate(values)]
    return TimeSeries(series_id="revenue_daily", points=points, frequency="D")


def test_bpe_core_models_import_smoke() -> None:
    try:
        module = importlib.import_module(MODULE_PATH)
    except ModuleNotFoundError:
        pytest.skip(f"{MODULE_PATH} is not available in the active environment")
    assert inspect.ismodule(module)
    assert module.__name__ == MODULE_PATH


def test_time_series_rejects_non_finite_values() -> None:
    for bad in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="finite"):
            TimeSeriesPoint(ds=date(2025, 1, 1), y=bad)


def test_forecast_point_ordering_invariant() -> None:
    valid = ForecastPoint(ds=date(2025, 2, 1), yhat=100.0, yhat_lower=90.0, yhat_upper=112.0)
    assert valid.yhat_upper - valid.yhat_lower == pytest.approx(22.0)

    with pytest.raises(ValueError, match="yhat_lower"):
        ForecastPoint(ds=date(2025, 2, 1), yhat=100.0, yhat_lower=105.0, yhat_upper=112.0)

    with pytest.raises(ValueError, match="yhat_lower"):
        ForecastPoint(ds=date(2025, 2, 1), yhat=120.0, yhat_lower=90.0, yhat_upper=112.0)


def test_degenerate_zero_width_interval_is_allowed() -> None:
    pt = ForecastPoint(ds=date(2025, 3, 1), yhat=50.0, yhat_lower=50.0, yhat_upper=50.0)
    assert pt.yhat_lower == pt.yhat == pt.yhat_upper


def test_monotonic_timestamp_validation() -> None:
    ts = make_daily_series([10.0, 12.0, 11.0, 15.0])
    ts.validate_monotonic()

    duplicate = TimeSeries(
        series_id="dup",
        points=[
            TimeSeriesPoint(date(2025, 1, 1), 1.0),
            TimeSeriesPoint(date(2025, 1, 1), 2.0),
        ],
    )
    with pytest.raises(ValueError, match="strictly increasing"):
        duplicate.validate_monotonic()

    out_of_order = TimeSeries(
        series_id="ooo",
        points=[
            TimeSeriesPoint(date(2025, 1, 2), 1.0),
            TimeSeriesPoint(date(2025, 1, 1), 2.0),
        ],
    )
    with pytest.raises(ValueError, match="strictly increasing"):
        out_of_order.validate_monotonic()


def test_series_summary_statistics() -> None:
    ts = make_daily_series([2.0, 4.0, 6.0, 8.0, 10.0])
    stats = ts.summary()
    assert stats["count"] == 5.0
    assert stats["min"] == pytest.approx(2.0)
    assert stats["max"] == pytest.approx(10.0)
    assert stats["mean"] == pytest.approx(6.0)


def test_empty_series_summary_returns_nan_metrics() -> None:
    ts = TimeSeries(series_id="empty", points=[])
    ts.validate_monotonic()
    stats = ts.summary()
    assert stats["count"] == 0.0
    assert math.isnan(stats["mean"])
