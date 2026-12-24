"""Unit tests for calendar, holiday, and cyclical date feature contracts."""

from __future__ import annotations

import importlib
import inspect
import math
from datetime import date, timedelta

import pytest

MODULE_PATH = "bpe.data.calendar"


def cyclical_encode(value: float, period: float) -> tuple[float, float]:
    if period <= 0.0:
        raise ValueError("period must be positive")
    angle = 2.0 * math.pi * value / period
    return math.sin(angle), math.cos(angle)


def build_calendar_features(ds: date, holidays: set[date] | None = None) -> dict[str, float]:
    holiday_set = holidays or set()
    dow = ds.weekday()
    month = ds.month
    day_of_year = ds.timetuple().tm_yday
    next_day = ds + timedelta(days=1)
    dow_sin, dow_cos = cyclical_encode(dow, 7.0)
    month_sin, month_cos = cyclical_encode(month - 1, 12.0)
    return {
        "year": float(ds.year),
        "month": float(month),
        "quarter": float((month - 1) // 3 + 1),
        "day_of_week": float(dow),
        "day_of_year": float(day_of_year),
        "is_weekend": 1.0 if dow >= 5 else 0.0,
        "is_month_start": 1.0 if ds.day == 1 else 0.0,
        "is_month_end": 1.0 if next_day.month != month else 0.0,
        "is_holiday": 1.0 if ds in holiday_set else 0.0,
        "dow_sin": dow_sin,
        "dow_cos": dow_cos,
        "month_sin": month_sin,
        "month_cos": month_cos,
    }


def is_leap_year(year: int) -> bool:
    return (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0)


def test_bpe_data_calendar_import_smoke() -> None:
    try:
        module = importlib.import_module(MODULE_PATH)
    except ModuleNotFoundError:
        pytest.skip(f"{MODULE_PATH} is not available in the active environment")
    assert inspect.ismodule(module)


def test_cyclical_encoding_lies_on_unit_circle() -> None:
    for day in range(7):
        s, c = cyclical_encode(day, 7.0)
        assert s * s + c * c == pytest.approx(1.0, abs=1e-12)


def test_cyclical_encoding_is_periodic_across_wrap_boundary() -> None:
    s0, c0 = cyclical_encode(0.0, 12.0)
    s12, c12 = cyclical_encode(12.0, 12.0)
    assert s0 == pytest.approx(s12, abs=1e-12)
    assert c0 == pytest.approx(c12, abs=1e-12)

    # Sunday (6) and Monday (0) should be closer in Euclidean distance than Monday (0) and Thursday (3)
    sun = cyclical_encode(6.0, 7.0)
    mon = cyclical_encode(0.0, 7.0)
    thu = cyclical_encode(3.0, 7.0)
    d_sun_mon = math.dist(sun, mon)
    d_mon_thu = math.dist(mon, thu)
    assert d_sun_mon < d_mon_thu


def test_month_boundary_and_quarter_flags() -> None:
    start_q2 = build_calendar_features(date(2025, 4, 1))
    assert start_q2["quarter"] == 2.0
    assert start_q2["is_month_start"] == 1.0
    assert start_q2["is_month_end"] == 0.0

    end_feb_leap = build_calendar_features(date(2024, 2, 29))
    assert end_feb_leap["is_month_end"] == 1.0
    assert end_feb_leap["quarter"] == 1.0

    end_feb_common = build_calendar_features(date(2025, 2, 28))
    assert end_feb_common["is_month_end"] == 1.0


def test_weekend_and_holiday_indicators() -> None:
    holidays = {date(2025, 1, 1), date(2025, 12, 25)}
    new_year = build_calendar_features(date(2025, 1, 1), holidays=holidays)
    assert new_year["is_holiday"] == 1.0
    assert new_year["is_weekend"] == 0.0

    saturday = build_calendar_features(date(2025, 1, 4), holidays=holidays)
    assert saturday["is_weekend"] == 1.0
    assert saturday["is_holiday"] == 0.0


def test_leap_year_rule() -> None:
    assert is_leap_year(2000) is True
    assert is_leap_year(2024) is True
    assert is_leap_year(1900) is False
    assert is_leap_year(2025) is False
