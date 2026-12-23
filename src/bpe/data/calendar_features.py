"""Calendar, cyclical Fourier, business-day, and holiday feature engineering."""

from __future__ import annotations

import calendar
import math
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Iterable, Sequence

from bpe.core.models import Dataset
from bpe.core.utils import parse_timestamp
from bpe.data.base import BaseTransformer


def easter_date(year: int) -> date:
    """Compute Gregorian Easter Sunday using the Meeus/Jones/Butcher algorithm."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    ell = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * ell) // 451
    month = (h + ell - 7 * m + 114) // 31
    day = ((h + ell - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def _nth_weekday_of_month(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def _last_weekday_of_month(year: int, month: int, weekday: int) -> date:
    last_dom = calendar.monthrange(year, month)[1]
    last = date(year, month, last_dom)
    offset = (last.weekday() - weekday) % 7
    return last - timedelta(days=offset)


def us_holidays_for_year(year: int) -> dict[date, str]:
    """Return major US federal holiday dates for ``year``."""
    return {
        date(year, 1, 1): "new_years_day",
        _nth_weekday_of_month(year, 1, 0, 3): "mlk_day",
        _nth_weekday_of_month(year, 2, 0, 3): "presidents_day",
        _last_weekday_of_month(year, 5, 0): "memorial_day",
        date(year, 6, 19): "juneteenth",
        date(year, 7, 4): "independence_day",
        _nth_weekday_of_month(year, 9, 0, 1): "labor_day",
        _nth_weekday_of_month(year, 10, 0, 2): "columbus_day",
        date(year, 11, 11): "veterans_day",
        _nth_weekday_of_month(year, 11, 3, 4): "thanksgiving",
        date(year, 12, 25): "christmas_day",
    }


def is_holiday(dt: date, *, custom_holidays: Iterable[date] = ()) -> bool:
    """Return True if ``dt`` matches a US federal holiday or ``custom_holidays``."""
    custom_set = set(custom_holidays)
    return dt in custom_set or dt in us_holidays_for_year(dt.year)


def _business_day_of_month(dt: date) -> int:
    count = 0
    for day in range(1, dt.day + 1):
        if date(dt.year, dt.month, day).weekday() < 5:
            count += 1
    return count


@dataclass(frozen=True, slots=True)
class CalendarConfig:
    """Options controlling which calendar features are appended."""

    date_column: str = "date"
    include_basic: bool = True
    include_cyclical: bool = True
    include_flags: bool = True
    include_holidays: bool = True
    fourier_order: int = 0
    fourier_period: float = 365.25
    custom_holidays: tuple[date, ...] = field(default_factory=tuple)
    prefix: str = "cal_"


class CalendarFeatureBuilder(BaseTransformer):
    """Expand a timestamp column into calendar, cyclical, and holiday features."""

    def __init__(self, config: CalendarConfig | None = None, **kwargs: Any) -> None:
        super().__init__(name="CalendarFeatureBuilder")
        self.config = config if config is not None else CalendarConfig(**kwargs)
        self._holiday_cache: dict[int, set[date]] = {}
        self._is_fitted = True

    def _holidays_near(self, year: int) -> set[date]:
        if year not in self._holiday_cache:
            dates: set[date] = set()
            for y in (year - 1, year, year + 1):
                dates.update(us_holidays_for_year(y).keys())
            dates.update(self.config.custom_holidays)
            self._holiday_cache[year] = dates
        return self._holiday_cache[year]

    def extract_row_features(self, raw_timestamp: Any) -> dict[str, float]:
        """Compute the configured feature dictionary for a single timestamp."""
        dt = parse_timestamp(raw_timestamp)
        d = dt.date()
        cfg = self.config
        p = cfg.prefix
        features: dict[str, float] = {}

        dow = d.weekday()
        doy = d.timetuple().tm_yday
        days_in_year = 366 if calendar.isleap(d.year) else 365
        last_dom = calendar.monthrange(d.year, d.month)[1]
        quarter = (d.month - 1) // 3 + 1

        if cfg.include_basic:
            features[f"{p}year"] = float(d.year)
            features[f"{p}month"] = float(d.month)
            features[f"{p}day"] = float(d.day)
            features[f"{p}dayofweek"] = float(dow)
            features[f"{p}dayofyear"] = float(doy)
            features[f"{p}iso_week"] = float(d.isocalendar().week)
            features[f"{p}quarter"] = float(quarter)
            features[f"{p}hour"] = float(dt.hour)
            features[f"{p}biz_day_of_month"] = float(_business_day_of_month(d))

        if cfg.include_cyclical:
            features[f"{p}dow_sin"] = math.sin(2.0 * math.pi * dow / 7.0)
            features[f"{p}dow_cos"] = math.cos(2.0 * math.pi * dow / 7.0)
            features[f"{p}month_sin"] = math.sin(2.0 * math.pi * (d.month - 1) / 12.0)
            features[f"{p}month_cos"] = math.cos(2.0 * math.pi * (d.month - 1) / 12.0)
            features[f"{p}doy_sin"] = math.sin(2.0 * math.pi * (doy - 1) / days_in_year)
            features[f"{p}doy_cos"] = math.cos(2.0 * math.pi * (doy - 1) / days_in_year)

        if cfg.include_flags:
            features[f"{p}is_weekend"] = 1.0 if dow >= 5 else 0.0
            features[f"{p}is_month_start"] = 1.0 if d.day == 1 else 0.0
            features[f"{p}is_month_end"] = 1.0 if d.day == last_dom else 0.0
            features[f"{p}is_quarter_start"] = 1.0 if (d.month in {1, 4, 7, 10} and d.day == 1) else 0.0
            features[f"{p}is_quarter_end"] = 1.0 if (d.month in {3, 6, 9, 12} and d.day == last_dom) else 0.0
            features[f"{p}is_year_start"] = 1.0 if (d.month == 1 and d.day == 1) else 0.0
            features[f"{p}is_year_end"] = 1.0 if (d.month == 12 and d.day == 31) else 0.0

        if cfg.include_holidays:
            hols = self._holidays_near(d.year)
            is_hol = d in hols
            features[f"{p}is_holiday"] = 1.0 if is_hol else 0.0
            features[f"{p}is_pre_holiday"] = 1.0 if (d + timedelta(days=1)) in hols else 0.0
            features[f"{p}is_post_holiday"] = 1.0 if (d - timedelta(days=1)) in hols else 0.0
            days_to_next = min(((h - d).days for h in hols if h >= d), default=365)
            features[f"{p}days_to_holiday"] = float(days_to_next)

        if cfg.fourier_order > 0:
            t_index = float(d.toordinal())
            for k in range(1, cfg.fourier_order + 1):
                angle = 2.0 * math.pi * k * t_index / cfg.fourier_period
                features[f"{p}fourier_sin_{k}"] = math.sin(angle)
                features[f"{p}fourier_cos_{k}"] = math.cos(angle)

        return features

    def fit(self, dataset: Dataset) -> CalendarFeatureBuilder:
        if self.config.date_column not in dataset.columns:
            raise KeyError(f"Date column {self.config.date_column!r} not found in dataset")
        self._is_fitted = True
        return self

    def transform(self, dataset: Dataset) -> Dataset:
        if self.config.date_column not in dataset.columns:
            raise KeyError(f"Date column {self.config.date_column!r} not found in dataset")
        new_rows: list[dict[str, Any]] = []
        extra_cols: list[str] = []
        for row in dataset.rows:
            copied = dict(row)
            feats = self.extract_row_features(row[self.config.date_column])
            if not extra_cols:
                extra_cols = [k for k in feats if k not in dataset.columns]
            copied.update(feats)
            new_rows.append(copied)
        return Dataset(
            columns=list(dataset.columns) + extra_cols,
            rows=new_rows,
            name=dataset.name,
            metadata=dict(dataset.metadata),
        )


def build_calendar_features(
    dataset: Dataset,
    *,
    date_column: str = "date",
    fourier_order: int = 0,
    custom_holidays: Sequence[date] = (),
) -> Dataset:
    """Convenience helper appending default calendar features to ``dataset``."""
    cfg = CalendarConfig(
        date_column=date_column,
        fourier_order=fourier_order,
        custom_holidays=tuple(custom_holidays),
    )
    return CalendarFeatureBuilder(cfg).transform(dataset)


__all__ = [
    "CalendarConfig",
    "CalendarFeatureBuilder",
    "build_calendar_features",
    "easter_date",
    "is_holiday",
    "us_holidays_for_year",
]
