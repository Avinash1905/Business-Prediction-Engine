"""Missing-value imputation strategies for tabular datasets and time series."""

from __future__ import annotations

from collections import Counter
from enum import Enum
from typing import Any, Mapping, Sequence

from bpe.core.linalg import mean, median
from bpe.core.models import Dataset, SeriesPoint, TimeSeries
from bpe.data.base import BaseTransformer


class ImputeStrategy(str, Enum):
    """Supported missing-value imputation methods."""

    MEAN = "mean"
    MEDIAN = "median"
    MODE = "mode"
    CONSTANT = "constant"
    FFILL = "ffill"
    BFILL = "bfill"
    LINEAR = "linear"
    ROLLING_MEAN = "rolling_mean"
    SEASONAL_MEAN = "seasonal_mean"
    ZERO = "zero"


def _interpolate_linear(values: list[float | None]) -> list[float | None]:
    result = list(values)
    n = len(result)
    valid_indices = [i for i, v in enumerate(result) if v is not None]
    if not valid_indices:
        return result
    # Fill leading and trailing edges with nearest known value
    first = valid_indices[0]
    for i in range(first):
        result[i] = result[first]
    last = valid_indices[-1]
    for i in range(last + 1, n):
        result[i] = result[last]
    # Linearly interpolate interior gaps
    for left, right in zip(valid_indices, valid_indices[1:]):
        gap = right - left
        if gap <= 1:
            continue
        start_val = float(result[left])  # type: ignore[arg-type]
        end_val = float(result[right])  # type: ignore[arg-type]
        for offset in range(1, gap):
            frac = offset / gap
            result[left + offset] = start_val + (end_val - start_val) * frac
    return result


def _ffill(values: Sequence[Any], fallback: Any = None) -> list[Any]:
    out: list[Any] = []
    last = fallback
    for val in values:
        if val is not None:
            last = val
            out.append(val)
        else:
            out.append(last)
    return out


def _bfill(values: Sequence[Any], fallback: Any = None) -> list[Any]:
    out = list(values)
    nxt = fallback
    for i in range(len(out) - 1, -1, -1):
        if out[i] is not None:
            nxt = out[i]
        else:
            out[i] = nxt
    return out


class TabularImputer(BaseTransformer):
    """Fit and apply column-wise imputation strategies on a ``Dataset``."""

    def __init__(
        self,
        *,
        strategy: ImputeStrategy | str = ImputeStrategy.MEDIAN,
        columns: Sequence[str] | None = None,
        fill_value: Any = None,
        column_strategies: Mapping[str, ImputeStrategy | str] | None = None,
    ) -> None:
        super().__init__(name="TabularImputer")
        self.strategy = ImputeStrategy(strategy)
        self.columns = list(columns) if columns is not None else None
        self.fill_value = fill_value
        self.column_strategies: dict[str, ImputeStrategy] = {
            col: ImputeStrategy(strat) for col, strat in (column_strategies or {}).items()
        }
        self.fill_values_: dict[str, Any] = {}
        self._strategies_: dict[str, ImputeStrategy] = {}

    def fit(self, dataset: Dataset) -> TabularImputer:
        target_cols = self.columns if self.columns is not None else list(dataset.columns)
        self.fill_values_ = {}
        self._strategies_ = {}
        for col in target_cols:
            if col not in dataset.columns:
                continue
            strat = self.column_strategies.get(col, self.strategy)
            self._strategies_[col] = strat
            non_null = [v for v in dataset.column(col) if v is not None]
            if strat is ImputeStrategy.ZERO:
                self.fill_values_[col] = 0.0
            elif strat is ImputeStrategy.CONSTANT:
                self.fill_values_[col] = self.fill_value
            elif strat is ImputeStrategy.MEAN:
                nums = [float(v) for v in non_null]
                self.fill_values_[col] = mean(nums) if nums else 0.0
            elif strat is ImputeStrategy.MEDIAN:
                nums = [float(v) for v in non_null]
                self.fill_values_[col] = median(nums) if nums else 0.0
            elif strat is ImputeStrategy.MODE:
                self.fill_values_[col] = Counter(non_null).most_common(1)[0][0] if non_null else self.fill_value
            else:
                # Sequence strategies (ffill/bfill/linear) fall back to median or constant
                nums = [
                    float(v) for v in non_null if isinstance(v, (int, float)) and not isinstance(v, bool)
                ]
                self.fill_values_[col] = median(nums) if nums else self.fill_value
        self._is_fitted = True
        return self

    def transform(self, dataset: Dataset) -> Dataset:
        self._require_fitted()
        new_rows = [dict(row) for row in dataset.rows]
        for col, strat in self._strategies_.items():
            if col not in dataset.columns:
                continue
            col_vals = [row.get(col) for row in new_rows]
            fallback = self.fill_values_.get(col)
            if strat is ImputeStrategy.FFILL:
                filled = _ffill(col_vals, fallback=fallback)
            elif strat is ImputeStrategy.BFILL:
                filled = _bfill(col_vals, fallback=fallback)
            elif strat is ImputeStrategy.LINEAR:
                numeric_vals = [None if v is None else float(v) for v in col_vals]
                filled = _interpolate_linear(numeric_vals)
                filled = [fallback if v is None else v for v in filled]
            else:
                filled = [fallback if v is None else v for v in col_vals]
            for row, val in zip(new_rows, filled):
                row[col] = val
        return Dataset(
            columns=list(dataset.columns),
            rows=new_rows,
            name=dataset.name,
            metadata=dict(dataset.metadata),
        )


class TimeSeriesImputer:
    """Impute missing observations in a ``TimeSeries`` and mark imputed points."""

    def __init__(
        self,
        strategy: ImputeStrategy | str = ImputeStrategy.LINEAR,
        *,
        window: int = 3,
        seasonal_period: int | None = None,
        fill_value: float = 0.0,
    ) -> None:
        self.strategy = ImputeStrategy(strategy)
        self.window = max(1, window)
        self.seasonal_period = seasonal_period
        self.fill_value = fill_value

    def impute(self, series: TimeSeries) -> TimeSeries:
        """Return a new ``TimeSeries`` with missing values imputed and flagged."""
        raw_vals = [pt.value for pt in series.points]
        if self.strategy is ImputeStrategy.LINEAR:
            filled = _interpolate_linear(raw_vals)
        elif self.strategy is ImputeStrategy.FFILL:
            filled = _ffill(raw_vals, fallback=self.fill_value)
        elif self.strategy is ImputeStrategy.BFILL:
            filled = _bfill(raw_vals, fallback=self.fill_value)
        elif self.strategy is ImputeStrategy.ZERO:
            filled = [0.0 if v is None else v for v in raw_vals]
        elif self.strategy is ImputeStrategy.CONSTANT:
            filled = [self.fill_value if v is None else v for v in raw_vals]
        elif self.strategy is ImputeStrategy.MEAN:
            non_null = [v for v in raw_vals if v is not None]
            mu = mean(non_null) if non_null else self.fill_value
            filled = [mu if v is None else v for v in raw_vals]
        elif self.strategy is ImputeStrategy.MEDIAN:
            non_null = [v for v in raw_vals if v is not None]
            med = median(non_null) if non_null else self.fill_value
            filled = [med if v is None else v for v in raw_vals]
        elif self.strategy is ImputeStrategy.ROLLING_MEAN:
            filled = list(raw_vals)
            for i, val in enumerate(filled):
                if val is not None:
                    continue
                lo = max(0, i - self.window)
                hi = min(len(filled), i + self.window + 1)
                neighbors = [filled[j] for j in range(lo, hi) if j != i and filled[j] is not None]
                filled[i] = mean(neighbors) if neighbors else self.fill_value
        elif self.strategy is ImputeStrategy.SEASONAL_MEAN:
            period = self.seasonal_period or max(1, series.frequency.default_seasonal_period)
            non_null = [v for v in raw_vals if v is not None]
            global_mean = mean(non_null) if non_null else self.fill_value
            buckets: dict[int, list[float]] = {}
            for i, val in enumerate(raw_vals):
                if val is not None:
                    buckets.setdefault(i % period, []).append(val)
            filled = [
                val
                if val is not None
                else (mean(buckets[i % period]) if buckets.get(i % period) else global_mean)
                for i, val in enumerate(raw_vals)
            ]
        else:
            raise ValueError(f"Unsupported time-series imputation strategy: {self.strategy}")

        points = [
            SeriesPoint(
                timestamp=pt.timestamp,
                value=None if new_val is None else float(new_val),
                is_imputed=pt.is_imputed or (pt.value is None and new_val is not None),
                is_outlier=pt.is_outlier,
                metadata=dict(pt.metadata),
            )
            for pt, new_val in zip(series.points, filled)
        ]
        return TimeSeries(
            name=series.name,
            points=points,
            frequency=series.frequency,
            unit=series.unit,
            tags=dict(series.tags),
        )


class MissingIndicator(BaseTransformer):
    """Append binary ``<col>_is_missing`` columns for columns observed with nulls."""

    def __init__(self, columns: Sequence[str] | None = None, *, suffix: str = "_is_missing") -> None:
        super().__init__(name="MissingIndicator")
        self.columns = list(columns) if columns is not None else None
        self.suffix = suffix
        self.indicator_columns_: list[str] = []

    def fit(self, dataset: Dataset) -> MissingIndicator:
        candidates = self.columns if self.columns is not None else list(dataset.columns)
        self.indicator_columns_ = [
            col for col in candidates if col in dataset.columns and any(v is None for v in dataset.column(col))
        ]
        self._is_fitted = True
        return self

    def transform(self, dataset: Dataset) -> Dataset:
        self._require_fitted()
        new_cols = list(dataset.columns)
        for col in self.indicator_columns_:
            flag_name = f"{col}{self.suffix}"
            if flag_name not in new_cols:
                new_cols.append(flag_name)
        new_rows: list[dict[str, Any]] = []
        for row in dataset.rows:
            copied = dict(row)
            for col in self.indicator_columns_:
                copied[f"{col}{self.suffix}"] = 1 if row.get(col) is None else 0
            new_rows.append(copied)
        return Dataset(
            columns=new_cols,
            rows=new_rows,
            name=dataset.name,
            metadata=dict(dataset.metadata),
        )


__all__ = [
    "ImputeStrategy",
    "MissingIndicator",
    "TabularImputer",
    "TimeSeriesImputer",
]
