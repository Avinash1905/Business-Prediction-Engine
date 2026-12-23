"""Numeric scalers, nonlinear transforms, and categorical encoders for ``bpe``."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from bpe.core.linalg import iqr, mean, median, std
from bpe.core.models import Dataset
from bpe.data.base import BaseTransformer


class StandardScaler(BaseTransformer):
    """Standardize numeric columns to zero mean and unit standard deviation."""

    def __init__(self, columns: Sequence[str]) -> None:
        super().__init__(name="StandardScaler")
        self.columns = list(columns)
        self.means_: dict[str, float] = {}
        self.stds_: dict[str, float] = {}

    def fit(self, dataset: Dataset) -> StandardScaler:
        self.means_ = {}
        self.stds_ = {}
        for col in self.columns:
            vals = [float(v) for v in dataset.column(col) if v is not None]
            self.means_[col] = mean(vals) if vals else 0.0
            sigma = std(vals, ddof=0) if len(vals) > 1 else 1.0
            self.stds_[col] = sigma if sigma > 0.0 else 1.0
        self._is_fitted = True
        return self

    def transform(self, dataset: Dataset) -> Dataset:
        self._require_fitted()
        rows = [dict(r) for r in dataset.rows]
        for row in rows:
            for col in self.columns:
                raw = row.get(col)
                if raw is not None and col in self.means_:
                    row[col] = (float(raw) - self.means_[col]) / self.stds_[col]
        return Dataset(list(dataset.columns), rows, dataset.name, dict(dataset.metadata))

    def inverse_transform(self, dataset: Dataset) -> Dataset:
        self._require_fitted()
        rows = [dict(r) for r in dataset.rows]
        for row in rows:
            for col in self.columns:
                raw = row.get(col)
                if raw is not None and col in self.means_:
                    row[col] = float(raw) * self.stds_[col] + self.means_[col]
        return Dataset(list(dataset.columns), rows, dataset.name, dict(dataset.metadata))


class MinMaxScaler(BaseTransformer):
    """Scale numeric columns linearly into ``feature_range`` (default ``[0, 1]``)."""

    def __init__(
        self,
        columns: Sequence[str],
        *,
        feature_range: tuple[float, float] = (0.0, 1.0),
    ) -> None:
        super().__init__(name="MinMaxScaler")
        if feature_range[0] >= feature_range[1]:
            raise ValueError(f"Invalid feature_range: {feature_range}")
        self.columns = list(columns)
        self.feature_range = feature_range
        self.mins_: dict[str, float] = {}
        self.maxs_: dict[str, float] = {}

    def fit(self, dataset: Dataset) -> MinMaxScaler:
        self.mins_ = {}
        self.maxs_ = {}
        for col in self.columns:
            vals = [float(v) for v in dataset.column(col) if v is not None]
            self.mins_[col] = min(vals) if vals else 0.0
            self.maxs_[col] = max(vals) if vals else 1.0
        self._is_fitted = True
        return self

    def transform(self, dataset: Dataset) -> Dataset:
        self._require_fitted()
        lo, hi = self.feature_range
        span_target = hi - lo
        rows = [dict(r) for r in dataset.rows]
        for row in rows:
            for col in self.columns:
                raw = row.get(col)
                if raw is None or col not in self.mins_:
                    continue
                denom = self.maxs_[col] - self.mins_[col]
                scaled = 0.0 if denom == 0.0 else (float(raw) - self.mins_[col]) / denom
                row[col] = lo + scaled * span_target
        return Dataset(list(dataset.columns), rows, dataset.name, dict(dataset.metadata))

    def inverse_transform(self, dataset: Dataset) -> Dataset:
        self._require_fitted()
        lo, hi = self.feature_range
        span_target = hi - lo
        rows = [dict(r) for r in dataset.rows]
        for row in rows:
            for col in self.columns:
                raw = row.get(col)
                if raw is None or col not in self.mins_:
                    continue
                frac = (float(raw) - lo) / span_target
                row[col] = self.mins_[col] + frac * (self.maxs_[col] - self.mins_[col])
        return Dataset(list(dataset.columns), rows, dataset.name, dict(dataset.metadata))


class RobustScaler(BaseTransformer):
    """Center by median and scale by interquartile range (IQR)."""

    def __init__(self, columns: Sequence[str]) -> None:
        super().__init__(name="RobustScaler")
        self.columns = list(columns)
        self.medians_: dict[str, float] = {}
        self.iqrs_: dict[str, float] = {}

    def fit(self, dataset: Dataset) -> RobustScaler:
        self.medians_ = {}
        self.iqrs_ = {}
        for col in self.columns:
            vals = [float(v) for v in dataset.column(col) if v is not None]
            self.medians_[col] = median(vals) if vals else 0.0
            spread = iqr(vals) if len(vals) > 1 else 1.0
            self.iqrs_[col] = spread if spread > 0.0 else 1.0
        self._is_fitted = True
        return self

    def transform(self, dataset: Dataset) -> Dataset:
        self._require_fitted()
        rows = [dict(r) for r in dataset.rows]
        for row in rows:
            for col in self.columns:
                raw = row.get(col)
                if raw is not None and col in self.medians_:
                    row[col] = (float(raw) - self.medians_[col]) / self.iqrs_[col]
        return Dataset(list(dataset.columns), rows, dataset.name, dict(dataset.metadata))

    def inverse_transform(self, dataset: Dataset) -> Dataset:
        self._require_fitted()
        rows = [dict(r) for r in dataset.rows]
        for row in rows:
            for col in self.columns:
                raw = row.get(col)
                if raw is not None and col in self.medians_:
                    row[col] = float(raw) * self.iqrs_[col] + self.medians_[col]
        return Dataset(list(dataset.columns), rows, dataset.name, dict(dataset.metadata))


class Log1pTransformer(BaseTransformer):
    """Apply ``log(1 + x)`` to non-negative skewed numeric columns."""

    def __init__(self, columns: Sequence[str]) -> None:
        super().__init__(name="Log1pTransformer")
        self.columns = list(columns)
        self._is_fitted = True

    def fit(self, dataset: Dataset) -> Log1pTransformer:
        self._is_fitted = True
        return self

    def transform(self, dataset: Dataset) -> Dataset:
        rows = [dict(r) for r in dataset.rows]
        for row in rows:
            for col in self.columns:
                raw = row.get(col)
                if raw is None:
                    continue
                val = float(raw)
                if val <= -1.0:
                    raise ValueError(f"log1p undefined for {col}={val} (must be > -1)")
                row[col] = math.log1p(val)
        return Dataset(list(dataset.columns), rows, dataset.name, dict(dataset.metadata))

    def inverse_transform(self, dataset: Dataset) -> Dataset:
        rows = [dict(r) for r in dataset.rows]
        for row in rows:
            for col in self.columns:
                raw = row.get(col)
                if raw is not None:
                    row[col] = math.expm1(float(raw))
        return Dataset(list(dataset.columns), rows, dataset.name, dict(dataset.metadata))


class OrdinalEncoder(BaseTransformer):
    """Map categorical values to deterministic integer codes."""

    def __init__(self, columns: Sequence[str], *, unknown_value: int = -1) -> None:
        super().__init__(name="OrdinalEncoder")
        self.columns = list(columns)
        self.unknown_value = unknown_value
        self.mappings_: dict[str, dict[str, int]] = {}

    def fit(self, dataset: Dataset) -> OrdinalEncoder:
        self.mappings_ = {}
        for col in self.columns:
            categories = sorted({str(v) for v in dataset.column(col) if v is not None})
            self.mappings_[col] = {cat: idx for idx, cat in enumerate(categories)}
        self._is_fitted = True
        return self

    def transform(self, dataset: Dataset) -> Dataset:
        self._require_fitted()
        rows = [dict(r) for r in dataset.rows]
        for row in rows:
            for col in self.columns:
                raw = row.get(col)
                if raw is None or col not in self.mappings_:
                    row[col] = self.unknown_value
                else:
                    row[col] = self.mappings_[col].get(str(raw), self.unknown_value)
        return Dataset(list(dataset.columns), rows, dataset.name, dict(dataset.metadata))


class OneHotEncoder(BaseTransformer):
    """Expand categorical columns into binary indicator columns."""

    def __init__(
        self,
        columns: Sequence[str],
        *,
        drop_original: bool = True,
        drop_first: bool = False,
    ) -> None:
        super().__init__(name="OneHotEncoder")
        self.columns = list(columns)
        self.drop_original = drop_original
        self.drop_first = drop_first
        self.categories_: dict[str, list[str]] = {}

    def fit(self, dataset: Dataset) -> OneHotEncoder:
        self.categories_ = {}
        for col in self.columns:
            cats = sorted({str(v) for v in dataset.column(col) if v is not None})
            if self.drop_first and len(cats) > 1:
                cats = cats[1:]
            self.categories_[col] = cats
        self._is_fitted = True
        return self

    def transform(self, dataset: Dataset) -> Dataset:
        self._require_fitted()
        new_cols: list[str] = []
        for col in dataset.columns:
            if col in self.categories_:
                if not self.drop_original:
                    new_cols.append(col)
                for cat in self.categories_[col]:
                    new_cols.append(f"{col}={cat}")
            else:
                new_cols.append(col)
        new_rows: list[dict[str, Any]] = []
        for row in dataset.rows:
            out: dict[str, Any] = {}
            for col in dataset.columns:
                if col in self.categories_:
                    if not self.drop_original:
                        out[col] = row.get(col)
                    val_str = None if row.get(col) is None else str(row.get(col))
                    for cat in self.categories_[col]:
                        out[f"{col}={cat}"] = 1.0 if val_str == cat else 0.0
                else:
                    out[col] = row.get(col)
            new_rows.append(out)
        return Dataset(new_cols, new_rows, dataset.name, dict(dataset.metadata))


class TargetEncoder(BaseTransformer):
    """Smoothed out-of-sample mean target encoder for high-cardinality categories."""

    def __init__(
        self,
        columns: Sequence[str],
        *,
        target_column: str,
        smoothing: float = 10.0,
    ) -> None:
        super().__init__(name="TargetEncoder")
        self.columns = list(columns)
        self.target_column = target_column
        self.smoothing = max(0.0, smoothing)
        self.global_mean_: float = 0.0
        self.encodings_: dict[str, dict[str, float]] = {}

    def fit(self, dataset: Dataset) -> TargetEncoder:
        targets = [float(v) for v in dataset.column(self.target_column) if v is not None]
        self.global_mean_ = mean(targets) if targets else 0.0
        self.encodings_ = {}
        for col in self.columns:
            buckets: dict[str, list[float]] = {}
            for row in dataset.rows:
                cat = row.get(col)
                tgt = row.get(self.target_column)
                if cat is None or tgt is None:
                    continue
                buckets.setdefault(str(cat), []).append(float(tgt))
            encoded: dict[str, float] = {}
            for cat, vals in buckets.items():
                count = len(vals)
                cat_mean = mean(vals)
                weight = count / (count + self.smoothing) if (count + self.smoothing) > 0 else 1.0
                encoded[cat] = weight * cat_mean + (1.0 - weight) * self.global_mean_
            self.encodings_[col] = encoded
        self._is_fitted = True
        return self

    def transform(self, dataset: Dataset) -> Dataset:
        self._require_fitted()
        rows = [dict(r) for r in dataset.rows]
        for row in rows:
            for col in self.columns:
                raw = row.get(col)
                if raw is None or col not in self.encodings_:
                    row[col] = self.global_mean_
                else:
                    row[col] = self.encodings_[col].get(str(raw), self.global_mean_)
        return Dataset(list(dataset.columns), rows, dataset.name, dict(dataset.metadata))


class ColumnTransformer(BaseTransformer):
    """Apply multiple transformers sequentially across configured column groups."""

    def __init__(self, transformers: Mapping[str, BaseTransformer]) -> None:
        super().__init__(name="ColumnTransformer")
        self.transformers = dict(transformers)

    def fit(self, dataset: Dataset) -> ColumnTransformer:
        for transformer in self.transformers.values():
            transformer.fit(dataset)
        self._is_fitted = True
        return self

    def transform(self, dataset: Dataset) -> Dataset:
        self._require_fitted()
        current = dataset
        for transformer in self.transformers.values():
            current = transformer.transform(current)
        return current


__all__ = [
    "ColumnTransformer",
    "Log1pTransformer",
    "MinMaxScaler",
    "OneHotEncoder",
    "OrdinalEncoder",
    "RobustScaler",
    "StandardScaler",
    "TargetEncoder",
]
