"""Outlier detection, clipping, winsorization, and robust replacement utilities."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Sequence

from bpe.core.linalg import mean, median, quantile, std
from bpe.core.models import Dataset, SeriesPoint, TimeSeries
from bpe.data.base import BaseTransformer

_MAD_CONSISTENCY_CONSTANT = 0.6744897501960817


class OutlierMethod(str, Enum):
    """Statistical criteria for identifying anomalous numeric observations."""

    IQR = "iqr"
    ZSCORE = "zscore"
    MODIFIED_ZSCORE = "modified_zscore"
    PERCENTILE = "percentile"


@dataclass(slots=True)
class OutlierReport:
    """Diagnostic summary emitted by ``OutlierDetector``."""

    method: OutlierMethod
    lower_bound: float
    upper_bound: float
    indices: list[int]
    values: list[float]
    total_count: int

    @property
    def outlier_count(self) -> int:
        return len(self.indices)

    @property
    def outlier_ratio(self) -> float:
        return self.outlier_count / self.total_count if self.total_count else 0.0


def compute_bounds(
    values: Sequence[float],
    *,
    method: OutlierMethod | str = OutlierMethod.IQR,
    threshold: float | None = None,
    lower_percentile: float = 0.01,
    upper_percentile: float = 0.99,
) -> tuple[float, float]:
    """Compute ``(lower_bound, upper_bound)`` for a numeric sequence."""
    if not values:
        return (0.0, 0.0)
    resolved = OutlierMethod(method)
    if resolved is OutlierMethod.IQR:
        factor = 1.5 if threshold is None else threshold
        q1 = quantile(values, 0.25)
        q3 = quantile(values, 0.75)
        spread = q3 - q1
        return (q1 - factor * spread, q3 + factor * spread)
    if resolved is OutlierMethod.ZSCORE:
        z = 3.0 if threshold is None else threshold
        mu = mean(values)
        sigma = std(values, ddof=0) if len(values) > 1 else 0.0
        return (mu - z * sigma, mu + z * sigma)
    if resolved is OutlierMethod.MODIFIED_ZSCORE:
        mz = 3.5 if threshold is None else threshold
        med = median(values)
        abs_devs = [abs(x - med) for x in values]
        mad = median(abs_devs)
        if mad == 0.0:
            return (min(values), max(values))
        half_width = (mz * mad) / _MAD_CONSISTENCY_CONSTANT
        return (med - half_width, med + half_width)
    if resolved is OutlierMethod.PERCENTILE:
        if not (0.0 <= lower_percentile < upper_percentile <= 1.0):
            raise ValueError("Expected 0 <= lower_percentile < upper_percentile <= 1")
        return (quantile(values, lower_percentile), quantile(values, upper_percentile))
    raise ValueError(f"Unsupported outlier method: {resolved}")


class OutlierDetector:
    """Detect anomalous values in numeric sequences or ``TimeSeries``."""

    def __init__(
        self,
        *,
        method: OutlierMethod | str = OutlierMethod.IQR,
        threshold: float | None = None,
        lower_percentile: float = 0.01,
        upper_percentile: float = 0.99,
    ) -> None:
        self.method = OutlierMethod(method)
        self.threshold = threshold
        self.lower_percentile = lower_percentile
        self.upper_percentile = upper_percentile

    def detect(self, values: Sequence[float | None]) -> OutlierReport:
        """Analyze ``values`` and return indices falling outside computed bounds."""
        non_null = [float(v) for v in values if v is not None]
        if not non_null:
            return OutlierReport(self.method, 0.0, 0.0, [], [], len(values))
        lower, upper = compute_bounds(
            non_null,
            method=self.method,
            threshold=self.threshold,
            lower_percentile=self.lower_percentile,
            upper_percentile=self.upper_percentile,
        )
        indices: list[int] = []
        flagged_values: list[float] = []
        for idx, raw in enumerate(values):
            if raw is None:
                continue
            val = float(raw)
            if val < lower or val > upper:
                indices.append(idx)
                flagged_values.append(val)
        return OutlierReport(
            method=self.method,
            lower_bound=lower,
            upper_bound=upper,
            indices=indices,
            values=flagged_values,
            total_count=len(values),
        )

    def flag_series(self, series: TimeSeries) -> TimeSeries:
        """Return a copy of ``series`` with ``is_outlier`` flags populated."""
        report = self.detect(series.values)
        outlier_set = set(report.indices)
        points = [
            SeriesPoint(
                timestamp=pt.timestamp,
                value=pt.value,
                is_imputed=pt.is_imputed,
                is_outlier=(idx in outlier_set),
                metadata=dict(pt.metadata),
            )
            for idx, pt in enumerate(series.points)
        ]
        return TimeSeries(
            name=series.name,
            points=points,
            frequency=series.frequency,
            unit=series.unit,
            tags=dict(series.tags),
        )


class OutlierClipper(BaseTransformer):
    """Learn per-column outlier bounds on training data and clip values to range."""

    def __init__(
        self,
        columns: Sequence[str],
        *,
        method: OutlierMethod | str = OutlierMethod.IQR,
        threshold: float | None = None,
        lower_percentile: float = 0.01,
        upper_percentile: float = 0.99,
    ) -> None:
        super().__init__(name="OutlierClipper")
        self.columns = list(columns)
        self.method = OutlierMethod(method)
        self.threshold = threshold
        self.lower_percentile = lower_percentile
        self.upper_percentile = upper_percentile
        self.bounds_: dict[str, tuple[float, float]] = {}

    def fit(self, dataset: Dataset) -> OutlierClipper:
        self.bounds_ = {}
        for col in self.columns:
            if col not in dataset.columns:
                continue
            non_null = [float(v) for v in dataset.column(col) if v is not None]
            if non_null:
                self.bounds_[col] = compute_bounds(
                    non_null,
                    method=self.method,
                    threshold=self.threshold,
                    lower_percentile=self.lower_percentile,
                    upper_percentile=self.upper_percentile,
                )
        self._is_fitted = True
        return self

    def transform(self, dataset: Dataset) -> Dataset:
        self._require_fitted()
        new_rows = [dict(row) for row in dataset.rows]
        for col, (lower, upper) in self.bounds_.items():
            if col not in dataset.columns:
                continue
            for row in new_rows:
                raw = row.get(col)
                if raw is not None:
                    val = float(raw)
                    row[col] = max(lower, min(upper, val))
        return Dataset(
            columns=list(dataset.columns),
            rows=new_rows,
            name=dataset.name,
            metadata=dict(dataset.metadata),
        )


def winsorize(
    values: Sequence[float | None],
    *,
    lower_q: float = 0.05,
    upper_q: float = 0.95,
) -> list[float | None]:
    """Clamp extreme values to the ``[lower_q, upper_q]`` quantile interval."""
    non_null = [float(v) for v in values if v is not None]
    if not non_null:
        return list(values)
    lo = quantile(non_null, lower_q)
    hi = quantile(non_null, upper_q)
    return [None if v is None else max(lo, min(hi, float(v))) for v in values]


def replace_outliers_with_median(
    values: Sequence[float | None],
    *,
    method: OutlierMethod | str = OutlierMethod.MODIFIED_ZSCORE,
    threshold: float | None = None,
) -> list[float | None]:
    """Replace detected outlier entries with the column/series median."""
    non_null = [float(v) for v in values if v is not None]
    if not non_null:
        return list(values)
    detector = OutlierDetector(method=method, threshold=threshold)
    report = detector.detect(values)
    outlier_set = set(report.indices)
    med = median(non_null)
    return [med if idx in outlier_set else v for idx, v in enumerate(values)]


__all__ = [
    "OutlierClipper",
    "OutlierDetector",
    "OutlierMethod",
    "OutlierReport",
    "compute_bounds",
    "replace_outliers_with_median",
    "winsorize",
]
