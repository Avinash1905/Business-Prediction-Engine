"""Core domain models for time series, tabular datasets, forecasts, and jobs."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Iterable, Mapping, Sequence
from uuid import uuid4


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Frequency(str, Enum):
    """Canonical observation frequencies for business time series."""

    HOURLY = "H"
    DAILY = "D"
    BUSINESS_DAILY = "B"
    WEEKLY = "W"
    MONTHLY = "M"
    QUARTERLY = "Q"
    YEARLY = "Y"
    IRREGULAR = "I"

    @property
    def periods_per_year(self) -> float:
        """Approximate number of observations per calendar year."""
        return {
            Frequency.HOURLY: 8760.0,
            Frequency.DAILY: 365.25,
            Frequency.BUSINESS_DAILY: 252.0,
            Frequency.WEEKLY: 52.1775,
            Frequency.MONTHLY: 12.0,
            Frequency.QUARTERLY: 4.0,
            Frequency.YEARLY: 1.0,
            Frequency.IRREGULAR: 1.0,
        }[self]

    @property
    def default_seasonal_period(self) -> int:
        """Typical primary seasonal cycle length in observations."""
        return {
            Frequency.HOURLY: 24,
            Frequency.DAILY: 7,
            Frequency.BUSINESS_DAILY: 5,
            Frequency.WEEKLY: 52,
            Frequency.MONTHLY: 12,
            Frequency.QUARTERLY: 4,
            Frequency.YEARLY: 1,
            Frequency.IRREGULAR: 1,
        }[self]


class JobStatus(str, Enum):
    """Lifecycle states for asynchronous training or forecasting jobs."""

    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class SeriesPoint:
    """Single timestamped observation within a univariate time series."""

    timestamp: datetime
    value: float | None
    is_imputed: bool = False
    is_outlier: bool = False
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the observation to a JSON-compatible dictionary."""
        return {
            "timestamp": self.timestamp.isoformat(),
            "value": self.value,
            "is_imputed": self.is_imputed,
            "is_outlier": self.is_outlier,
            "metadata": dict(self.metadata),
        }


@dataclass(slots=True)
class TimeSeries:
    """Ordered univariate time series with frequency and metadata."""

    name: str
    points: list[SeriesPoint]
    frequency: Frequency = Frequency.DAILY
    unit: str = ""
    tags: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.points.sort(key=lambda pt: pt.timestamp)

    def __len__(self) -> int:
        return len(self.points)

    @property
    def timestamps(self) -> list[datetime]:
        """Return all observation timestamps in ascending order."""
        return [pt.timestamp for pt in self.points]

    @property
    def values(self) -> list[float | None]:
        """Return raw observation values (may contain ``None``)."""
        return [pt.value for pt in self.points]

    @property
    def non_null_values(self) -> list[float]:
        """Return only non-null numeric observation values."""
        return [float(pt.value) for pt in self.points if pt.value is not None]

    @property
    def missing_count(self) -> int:
        """Count observations whose value is ``None``."""
        return sum(1 for pt in self.points if pt.value is None)

    @property
    def missing_ratio(self) -> float:
        """Fraction of observations with missing values."""
        if not self.points:
            return 0.0
        return self.missing_count / len(self.points)

    @property
    def start(self) -> datetime | None:
        """Earliest timestamp in the series, or ``None`` if empty."""
        return self.points[0].timestamp if self.points else None

    @property
    def end(self) -> datetime | None:
        """Latest timestamp in the series, or ``None`` if empty."""
        return self.points[-1].timestamp if self.points else None

    def slice_range(self, start: datetime | None = None, end: datetime | None = None) -> TimeSeries:
        """Return a new ``TimeSeries`` bounded inclusively by ``start`` and ``end``."""
        filtered = [
            pt
            for pt in self.points
            if (start is None or pt.timestamp >= start) and (end is None or pt.timestamp <= end)
        ]
        return TimeSeries(
            name=self.name,
            points=filtered,
            frequency=self.frequency,
            unit=self.unit,
            tags=dict(self.tags),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the full time series to a dictionary."""
        return {
            "name": self.name,
            "frequency": self.frequency.value,
            "unit": self.unit,
            "tags": dict(self.tags),
            "points": [pt.to_dict() for pt in self.points],
        }


@dataclass(slots=True)
class Dataset:
    """Lightweight row-oriented tabular dataset without mandatory third-party deps."""

    columns: list[str]
    rows: list[dict[str, Any]]
    name: str = "dataset"
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_records(
        cls,
        records: Iterable[Mapping[str, Any]],
        *,
        name: str = "dataset",
        columns: Sequence[str] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> Dataset:
        """Construct a ``Dataset`` from an iterable of record dictionaries."""
        row_list = [dict(record) for record in records]
        if columns is not None:
            col_list = list(columns)
        else:
            seen: dict[str, None] = {}
            for row in row_list:
                for key in row:
                    seen.setdefault(key, None)
            col_list = list(seen.keys())
        return cls(
            columns=col_list,
            rows=row_list,
            name=name,
            metadata=dict(metadata) if metadata else {},
        )

    def __len__(self) -> int:
        return len(self.rows)

    @property
    def shape(self) -> tuple[int, int]:
        """Return ``(n_rows, n_columns)``."""
        return (len(self.rows), len(self.columns))

    def column(self, name: str) -> list[Any]:
        """Return all values in column ``name`` preserving row order."""
        if name not in self.columns:
            raise KeyError(f"Unknown column: {name!r}")
        return [row.get(name) for row in self.rows]

    def select(self, columns: Sequence[str]) -> Dataset:
        """Return a new ``Dataset`` containing only the requested columns."""
        missing = [c for c in columns if c not in self.columns]
        if missing:
            raise KeyError(f"Unknown columns: {missing}")
        col_list = list(columns)
        new_rows = [{col: row.get(col) for col in col_list} for row in self.rows]
        return Dataset(
            columns=col_list,
            rows=new_rows,
            name=self.name,
            metadata=dict(self.metadata),
        )

    def filter_rows(self, predicate: Callable[[dict[str, Any]], bool]) -> Dataset:
        """Return a new ``Dataset`` containing rows matching ``predicate``."""
        return Dataset(
            columns=list(self.columns),
            rows=[dict(row) for row in self.rows if predicate(row)],
            name=self.name,
            metadata=dict(self.metadata),
        )

    def head(self, n: int = 5) -> Dataset:
        """Return the first ``n`` rows as a new ``Dataset``."""
        return Dataset(
            columns=list(self.columns),
            rows=[dict(row) for row in self.rows[: max(0, n)]],
            name=self.name,
            metadata=dict(self.metadata),
        )

    def to_time_series(
        self,
        *,
        date_column: str,
        value_column: str,
        name: str | None = None,
        frequency: Frequency = Frequency.DAILY,
    ) -> TimeSeries:
        """Project two columns into a ``TimeSeries`` instance."""
        points: list[SeriesPoint] = []
        for row in self.rows:
            raw_ts = row.get(date_column)
            if isinstance(raw_ts, datetime):
                ts = raw_ts
            elif isinstance(raw_ts, str):
                ts = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
            else:
                raise TypeError(f"Unsupported timestamp value in {date_column!r}: {raw_ts!r}")
            raw_val = row.get(value_column)
            val = None if raw_val is None else float(raw_val)
            points.append(SeriesPoint(timestamp=ts, value=val))
        return TimeSeries(name=name or value_column, points=points, frequency=frequency)


@dataclass(frozen=True, slots=True)
class ForecastPoint:
    """Single future step prediction with optional prediction interval."""

    timestamp: datetime
    point: float
    lower: float | None = None
    upper: float | None = None

    @property
    def interval_width(self) -> float | None:
        """Width of the prediction interval if both bounds are present."""
        if self.lower is None or self.upper is None:
            return None
        return self.upper - self.lower

    def to_dict(self) -> dict[str, Any]:
        """Serialize the forecast point to a JSON-compatible dictionary."""
        return {
            "timestamp": self.timestamp.isoformat(),
            "point": self.point,
            "lower": self.lower,
            "upper": self.upper,
        }


@dataclass(slots=True)
class ForecastResult:
    """Complete output of a forecasting run."""

    model_name: str
    target_name: str
    horizon: int
    points: list[ForecastPoint]
    confidence_level: float = 0.95
    generated_at: datetime = field(default_factory=_utc_now)
    metrics: dict[str, float] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def predictions(self) -> list[float]:
        """List of point forecasts across the horizon."""
        return [pt.point for pt in self.points]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the forecast result to a dictionary."""
        return {
            "model_name": self.model_name,
            "target_name": self.target_name,
            "horizon": self.horizon,
            "confidence_level": self.confidence_level,
            "generated_at": self.generated_at.isoformat(),
            "metrics": dict(self.metrics),
            "diagnostics": dict(self.diagnostics),
            "points": [pt.to_dict() for pt in self.points],
        }


@dataclass(frozen=True, slots=True)
class ModelMetadata:
    """Provenance and capability descriptor for a trained forecasting model."""

    model_id: str
    name: str
    version: str
    trained_at: datetime = field(default_factory=_utc_now)
    hyperparameters: Mapping[str, Any] = field(default_factory=dict)
    metrics: Mapping[str, float] = field(default_factory=dict)
    feature_names: tuple[str, ...] = ()
    tags: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class EvaluationMetric:
    """Named scalar evaluation metric with optimization direction."""

    name: str
    value: float
    lower_is_better: bool = True
    window: str = "holdout"


@dataclass(slots=True)
class JobRecord:
    """Tracking record for asynchronous training, evaluation, or batch jobs."""

    job_type: str
    job_id: str = field(default_factory=lambda: uuid4().hex)
    status: JobStatus = JobStatus.PENDING
    created_at: datetime = field(default_factory=_utc_now)
    updated_at: datetime = field(default_factory=_utc_now)
    payload: dict[str, Any] = field(default_factory=dict)
    result: dict[str, Any] | None = None
    error: str | None = None

    def mark(
        self,
        status: JobStatus,
        *,
        result: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        """Transition the job status and refresh ``updated_at``."""
        self.status = status
        self.updated_at = _utc_now()
        if result is not None:
            self.result = result
        if error is not None:
            self.error = error


__all__ = [
    "Dataset",
    "EvaluationMetric",
    "ForecastPoint",
    "ForecastResult",
    "Frequency",
    "JobRecord",
    "JobStatus",
    "ModelMetadata",
    "SeriesPoint",
    "TimeSeries",
]
