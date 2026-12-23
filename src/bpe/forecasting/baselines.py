"""Core forecasting protocols, result containers, and baseline models."""

from __future__ import annotations

import math
import statistics
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence, runtime_checkable


@dataclass(frozen=True)
class ForecastResult:
    """Structured container for multi-step time-series forecasts."""

    point: list[float]
    horizon: int
    model_name: str
    lower: list[float] | None = None
    upper: list[float] | None = None
    fitted: list[float] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {self.horizon}")
        if len(self.point) != self.horizon:
            raise ValueError(
                f"len(point)={len(self.point)} does not match horizon={self.horizon}"
            )
        if self.lower is not None and len(self.lower) != self.horizon:
            raise ValueError("len(lower) must match horizon")
        if self.upper is not None and len(self.upper) != self.horizon:
            raise ValueError("len(upper) must match horizon")


@runtime_checkable
class Forecaster(Protocol):
    """Structural protocol implemented by all BPE forecasting models."""

    @property
    def name(self) -> str:
        """Human-readable identifier for the forecaster."""
        ...

    def fit(self, series: Sequence[float]) -> Forecaster:
        """Fit the forecaster to historical observations."""
        ...

    def predict(self, horizon: int) -> ForecastResult:
        """Produce forecasts for ``horizon`` future steps."""
        ...

    def fit_predict(self, series: Sequence[float], horizon: int) -> ForecastResult:
        """Fit on ``series`` and immediately forecast ``horizon`` steps ahead."""
        ...


def validate_series(series: Sequence[float], min_length: int = 1) -> list[float]:
    """Convert a numeric sequence to validated finite floats."""
    values = [float(x) for x in series]
    if len(values) < min_length:
        raise ValueError(
            f"series must contain at least {min_length} observation(s), got {len(values)}"
        )
    for idx, val in enumerate(values):
        if not math.isfinite(val):
            raise ValueError(f"series contains non-finite value at index {idx}: {val}")
    return values


def validate_horizon(horizon: int) -> int:
    """Validate that forecast horizon is a positive integer."""
    if not isinstance(horizon, int) or isinstance(horizon, bool) or horizon < 1:
        raise ValueError(f"horizon must be a positive integer, got {horizon!r}")
    return horizon


class BaseForecaster(ABC):
    """Abstract base class providing shared validation and helper methods."""

    def __init__(self) -> None:
        self._fitted: bool = False
        self._history: list[float] = []
        self._fitted_values: list[float] = []

    @property
    @abstractmethod
    def name(self) -> str:
        """Model name used in forecast metadata."""

    @property
    def is_fitted(self) -> bool:
        """Whether ``fit`` has been called successfully."""
        return self._fitted

    @property
    def residuals(self) -> list[float]:
        """In-sample residuals (observed minus fitted) where defined."""
        self._require_fitted()
        if not self._fitted_values:
            return []
        return [
            obs - fit
            for obs, fit in zip(self._history, self._fitted_values)
            if math.isfinite(fit)
        ]

    def _require_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError(f"{self.name} must be fitted before calling predict()")

    @abstractmethod
    def fit(self, series: Sequence[float]) -> BaseForecaster:
        """Fit model state from historical observations."""

    @abstractmethod
    def predict(self, horizon: int) -> ForecastResult:
        """Generate ``horizon``-step-ahead forecasts."""

    def fit_predict(self, series: Sequence[float], horizon: int) -> ForecastResult:
        """Convenience wrapper executing ``fit`` followed by ``predict``."""
        return self.fit(series).predict(horizon)


class NaiveForecaster(BaseForecaster):
    """Random-walk baseline repeating the last observed value."""

    @property
    def name(self) -> str:
        return "naive"

    def fit(self, series: Sequence[float]) -> NaiveForecaster:
        values = validate_series(series, min_length=1)
        self._history = values
        self._last = values[-1]
        self._fitted_values = [math.nan] + values[:-1]
        self._fitted = True
        return self

    def predict(self, horizon: int) -> ForecastResult:
        self._require_fitted()
        h = validate_horizon(horizon)
        point = [self._last for _ in range(h)]
        return ForecastResult(
            point=point,
            horizon=h,
            model_name=self.name,
            fitted=list(self._fitted_values),
            metadata={"last_value": self._last},
        )


class SeasonalNaiveForecaster(BaseForecaster):
    """Repeats values from the corresponding phase of the last seasonal cycle."""

    def __init__(self, season_length: int) -> None:
        super().__init__()
        if season_length < 1:
            raise ValueError(f"season_length must be >= 1, got {season_length}")
        self.season_length = season_length
        self._tail: list[float] = []

    @property
    def name(self) -> str:
        return f"seasonal_naive(m={self.season_length})"

    def fit(self, series: Sequence[float]) -> SeasonalNaiveForecaster:
        values = validate_series(series, min_length=self.season_length)
        m = self.season_length
        self._history = values
        self._tail = values[-m:]
        self._fitted_values = [math.nan if i < m else values[i - m] for i in range(len(values))]
        self._fitted = True
        return self

    def predict(self, horizon: int) -> ForecastResult:
        self._require_fitted()
        h = validate_horizon(horizon)
        m = self.season_length
        point = [self._tail[step % m] for step in range(h)]
        return ForecastResult(
            point=point,
            horizon=h,
            model_name=self.name,
            fitted=list(self._fitted_values),
            metadata={"season_length": m},
        )


class DriftForecaster(BaseForecaster):
    """Linearly extrapolates the average historical change per period."""

    @property
    def name(self) -> str:
        return "drift"

    def fit(self, series: Sequence[float]) -> DriftForecaster:
        values = validate_series(series, min_length=2)
        self._history = values
        self._last = values[-1]
        self._slope = (values[-1] - values[0]) / (len(values) - 1)
        fitted: list[float] = [math.nan]
        for i in range(1, len(values)):
            local_slope = (values[i - 1] - values[0]) / i if i > 0 else 0.0
            fitted.append(values[i - 1] + (local_slope if i > 1 else 0.0))
        self._fitted_values = fitted
        self._fitted = True
        return self

    def predict(self, horizon: int) -> ForecastResult:
        self._require_fitted()
        h = validate_horizon(horizon)
        point = [self._last + (step + 1) * self._slope for step in range(h)]
        return ForecastResult(
            point=point,
            horizon=h,
            model_name=self.name,
            fitted=list(self._fitted_values),
            metadata={"last_value": self._last, "slope": self._slope},
        )


class MeanForecaster(BaseForecaster):
    """Forecasts the arithmetic mean of the training series."""

    @property
    def name(self) -> str:
        return "mean"

    def fit(self, series: Sequence[float]) -> MeanForecaster:
        values = validate_series(series, min_length=1)
        self._history = values
        self._mean = math.fsum(values) / len(values)
        self._fitted_values = [self._mean for _ in values]
        self._fitted = True
        return self

    def predict(self, horizon: int) -> ForecastResult:
        self._require_fitted()
        h = validate_horizon(horizon)
        return ForecastResult(
            point=[self._mean for _ in range(h)],
            horizon=h,
            model_name=self.name,
            fitted=list(self._fitted_values),
            metadata={"mean": self._mean},
        )


class MedianForecaster(BaseForecaster):
    """Robust baseline forecasting the sample median of the training series."""

    @property
    def name(self) -> str:
        return "median"

    def fit(self, series: Sequence[float]) -> MedianForecaster:
        values = validate_series(series, min_length=1)
        self._history = values
        self._median = float(statistics.median(values))
        self._fitted_values = [self._median for _ in values]
        self._fitted = True
        return self

    def predict(self, horizon: int) -> ForecastResult:
        self._require_fitted()
        h = validate_horizon(horizon)
        return ForecastResult(
            point=[self._median for _ in range(h)],
            horizon=h,
            model_name=self.name,
            fitted=list(self._fitted_values),
            metadata={"median": self._median},
        )
