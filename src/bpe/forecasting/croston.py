"""Intermittent demand forecasting: Croston, SBA, and TSB models."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Sequence

from bpe.forecasting.baselines import (
    BaseForecaster,
    ForecastResult,
    validate_horizon,
    validate_series,
)

DemandCategory = Literal["smooth", "intermittent", "erratic", "lumpy"]


@dataclass(frozen=True)
class DemandProfile:
    """ADI and CV^2 diagnostics classifying demand intermittency."""

    adi: float
    cv2: float
    zero_fraction: float
    category: DemandCategory


def classify_demand(series: Sequence[float]) -> DemandProfile:
    """Classify a demand series using Syntetos-Boylan ADI / CV^2 thresholds."""
    values = validate_series(series, min_length=1)
    non_zero = [v for v in values if v > 0.0]
    n = len(values)
    zero_fraction = (n - len(non_zero)) / n
    if not non_zero:
        return DemandProfile(adi=math.inf, cv2=0.0, zero_fraction=1.0, category="intermittent")

    adi = n / len(non_zero)
    mean_nz = math.fsum(non_zero) / len(non_zero)
    if len(non_zero) < 2 or mean_nz <= 0.0:
        cv2 = 0.0
    else:
        var_nz = math.fsum((v - mean_nz) ** 2 for v in non_zero) / (len(non_zero) - 1)
        cv2 = var_nz / (mean_nz * mean_nz)

    if adi < 1.32 and cv2 < 0.49:
        cat: DemandCategory = "smooth"
    elif adi >= 1.32 and cv2 < 0.49:
        cat = "intermittent"
    elif adi < 1.32 and cv2 >= 0.49:
        cat = "erratic"
    else:
        cat = "lumpy"
    return DemandProfile(adi=adi, cv2=cv2, zero_fraction=zero_fraction, category=cat)


class CrostonForecaster(BaseForecaster):
    """Classic Croston method smoothing non-zero demand size and interval separately."""

    def __init__(self, alpha_demand: float = 0.1, alpha_interval: float | None = None) -> None:
        super().__init__()
        if not (0.0 < alpha_demand <= 1.0):
            raise ValueError(f"alpha_demand must be in (0, 1], got {alpha_demand}")
        a_int = alpha_demand if alpha_interval is None else alpha_interval
        if not (0.0 < a_int <= 1.0):
            raise ValueError(f"alpha_interval must be in (0, 1], got {a_int}")
        self.alpha_demand = alpha_demand
        self.alpha_interval = a_int
        self._demand_hat = 0.0
        self._interval_hat = 1.0
        self._rate = 0.0

    @property
    def name(self) -> str:
        return f"croston(a={self.alpha_demand:.2f})"

    def _run_croston(self, values: Sequence[float], bias_factor: float = 1.0) -> None:
        if any(v < 0.0 for v in values):
            raise ValueError("intermittent demand forecasters require non-negative values")
        non_zero_idx = [i for i, v in enumerate(values) if v > 0.0]
        if not non_zero_idx:
            self._demand_hat = 0.0
            self._interval_hat = math.inf
            self._rate = 0.0
            self._fitted_values = [0.0 for _ in values]
            return

        first = non_zero_idx[0]
        z = values[first]
        p = float(first + 1)
        fitted: list[float] = []
        periods_since = 0

        for idx, y in enumerate(values):
            rate = bias_factor * (z / p) if p > 0.0 else 0.0
            fitted.append(rate if idx > first else z / p)
            periods_since += 1
            if idx == first:
                periods_since = 0
                continue
            if y > 0.0:
                z = self.alpha_demand * y + (1.0 - self.alpha_demand) * z
                p = self.alpha_interval * periods_since + (1.0 - self.alpha_interval) * p
                periods_since = 0

        self._demand_hat = z
        self._interval_hat = p
        self._rate = bias_factor * (z / p) if p > 0.0 else 0.0
        self._fitted_values = fitted

    def fit(self, series: Sequence[float]) -> CrostonForecaster:
        values = validate_series(series, min_length=2)
        self._history = values
        self._run_croston(values, bias_factor=1.0)
        self._fitted = True
        return self

    def predict(self, horizon: int) -> ForecastResult:
        self._require_fitted()
        h = validate_horizon(horizon)
        return ForecastResult(
            point=[self._rate for _ in range(h)],
            horizon=h,
            model_name=self.name,
            fitted=list(self._fitted_values),
            metadata={
                "demand_hat": self._demand_hat,
                "interval_hat": self._interval_hat,
                "rate": self._rate,
            },
        )


class SBAForecaster(CrostonForecaster):
    """Syntetos-Boylan Approximation correcting Croston's positive inversion bias."""

    @property
    def name(self) -> str:
        return f"sba(a={self.alpha_demand:.2f})"

    def fit(self, series: Sequence[float]) -> SBAForecaster:
        values = validate_series(series, min_length=2)
        self._history = values
        bias_factor = 1.0 - self.alpha_interval / 2.0
        self._run_croston(values, bias_factor=bias_factor)
        self._fitted = True
        return self


class TSBForecaster(BaseForecaster):
    """Teunter-Syntetos-Babai method updating demand probability every period."""

    def __init__(self, alpha_demand: float = 0.2, alpha_prob: float = 0.2) -> None:
        super().__init__()
        if not (0.0 < alpha_demand <= 1.0):
            raise ValueError(f"alpha_demand must be in (0, 1], got {alpha_demand}")
        if not (0.0 < alpha_prob <= 1.0):
            raise ValueError(f"alpha_prob must be in (0, 1], got {alpha_prob}")
        self.alpha_demand = alpha_demand
        self.alpha_prob = alpha_prob
        self._demand_hat = 0.0
        self._prob_hat = 0.0
        self._rate = 0.0

    @property
    def name(self) -> str:
        return f"tsb(ad={self.alpha_demand:.2f},ap={self.alpha_prob:.2f})"

    def fit(self, series: Sequence[float]) -> TSBForecaster:
        values = validate_series(series, min_length=2)
        if any(v < 0.0 for v in values):
            raise ValueError("TSB requires non-negative values")
        self._history = values
        non_zero = [v for v in values if v > 0.0]
        if not non_zero:
            self._demand_hat = 0.0
            self._prob_hat = 0.0
            self._rate = 0.0
            self._fitted_values = [0.0 for _ in values]
            self._fitted = True
            return self

        z = non_zero[0]
        p = len(non_zero) / len(values)
        fitted: list[float] = []
        for y in values:
            fitted.append(p * z)
            if y > 0.0:
                z = self.alpha_demand * y + (1.0 - self.alpha_demand) * z
                p = self.alpha_prob * 1.0 + (1.0 - self.alpha_prob) * p
            else:
                p = (1.0 - self.alpha_prob) * p

        self._demand_hat = z
        self._prob_hat = p
        self._rate = p * z
        self._fitted_values = fitted
        self._fitted = True
        return self

    def predict(self, horizon: int) -> ForecastResult:
        self._require_fitted()
        h = validate_horizon(horizon)
        return ForecastResult(
            point=[self._rate for _ in range(h)],
            horizon=h,
            model_name=self.name,
            fitted=list(self._fitted_values),
            metadata={
                "demand_hat": self._demand_hat,
                "prob_hat": self._prob_hat,
                "rate": self._rate,
            },
        )
