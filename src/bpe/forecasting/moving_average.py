"""Moving average and simple exponential smoothing forecasters."""

from __future__ import annotations

import math
from typing import Sequence

from bpe.forecasting.baselines import (
    BaseForecaster,
    ForecastResult,
    validate_horizon,
    validate_series,
)


class SimpleMovingAverage(BaseForecaster):
    """Unweighted moving average forecaster with optional recursive rollout."""

    def __init__(self, window: int, recursive: bool = False) -> None:
        super().__init__()
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        self.window = window
        self.recursive = recursive
        self._buffer: list[float] = []

    @property
    def name(self) -> str:
        return f"sma(w={self.window})"

    def fit(self, series: Sequence[float]) -> SimpleMovingAverage:
        values = validate_series(series, min_length=self.window)
        self._history = values
        w = self.window
        fitted: list[float] = []
        running = 0.0
        for idx, val in enumerate(values):
            if idx < w:
                fitted.append(math.nan)
            else:
                fitted.append(running / w)
            running += val
            if idx >= w:
                running -= values[idx - w]
        self._fitted_values = fitted
        self._buffer = values[-w:]
        self._fitted = True
        return self

    def predict(self, horizon: int) -> ForecastResult:
        self._require_fitted()
        h = validate_horizon(horizon)
        w = self.window
        if not self.recursive:
            mean_val = math.fsum(self._buffer) / w
            point = [mean_val for _ in range(h)]
        else:
            buf = list(self._buffer)
            point = []
            for _ in range(h):
                nxt = math.fsum(buf[-w:]) / w
                point.append(nxt)
                buf.append(nxt)
        return ForecastResult(
            point=point,
            horizon=h,
            model_name=self.name,
            fitted=list(self._fitted_values),
            metadata={"window": w, "recursive": self.recursive},
        )


class WeightedMovingAverage(BaseForecaster):
    """Weighted moving average assigning higher weights to recent observations."""

    def __init__(
        self,
        window: int | None = None,
        weights: Sequence[float] | None = None,
        recursive: bool = False,
    ) -> None:
        super().__init__()
        if weights is None:
            if window is None or window < 1:
                raise ValueError("Provide either a positive window or explicit weights")
            raw_weights = [float(i) for i in range(1, window + 1)]
        else:
            raw_weights = [float(w) for w in weights]
            if not raw_weights or any(w < 0.0 or not math.isfinite(w) for w in raw_weights):
                raise ValueError("weights must be non-empty, finite, and non-negative")
            if window is not None and window != len(raw_weights):
                raise ValueError("window must match len(weights) when both are specified")
        total = math.fsum(raw_weights)
        if total <= 0.0:
            raise ValueError("sum of weights must be strictly positive")
        self.weights: list[float] = [w / total for w in raw_weights]
        self.window: int = len(self.weights)
        self.recursive = recursive
        self._buffer: list[float] = []

    @property
    def name(self) -> str:
        return f"wma(w={self.window})"

    def _dot(self, segment: Sequence[float]) -> float:
        return math.fsum(v * w for v, w in zip(segment, self.weights))

    def fit(self, series: Sequence[float]) -> WeightedMovingAverage:
        values = validate_series(series, min_length=self.window)
        self._history = values
        w = self.window
        self._fitted_values = [
            math.nan if i < w else self._dot(values[i - w : i]) for i in range(len(values))
        ]
        self._buffer = values[-w:]
        self._fitted = True
        return self

    def predict(self, horizon: int) -> ForecastResult:
        self._require_fitted()
        h = validate_horizon(horizon)
        if not self.recursive:
            val = self._dot(self._buffer)
            point = [val for _ in range(h)]
        else:
            buf = list(self._buffer)
            point = []
            for _ in range(h):
                nxt = self._dot(buf[-self.window :])
                point.append(nxt)
                buf.append(nxt)
        return ForecastResult(
            point=point,
            horizon=h,
            model_name=self.name,
            fitted=list(self._fitted_values),
            metadata={"window": self.window, "weights": list(self.weights)},
        )


class DoubleMovingAverage(BaseForecaster):
    """Brown's double moving average for short-horizon linear trend projection."""

    def __init__(self, window: int) -> None:
        super().__init__()
        if window < 2:
            raise ValueError(f"window must be >= 2, got {window}")
        self.window = window
        self._level = 0.0
        self._slope = 0.0

    @property
    def name(self) -> str:
        return f"dma(w={self.window})"

    def fit(self, series: Sequence[float]) -> DoubleMovingAverage:
        w = self.window
        values = validate_series(series, min_length=2 * w - 1)
        self._history = values

        sma1: list[float] = []
        for i in range(len(values)):
            if i + 1 < w:
                sma1.append(math.nan)
            else:
                sma1.append(math.fsum(values[i + 1 - w : i + 1]) / w)

        sma2: list[float] = []
        for i in range(len(values)):
            if i + 1 < 2 * w - 1:
                sma2.append(math.nan)
            else:
                sma2.append(math.fsum(sma1[i + 1 - w : i + 1]) / w)

        fitted = [math.nan] * len(values)
        for i in range(2 * w - 1, len(values)):
            level = 2.0 * sma1[i - 1] - sma2[i - 1]
            slope = (2.0 / (w - 1)) * (sma1[i - 1] - sma2[i - 1])
            fitted[i] = level + slope

        self._fitted_values = fitted
        self._level = 2.0 * sma1[-1] - sma2[-1]
        self._slope = (2.0 / (w - 1)) * (sma1[-1] - sma2[-1])
        self._fitted = True
        return self

    def predict(self, horizon: int) -> ForecastResult:
        self._require_fitted()
        h = validate_horizon(horizon)
        point = [self._level + (step + 1) * self._slope for step in range(h)]
        return ForecastResult(
            point=point,
            horizon=h,
            model_name=self.name,
            fitted=list(self._fitted_values),
            metadata={"window": self.window, "level": self._level, "slope": self._slope},
        )


class SimpleExponentialSmoothing(BaseForecaster):
    """Single exponential smoothing (SES) with optional SSE grid optimization."""

    def __init__(
        self,
        alpha: float | None = None,
        optimize: bool = True,
        grid_steps: int = 99,
    ) -> None:
        super().__init__()
        if alpha is not None and not (0.0 < alpha <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        if grid_steps < 5:
            raise ValueError(f"grid_steps must be >= 5, got {grid_steps}")
        self.alpha = alpha
        self.optimize = optimize
        self.grid_steps = grid_steps
        self.fitted_alpha_: float = 0.3
        self._level: float = 0.0

    @property
    def name(self) -> str:
        return f"ses(alpha={self.fitted_alpha_:.3f})"

    @staticmethod
    def _run_ses(values: Sequence[float], alpha: float) -> tuple[list[float], float, float]:
        level = values[0]
        fitted: list[float] = [level]
        sse = 0.0
        for idx in range(1, len(values)):
            pred = level
            fitted.append(pred)
            err = values[idx] - pred
            sse += err * err
            level = alpha * values[idx] + (1.0 - alpha) * level
        return fitted, level, sse

    def fit(self, series: Sequence[float]) -> SimpleExponentialSmoothing:
        values = validate_series(series, min_length=2)
        self._history = values

        if self.alpha is not None:
            chosen_alpha = self.alpha
            fitted, level, sse = self._run_ses(values, chosen_alpha)
        elif not self.optimize:
            chosen_alpha = 0.3
            fitted, level, sse = self._run_ses(values, chosen_alpha)
        else:
            best_alpha = 0.3
            best_sse = math.inf
            best_fitted: list[float] = []
            best_level = values[0]
            for k in range(1, self.grid_steps + 1):
                candidate = k / (self.grid_steps + 1)
                cand_fitted, cand_level, cand_sse = self._run_ses(values, candidate)
                if cand_sse < best_sse:
                    best_sse = cand_sse
                    best_alpha = candidate
                    best_fitted = cand_fitted
                    best_level = cand_level
            chosen_alpha = best_alpha
            fitted, level, sse = best_fitted, best_level, best_sse

        self.fitted_alpha_ = chosen_alpha
        self._fitted_values = fitted
        self._level = level
        self._sse = sse
        self._fitted = True
        return self

    def predict(self, horizon: int) -> ForecastResult:
        self._require_fitted()
        h = validate_horizon(horizon)
        point = [self._level for _ in range(h)]
        return ForecastResult(
            point=point,
            horizon=h,
            model_name=self.name,
            fitted=list(self._fitted_values),
            metadata={"alpha": self.fitted_alpha_, "sse": self._sse},
        )
