"""Reproducible benchmark suite comparing pure-stdlib forecasting baselines."""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class ForecastBenchResult:
    """Accuracy and timing outcome for one forecaster on one synthetic series."""

    model_name: str
    dataset: str
    rmse: float
    mae: float
    mape_pct: float
    runtime_ms: float


def generate_synthetic_series(
    length: int = 120,
    season_length: int = 7,
    trend: float = 0.25,
    noise_std: float = 3.0,
    seed: int = 42,
) -> List[float]:
    """Generate a synthetic series with level, trend, seasonality, and Gaussian noise."""
    rng = random.Random(seed)
    series: List[float] = []
    for idx in range(length):
        seasonal = 12.0 * math.sin(2.0 * math.pi * idx / season_length)
        noise = rng.gauss(0.0, noise_std)
        series.append(round(100.0 + trend * idx + seasonal + noise, 4))
    return series


def forecast_naive(train: Sequence[float], horizon: int) -> List[float]:
    """Last-value persistence baseline."""
    return [train[-1]] * horizon


def forecast_seasonal_naive(train: Sequence[float], horizon: int, season_length: int = 7) -> List[float]:
    """Seasonal naive baseline repeating the last observed season."""
    tail = train[-season_length:]
    return [tail[i % len(tail)] for i in range(horizon)]


def forecast_moving_average(train: Sequence[float], horizon: int, window: int = 7) -> List[float]:
    """Simple trailing moving-average constant forecast."""
    avg = sum(train[-window:]) / float(min(window, len(train)))
    return [avg] * horizon


def forecast_linear_trend(train: Sequence[float], horizon: int) -> List[float]:
    """Ordinary least squares linear trend extrapolation."""
    n = len(train)
    mx = (n - 1) / 2.0
    my = sum(train) / n
    sxx = sum((i - mx) ** 2 for i in range(n))
    sxy = sum((i - mx) * (y - my) for i, y in enumerate(train))
    slope = sxy / sxx if sxx > 0 else 0.0
    intercept = my - slope * mx
    return [intercept + slope * (n + step) for step in range(horizon)]


def forecast_exp_smoothing(train: Sequence[float], horizon: int, alpha: float = 0.35) -> List[float]:
    """Single exponential smoothing flat forecast."""
    level = train[0]
    for val in train[1:]:
        level = alpha * val + (1.0 - alpha) * level
    return [level] * horizon


def _error_metrics(actual: Sequence[float], predicted: Sequence[float]) -> Tuple[float, float, float]:
    """Compute RMSE, MAE, and MAPE (%) between actual and predicted sequences."""
    n = len(actual)
    errors = [a - p for a, p in zip(actual, predicted)]
    mae = sum(abs(e) for e in errors) / n
    rmse = math.sqrt(sum(e * e for e in errors) / n)
    pct_terms = [abs(e) / abs(a) for a, e in zip(actual, errors) if not math.isclose(a, 0.0)]
    mape = (sum(pct_terms) / len(pct_terms) * 100.0) if pct_terms else 0.0
    return rmse, mae, mape


def run_forecast_benchmark(
    horizon: int = 14,
    seed: int = 42,
) -> List[ForecastBenchResult]:
    """Run all forecasting baselines across synthetic benchmark regimes."""
    datasets: Dict[str, List[float]] = {
        "seasonal_trend": generate_synthetic_series(140, 7, trend=0.35, noise_std=2.5, seed=seed),
        "noisy_flat": generate_synthetic_series(140, 7, trend=0.0, noise_std=6.0, seed=seed + 1),
    }
    models: Dict[str, Callable[[Sequence[float], int], List[float]]] = {
        "naive": forecast_naive,
        "seasonal_naive": lambda tr, h: forecast_seasonal_naive(tr, h, season_length=7),
        "moving_average_7": lambda tr, h: forecast_moving_average(tr, h, window=7),
        "linear_trend": forecast_linear_trend,
        "exp_smoothing": forecast_exp_smoothing,
    }

    results: List[ForecastBenchResult] = []
    for ds_name, series in datasets.items():
        train = series[:-horizon]
        test = series[-horizon:]
        for model_name, fn in models.items():
            start = time.perf_counter()
            preds = fn(train, horizon)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            rmse, mae, mape = _error_metrics(test, preds)
            results.append(
                ForecastBenchResult(
                    model_name=model_name,
                    dataset=ds_name,
                    rmse=round(rmse, 4),
                    mae=round(mae, 4),
                    mape_pct=round(mape, 4),
                    runtime_ms=round(elapsed_ms, 4),
                )
            )
    results.sort(key=lambda item: (item.dataset, item.rmse))
    return results
