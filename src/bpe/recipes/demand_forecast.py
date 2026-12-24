"""Demand forecasting recipe using additive seasonal smoothing."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class DemandForecastConfig:
    """Hyperparameters controlling the demand forecast recipe."""

    horizon: int = 12
    season_length: int = 7
    alpha: float = 0.35
    beta: float = 0.10
    gamma: float = 0.20
    z_interval: float = 1.96
    non_negative: bool = True


@dataclass(frozen=True)
class DemandForecastResult:
    """Structured output emitted by the demand forecast recipe."""

    point_forecast: List[float]
    lower_bound: List[float]
    upper_bound: List[float]
    metrics: Dict[str, float]
    seasonal_indices: List[float]


def _initialize_components(
    history: Sequence[float],
    season_length: int,
) -> Tuple[float, float, List[float]]:
    """Estimate initial level, trend, and additive seasonal factors."""
    first_season = list(history[:season_length])
    level = sum(first_season) / float(season_length)
    if len(history) >= 2 * season_length:
        second_season = list(history[season_length : 2 * season_length])
        trend = (sum(second_season) - sum(first_season)) / float(season_length * season_length)
    else:
        trend = (history[-1] - history[0]) / max(float(len(history) - 1), 1.0)
    seasonals = [val - level for val in first_season]
    return level, trend, seasonals


def _fit_additive_holt_winters(
    history: Sequence[float],
    cfg: DemandForecastConfig,
) -> Tuple[float, float, List[float], List[float]]:
    """Fit additive Holt-Winters smoothing and collect in-sample residuals."""
    level, trend, seasonals = _initialize_components(history, cfg.season_length)
    residuals: List[float] = []

    for idx, observed in enumerate(history):
        season_idx = idx % cfg.season_length
        prev_season = seasonals[season_idx]
        fitted = level + trend + prev_season
        residuals.append(observed - fitted)

        prev_level = level
        level = cfg.alpha * (observed - prev_season) + (1.0 - cfg.alpha) * (level + trend)
        trend = cfg.beta * (level - prev_level) + (1.0 - cfg.beta) * trend
        seasonals[season_idx] = cfg.gamma * (observed - level) + (1.0 - cfg.gamma) * prev_season

    return level, trend, seasonals, residuals


def _compute_error_metrics(
    history: Sequence[float],
    residuals: Sequence[float],
) -> Dict[str, float]:
    """Compute MAE, RMSE, MAPE, and residual standard deviation."""
    n = max(len(residuals), 1)
    mae = sum(abs(r) for r in residuals) / n
    mse = sum(r * r for r in residuals) / n
    rmse = math.sqrt(mse)
    non_zero = [(abs(r) / abs(y)) for y, r in zip(history, residuals) if not math.isclose(y, 0.0)]
    mape = (sum(non_zero) / len(non_zero) * 100.0) if non_zero else 0.0
    mean_r = sum(residuals) / n
    std_r = math.sqrt(sum((r - mean_r) ** 2 for r in residuals) / max(n - 1, 1))
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "mape_pct": round(mape, 4),
        "residual_std": round(std_r, 4),
    }


def run_demand_forecast_recipe(
    history: Sequence[float],
    config: DemandForecastConfig | None = None,
) -> DemandForecastResult:
    """Run end-to-end seasonal demand forecasting with prediction intervals."""
    cfg = config or DemandForecastConfig()
    if cfg.horizon <= 0:
        raise ValueError("horizon must be positive")
    if cfg.season_length <= 0:
        raise ValueError("season_length must be positive")
    if len(history) < cfg.season_length:
        raise ValueError("history length must be at least season_length")

    level, trend, seasonals, residuals = _fit_additive_holt_winters(history, cfg)
    metrics = _compute_error_metrics(history, residuals)
    sigma = max(metrics["residual_std"], 1e-6)

    forecasts: List[float] = []
    lowers: List[float] = []
    uppers: List[float] = []
    base_len = len(history)

    for step in range(1, cfg.horizon + 1):
        s_idx = (base_len + step - 1) % cfg.season_length
        point = level + step * trend + seasonals[s_idx]
        half_width = cfg.z_interval * sigma * math.sqrt(1.0 + 0.08 * (step - 1))
        lo = point - half_width
        hi = point + half_width
        if cfg.non_negative:
            point = max(0.0, point)
            lo = max(0.0, lo)
            hi = max(0.0, hi)
        forecasts.append(round(point, 4))
        lowers.append(round(lo, 4))
        uppers.append(round(hi, 4))

    return DemandForecastResult(
        point_forecast=forecasts,
        lower_bound=lowers,
        upper_bound=uppers,
        metrics=metrics,
        seasonal_indices=[round(val, 4) for val in seasonals],
    )
