"""Forecasting, tabular scoring, and Monte Carlo scenario API routes."""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Sequence

try:
    from fastapi import APIRouter

    FASTAPI_AVAILABLE = True
except ImportError:  # pragma: no cover
    APIRouter = Any  # type: ignore[misc,assignment]
    FASTAPI_AVAILABLE = False

from .schemas import (
    ForecastPoint,
    ForecastRequest,
    ForecastResponse,
    PredictRequest,
    PredictResponse,
    ScenarioRequest,
    ScenarioSummary,
)


def _z_score_for_confidence(level: float) -> float:
    """Approximate two-sided normal critical value via common table or interpolation."""
    anchors = (
        (0.80, 1.2816),
        (0.85, 1.4395),
        (0.90, 1.6449),
        (0.95, 1.9600),
        (0.98, 2.3263),
        (0.99, 2.5758),
    )
    if level <= anchors[0][0]:
        return anchors[0][1]
    if level >= anchors[-1][0]:
        return anchors[-1][1]
    for idx in range(len(anchors) - 1):
        p0, z0 = anchors[idx]
        p1, z1 = anchors[idx + 1]
        if p0 <= level <= p1:
            t = (level - p0) / (p1 - p0)
            return z0 + t * (z1 - z0)
    return 1.96


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def _std(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))


def run_forecast(request: ForecastRequest) -> ForecastResponse:
    """Generate point forecasts and expanding prediction intervals."""
    series = [float(v) for v in request.series]
    if len(series) < 2:
        raise ValueError("series must contain at least 2 observations")
    if request.horizon < 1:
        raise ValueError("horizon must be at least 1")

    method = request.method
    residuals: List[float] = []
    point_forecasts: List[float] = []

    if method == "naive":
        last = series[-1]
        residuals = [series[i] - series[i - 1] for i in range(1, len(series))]
        point_forecasts = [last for _ in range(request.horizon)]
    elif method == "seasonal_naive":
        season = max(2, min(request.season_length, len(series)))
        residuals = [
            series[i] - series[i - season] for i in range(season, len(series))
        ] or [series[i] - series[i - 1] for i in range(1, len(series))]
        point_forecasts = [
            series[len(series) - season + (h % season)] for h in range(request.horizon)
        ]
    elif method == "moving_average":
        window = max(2, min(request.season_length, len(series)))
        history = list(series)
        for i in range(window, len(series)):
            residuals.append(series[i] - sum(series[i - window : i]) / window)
        for _ in range(request.horizon):
            avg = sum(history[-window:]) / window
            point_forecasts.append(avg)
            history.append(avg)
    elif method == "holt":
        alpha = request.alpha
        beta = request.beta
        level = series[0]
        trend = series[1] - series[0]
        for obs in series[1:]:
            pred = level + trend
            residuals.append(obs - pred)
            new_level = alpha * obs + (1.0 - alpha) * (level + trend)
            trend = beta * (new_level - level) + (1.0 - beta) * trend
            level = new_level
        point_forecasts = [level + (h + 1) * trend for h in range(request.horizon)]
    else:
        # Simple exponential smoothing (ets)
        alpha = request.alpha
        level = series[0]
        for obs in series[1:]:
            residuals.append(obs - level)
            level = alpha * obs + (1.0 - alpha) * level
        point_forecasts = [level for _ in range(request.horizon)]

    res_std = _std(residuals)
    z = _z_score_for_confidence(request.confidence_level)
    points: List[ForecastPoint] = []
    for idx, val in enumerate(point_forecasts, start=1):
        margin = z * res_std * math.sqrt(idx)
        points.append(
            ForecastPoint(
                step=idx,
                point=round(val, 4),
                lower=round(val - margin, 4),
                upper=round(val + margin, 4),
            )
        )

    return ForecastResponse(
        method=method,
        horizon=request.horizon,
        confidence_level=request.confidence_level,
        points=points,
        residuals_std=round(res_std, 4),
    )


def run_prediction(request: PredictRequest) -> PredictResponse:
    """Score tabular feature rows with linear regression or logistic classification."""
    if not request.features:
        return PredictResponse(task=request.task, predictions=[], probabilities=None)
    n_weights = len(request.weights)
    if n_weights == 0:
        raise ValueError("weights must not be empty")

    raw_scores: List[float] = []
    for row_idx, row in enumerate(request.features):
        if len(row) != n_weights:
            raise ValueError(
                f"row {row_idx} has {len(row)} features; expected {n_weights}"
            )
        score = request.intercept + sum(x * w for x, w in zip(row, request.weights))
        raw_scores.append(score)

    if request.task == "classification":
        probs = [round(_sigmoid(s), 6) for s in raw_scores]
        preds = [1.0 if p >= request.threshold else 0.0 for p in probs]
        return PredictResponse(
            task="classification",
            predictions=preds,
            probabilities=probs,
        )

    return PredictResponse(
        task="regression",
        predictions=[round(s, 6) for s in raw_scores],
        probabilities=None,
    )


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = (len(sorted_vals) - 1) * pct
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def run_scenario_simulation(request: ScenarioRequest) -> ScenarioSummary:
    """Simulate terminal revenue distribution using geometric growth with churn."""
    if request.base_revenue <= 0:
        raise ValueError("base_revenue must be positive")
    if request.simulations < 1:
        raise ValueError("simulations must be at least 1")

    rng = random.Random(request.seed)
    terminals: List[float] = []
    for _ in range(request.simulations):
        rev = float(request.base_revenue)
        for _ in range(request.periods):
            growth = rng.gauss(request.growth_mean, request.growth_std)
            net_factor = max(0.0, 1.0 + growth - request.churn_rate)
            rev *= net_factor
        terminals.append(rev)

    terminals.sort()
    mean_val = sum(terminals) / len(terminals)
    return ScenarioSummary(
        p10=round(_percentile(terminals, 0.10), 2),
        p50=round(_percentile(terminals, 0.50), 2),
        p90=round(_percentile(terminals, 0.90), 2),
        mean=round(mean_val, 2),
        periods=request.periods,
        simulations=request.simulations,
    )


def compute_retention_curve(monthly_churn: float, months: int = 12) -> List[Dict[str, float]]:
    """Return period-by-period retention and cumulative churn probabilities."""
    if not (0.0 <= monthly_churn < 1.0):
        raise ValueError("monthly_churn must be in [0, 1)")
    survival = 1.0
    curve: List[Dict[str, float]] = []
    for month in range(1, months + 1):
        survival *= 1.0 - monthly_churn
        curve.append(
            {
                "month": float(month),
                "retention": round(survival, 6),
                "churned": round(1.0 - survival, 6),
            }
        )
    return curve


def create_predict_router() -> APIRouter:
    """Create the FastAPI router for forecasting, scoring, and scenario endpoints."""
    if not FASTAPI_AVAILABLE:
        raise RuntimeError("fastapi is required to create the predict router")

    router = APIRouter(prefix="/predict", tags=["predict"])

    @router.post("/forecast", response_model=ForecastResponse)
    async def api_forecast(payload: ForecastRequest) -> ForecastResponse:
        return run_forecast(payload)

    @router.post("/score", response_model=PredictResponse)
    async def api_score(payload: PredictRequest) -> PredictResponse:
        return run_prediction(payload)

    @router.post("/scenario", response_model=ScenarioSummary)
    async def api_scenario(payload: ScenarioRequest) -> ScenarioSummary:
        return run_scenario_simulation(payload)

    @router.get("/retention")
    async def api_retention(monthly_churn: float = 0.05, months: int = 12) -> Dict[str, Any]:
        return {
            "monthly_churn": monthly_churn,
            "months": months,
            "curve": compute_retention_curve(monthly_churn, months=months),
        }

    return router
