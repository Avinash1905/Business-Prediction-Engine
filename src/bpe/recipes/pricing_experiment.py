"""Price elasticity estimation and pricing experiment design recipe."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class PricingExperimentResult:
    """Outputs of log-log elasticity fit and profit optimization."""

    elasticity: float
    log_intercept: float
    r_squared: float
    recommended_price: float
    expected_margin_index: float
    sample_size_per_arm: int
    price_grid: List[Dict[str, float]]


def _ols_fit(xs: Sequence[float], ys: Sequence[float]) -> Tuple[float, float, float]:
    """Fit simple OLS y = a + b * x and return (intercept, slope, r_squared)."""
    n = len(xs)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    sxx = sum((x - mean_x) ** 2 for x in xs)
    if math.isclose(sxx, 0.0):
        raise ValueError("Price points must contain variance")
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    slope = sxy / sxx
    intercept = mean_y - slope * mean_x
    ss_tot = sum((y - mean_y) ** 2 for y in ys)
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 1.0
    return intercept, slope, max(0.0, min(1.0, r2))


def estimate_sample_size(
    baseline_conversion: float,
    mde_relative: float = 0.08,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """Compute approximate two-arm sample size per variant using normal approx."""
    if not (0.0 < baseline_conversion < 1.0):
        raise ValueError("baseline_conversion must be in (0, 1)")
    p1 = baseline_conversion
    p2 = min(0.999, p1 * (1.0 + mde_relative))
    delta = abs(p2 - p1)
    if delta < 1e-6:
        raise ValueError("Minimum detectable effect must be positive")
    z_alpha = 1.96 if math.isclose(alpha, 0.05) else 2.576
    z_beta = 0.842 if math.isclose(power, 0.80) else 1.282
    p_bar = 0.5 * (p1 + p2)
    numerator = (z_alpha * math.sqrt(2 * p_bar * (1 - p_bar)) + z_beta * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    return int(math.ceil(numerator / (delta * delta)))


def run_pricing_experiment_recipe(
    price_points: Sequence[float],
    demand_obs: Sequence[float],
    unit_cost: float,
    baseline_conversion: float = 0.08,
    mde_relative: float = 0.08,
) -> PricingExperimentResult:
    """Fit constant-elasticity demand curve and recommend test pricing."""
    if len(price_points) != len(demand_obs) or len(price_points) < 3:
        raise ValueError("Need at least 3 matched price_points and demand_obs")
    if any(p <= 0 for p in price_points) or any(q <= 0 for q in demand_obs):
        raise ValueError("price_points and demand_obs must be strictly positive")
    if unit_cost < 0:
        raise ValueError("unit_cost must be non-negative")

    log_p = [math.log(p) for p in price_points]
    log_q = [math.log(q) for q in demand_obs]
    intercept, elasticity, r2 = _ols_fit(log_p, log_q)

    min_p = max(unit_cost * 1.05, min(price_points) * 0.8)
    max_p = max(price_points) * 1.35
    steps = 15
    step_size = (max_p - min_p) / max(steps - 1, 1)

    grid: List[Dict[str, float]] = []
    best_price = min_p
    best_profit = float("-inf")

    for i in range(steps):
        candidate_p = min_p + i * step_size
        pred_q = math.exp(intercept + elasticity * math.log(candidate_p))
        revenue = candidate_p * pred_q
        profit = (candidate_p - unit_cost) * pred_q
        grid.append(
            {
                "price": round(candidate_p, 2),
                "expected_demand": round(pred_q, 2),
                "expected_revenue": round(revenue, 2),
                "expected_profit": round(profit, 2),
            }
        )
        if profit > best_profit:
            best_profit = profit
            best_price = candidate_p

    base_ref = max(abs(grid[0]["expected_profit"]), 1e-6)
    margin_index = round(best_profit / base_ref, 4)
    sample_size = estimate_sample_size(baseline_conversion, mde_relative=mde_relative)

    return PricingExperimentResult(
        elasticity=round(elasticity, 4),
        log_intercept=round(intercept, 4),
        r_squared=round(r2, 4),
        recommended_price=round(best_price, 2),
        expected_margin_index=margin_index,
        sample_size_per_arm=sample_size,
        price_grid=grid,
    )
