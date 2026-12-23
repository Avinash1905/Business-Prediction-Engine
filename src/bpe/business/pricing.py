"""Price elasticity estimation and profit-maximizing pricing engine."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Sequence, Tuple


@dataclass(frozen=True)
class PriceDemandPoint:
    """Observed price and corresponding demand quantity."""

    price: float
    quantity: float

    def __post_init__(self) -> None:
        if self.price <= 0.0 or self.quantity < 0.0:
            raise ValueError("price must be > 0 and quantity must be >= 0")


@dataclass(frozen=True)
class DemandCurveFit:
    """Fitted demand curve summary (either 'constant_elasticity' or 'linear')."""

    model_type: str
    intercept: float
    slope: float
    r_squared: float
    elasticity_at_mean: float


@dataclass(frozen=True)
class PricingRecommendation:
    """Recommended optimal price with expected demand, revenue, and profit."""

    optimal_price: float
    expected_quantity: float
    expected_revenue: float
    expected_profit: float
    unit_margin: float
    margin_pct: float
    elasticity: float
    lerner_index: float


def arc_price_elasticity(p1: float, q1: float, p2: float, q2: float) -> float:
    """Compute midpoint (arc) price elasticity between two price-quantity observations."""
    if p1 <= 0.0 or p2 <= 0.0 or q1 < 0.0 or q2 < 0.0:
        raise ValueError("prices must be > 0 and quantities >= 0")
    avg_p = 0.5 * (p1 + p2)
    avg_q = 0.5 * (q1 + q2)
    if p2 == p1:
        raise ValueError("p1 and p2 must differ")
    if avg_q == 0.0:
        return 0.0
    return ((q2 - q1) / avg_q) / ((p2 - p1) / avg_p)


def cross_price_elasticity(
    price_b1: float,
    price_b2: float,
    qty_a1: float,
    qty_a2: float,
) -> float:
    """Compute midpoint cross-price elasticity of good A with respect to good B's price."""
    return arc_price_elasticity(price_b1, qty_a1, price_b2, qty_a2)


def _ols_fit(xs: Sequence[float], ys: Sequence[float]) -> Tuple[float, float, float]:
    """Return (intercept, slope, r_squared) for simple OLS regression."""
    n = len(xs)
    if n < 2:
        raise ValueError("at least two observations are required")
    x_mean = sum(xs) / n
    y_mean = sum(ys) / n
    sxx = sum((x - x_mean) ** 2 for x in xs)
    if sxx <= 1e-12:
        raise ValueError("insufficient variance in predictor values")
    sxy = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    slope = sxy / sxx
    intercept = y_mean - slope * x_mean
    ss_tot = sum((y - y_mean) ** 2 for y in ys)
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 1.0
    return intercept, slope, r2


def fit_constant_elasticity_demand(points: Sequence[PriceDemandPoint]) -> DemandCurveFit:
    """Fit ``ln(Q) = a + e * ln(P)`` via OLS."""
    positive = [pt for pt in points if pt.quantity > 0.0]
    if len(positive) < 2:
        raise ValueError("at least two positive-quantity observations are required")
    xs = [math.log(pt.price) for pt in positive]
    ys = [math.log(pt.quantity) for pt in positive]
    intercept, elasticity, r2 = _ols_fit(xs, ys)
    return DemandCurveFit(
        model_type="constant_elasticity",
        intercept=intercept,
        slope=elasticity,
        r_squared=r2,
        elasticity_at_mean=elasticity,
    )


def fit_linear_demand(points: Sequence[PriceDemandPoint]) -> DemandCurveFit:
    """Fit ``Q = a + b * P`` via OLS."""
    xs = [pt.price for pt in points]
    ys = [pt.quantity for pt in points]
    intercept, slope, r2 = _ols_fit(xs, ys)
    mean_p = sum(xs) / len(xs)
    mean_q = sum(ys) / len(ys)
    elasticity = (slope * mean_p / mean_q) if mean_q > 1e-12 else 0.0
    return DemandCurveFit(
        model_type="linear",
        intercept=intercept,
        slope=slope,
        r_squared=r2,
        elasticity_at_mean=elasticity,
    )


def predict_demand(fit: DemandCurveFit, price: float) -> float:
    """Predict expected demand quantity at ``price`` from a fitted curve."""
    if price <= 0.0:
        raise ValueError("price must be strictly positive")
    if fit.model_type == "constant_elasticity":
        return math.exp(fit.intercept + fit.slope * math.log(price))
    if fit.model_type == "linear":
        return max(0.0, fit.intercept + fit.slope * price)
    raise ValueError(f"unsupported model_type: {fit.model_type}")


def elasticity_at_price(fit: DemandCurveFit, price: float) -> float:
    """Compute point price elasticity at ``price``."""
    if price <= 0.0:
        raise ValueError("price must be strictly positive")
    if fit.model_type == "constant_elasticity":
        return fit.slope
    if fit.model_type == "linear":
        qty = predict_demand(fit, price)
        if qty <= 1e-12:
            return -math.inf
        return fit.slope * price / qty
    raise ValueError(f"unsupported model_type: {fit.model_type}")


def lerner_optimal_price(unit_cost: float, elasticity: float) -> float:
    """Compute profit-maximizing price via Lerner rule: ``P* = MC * e / (1 + e)``.

    Requires strictly elastic demand (``elasticity < -1``).
    """
    if unit_cost <= 0.0:
        raise ValueError("unit_cost must be strictly positive")
    if elasticity >= -1.0:
        raise ValueError("Lerner rule requires elastic demand (elasticity < -1)")
    return unit_cost * (elasticity / (1.0 + elasticity))


def optimize_price(
    fit: DemandCurveFit,
    unit_cost: float,
    min_price: float,
    max_price: float,
    grid_points: int = 200,
) -> PricingRecommendation:
    """Find the profit-maximizing price inside ``[min_price, max_price]``."""
    if unit_cost < 0.0:
        raise ValueError("unit_cost must be non-negative")
    if min_price <= 0.0 or max_price < min_price:
        raise ValueError("require 0 < min_price <= max_price")
    if grid_points < 2:
        raise ValueError("grid_points must be at least 2")

    candidates: List[float] = [
        min_price + (max_price - min_price) * (i / (grid_points - 1))
        for i in range(grid_points)
    ]

    # Include analytical optimum when applicable
    if fit.model_type == "constant_elasticity" and fit.slope < -1.0 and unit_cost > 0.0:
        p_star = lerner_optimal_price(unit_cost, fit.slope)
        if min_price <= p_star <= max_price:
            candidates.append(p_star)
    elif fit.model_type == "linear" and fit.slope < 0.0:
        # Profit = (P - c)(a + bP) => P* = (b*c - a) / (2*b)
        p_star = (fit.slope * unit_cost - fit.intercept) / (2.0 * fit.slope)
        if min_price <= p_star <= max_price:
            candidates.append(p_star)

    best_price = candidates[0]
    best_qty = predict_demand(fit, best_price)
    best_profit = (best_price - unit_cost) * best_qty

    for price in candidates[1:]:
        qty = predict_demand(fit, price)
        profit = (price - unit_cost) * qty
        if profit > best_profit:
            best_price = price
            best_qty = qty
            best_profit = profit

    revenue = best_price * best_qty
    margin = best_price - unit_cost
    margin_pct = (margin / best_price) if best_price > 0.0 else 0.0
    elast = elasticity_at_price(fit, best_price)
    lerner = margin_pct
    return PricingRecommendation(
        optimal_price=best_price,
        expected_quantity=best_qty,
        expected_revenue=revenue,
        expected_profit=best_profit,
        unit_margin=margin,
        margin_pct=margin_pct,
        elasticity=elast,
        lerner_index=lerner,
    )


def evaluate_price_ladder(
    fit: DemandCurveFit,
    unit_cost: float,
    prices: Sequence[float],
) -> List[PricingRecommendation]:
    """Evaluate expected quantity, revenue, profit, and elasticity across candidate prices."""
    results: List[PricingRecommendation] = []
    for price in prices:
        qty = predict_demand(fit, price)
        revenue = price * qty
        profit = (price - unit_cost) * qty
        margin = price - unit_cost
        margin_pct = (margin / price) if price > 0.0 else 0.0
        elast = elasticity_at_price(fit, price)
        results.append(
            PricingRecommendation(
                optimal_price=price,
                expected_quantity=qty,
                expected_revenue=revenue,
                expected_profit=profit,
                unit_margin=margin,
                margin_pct=margin_pct,
                elasticity=elast,
                lerner_index=margin_pct,
            )
        )
    return results
