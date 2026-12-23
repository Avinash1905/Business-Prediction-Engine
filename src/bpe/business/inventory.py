"""EOQ, safety stock, reorder-point, and newsvendor inventory optimization."""

from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import NormalDist
from typing import Dict, List, Sequence, Tuple


_STD_NORM = NormalDist(0.0, 1.0)


@dataclass(frozen=True)
class SKUParams:
    """Operating parameters for a single SKU."""

    sku: str
    annual_demand: float
    order_cost: float
    holding_cost_per_unit: float
    lead_time_days: float
    demand_std_per_day: float = 0.0
    lead_time_std_days: float = 0.0
    service_level: float = 0.95
    unit_cost: float = 0.0
    days_per_year: float = 365.0

    def __post_init__(self) -> None:
        if self.annual_demand < 0.0 or self.order_cost < 0.0 or self.holding_cost_per_unit <= 0.0:
            raise ValueError("demand/order_cost must be >= 0 and holding_cost_per_unit > 0")
        if self.lead_time_days < 0.0 or self.demand_std_per_day < 0.0 or self.lead_time_std_days < 0.0:
            raise ValueError("lead times and standard deviations must be non-negative")
        if not (0.5 <= self.service_level < 1.0):
            raise ValueError("service_level must be in [0.5, 1.0)")
        if self.days_per_year <= 0.0:
            raise ValueError("days_per_year must be positive")


@dataclass(frozen=True)
class InventoryPolicy:
    """Recommended replenishment policy and cost breakdown for a SKU."""

    sku: str
    eoq: float
    orders_per_year: float
    cycle_time_days: float
    safety_stock: float
    reorder_point: float
    z_score: float
    annual_ordering_cost: float
    annual_holding_cost: float
    annual_safety_holding_cost: float
    annual_purchase_cost: float
    total_annual_cost: float


@dataclass(frozen=True)
class QuantityBreakResult:
    """Best order quantity under all-units quantity discount schedule."""

    optimal_quantity: float
    unit_cost: float
    total_annual_cost: float


def compute_eoq(annual_demand: float, order_cost: float, holding_cost_per_unit: float) -> float:
    """Compute classic Wilson Economic Order Quantity: ``sqrt(2 D S / H)``."""
    if annual_demand < 0.0 or order_cost < 0.0 or holding_cost_per_unit <= 0.0:
        raise ValueError("require demand >= 0, order_cost >= 0, holding_cost > 0")
    if annual_demand == 0.0 or order_cost == 0.0:
        return 0.0
    return math.sqrt((2.0 * annual_demand * order_cost) / holding_cost_per_unit)


def compute_safety_stock(
    mean_daily_demand: float,
    demand_std_per_day: float,
    lead_time_days: float,
    lead_time_std_days: float = 0.0,
    service_level: float = 0.95,
) -> Tuple[float, float]:
    """Compute safety stock and z-score under independent stochastic demand & lead time.

    Formula: ``z * sqrt(L * sigma_d^2 + d_bar^2 * sigma_L^2)``.
    """
    if mean_daily_demand < 0.0 or demand_std_per_day < 0.0:
        raise ValueError("demand mean and std must be non-negative")
    if lead_time_days < 0.0 or lead_time_std_days < 0.0:
        raise ValueError("lead time mean and std must be non-negative")
    if not (0.5 <= service_level < 1.0):
        raise ValueError("service_level must be in [0.5, 1.0)")

    z = _STD_NORM.inv_cdf(service_level)
    variance = lead_time_days * (demand_std_per_day**2) + (mean_daily_demand**2) * (lead_time_std_days**2)
    return z * math.sqrt(max(0.0, variance)), z


def compute_reorder_point(
    mean_daily_demand: float,
    lead_time_days: float,
    safety_stock: float,
) -> float:
    """Compute reorder point ``ROP = d_bar * L + SS``."""
    return mean_daily_demand * lead_time_days + safety_stock


def optimize_sku_policy(params: SKUParams) -> InventoryPolicy:
    """Compute the full EOQ + safety-stock + ROP replenishment policy for one SKU."""
    eoq = compute_eoq(params.annual_demand, params.order_cost, params.holding_cost_per_unit)
    daily_demand = params.annual_demand / params.days_per_year
    safety_stock, z = compute_safety_stock(
        mean_daily_demand=daily_demand,
        demand_std_per_day=params.demand_std_per_day,
        lead_time_days=params.lead_time_days,
        lead_time_std_days=params.lead_time_std_days,
        service_level=params.service_level,
    )
    rop = compute_reorder_point(daily_demand, params.lead_time_days, safety_stock)

    orders_per_year = (params.annual_demand / eoq) if eoq > 0.0 else 0.0
    cycle_time_days = (params.days_per_year / orders_per_year) if orders_per_year > 0.0 else 0.0
    ordering_cost = orders_per_year * params.order_cost
    cycle_holding_cost = 0.5 * eoq * params.holding_cost_per_unit
    safety_holding_cost = safety_stock * params.holding_cost_per_unit
    purchase_cost = params.annual_demand * params.unit_cost
    total_cost = ordering_cost + cycle_holding_cost + safety_holding_cost + purchase_cost

    return InventoryPolicy(
        sku=params.sku,
        eoq=eoq,
        orders_per_year=orders_per_year,
        cycle_time_days=cycle_time_days,
        safety_stock=safety_stock,
        reorder_point=rop,
        z_score=z,
        annual_ordering_cost=ordering_cost,
        annual_holding_cost=cycle_holding_cost,
        annual_safety_holding_cost=safety_holding_cost,
        annual_purchase_cost=purchase_cost,
        total_annual_cost=total_cost,
    )


def optimize_quantity_breaks(
    annual_demand: float,
    order_cost: float,
    holding_rate: float,
    tiers: Sequence[Tuple[float, float]],
) -> QuantityBreakResult:
    """Select the optimal order quantity under all-units discount tiers.

    ``tiers`` is a sequence of ``(min_order_qty, unit_cost)`` pairs.
    """
    if annual_demand <= 0.0 or order_cost < 0.0 or holding_rate <= 0.0:
        raise ValueError("demand and holding_rate must be > 0, order_cost >= 0")
    if not tiers:
        raise ValueError("tiers must not be empty")

    sorted_tiers = sorted(tiers, key=lambda item: item[0])
    best: QuantityBreakResult | None = None

    for idx, (min_qty, unit_cost) in enumerate(sorted_tiers):
        if unit_cost <= 0.0 or min_qty < 0.0:
            raise ValueError("tier min_qty must be >= 0 and unit_cost > 0")
        holding_cost = holding_rate * unit_cost
        eoq = compute_eoq(annual_demand, order_cost, holding_cost)
        upper = sorted_tiers[idx + 1][0] if idx + 1 < len(sorted_tiers) else math.inf
        candidate = max(min_qty, eoq)
        if candidate >= upper:
            candidate = upper - 1e-6 if math.isfinite(upper) else candidate
        if candidate <= 0.0:
            continue
        total = (
            annual_demand * unit_cost
            + (annual_demand / candidate) * order_cost
            + 0.5 * candidate * holding_cost
        )
        if best is None or total < best.total_annual_cost:
            best = QuantityBreakResult(
                optimal_quantity=candidate,
                unit_cost=unit_cost,
                total_annual_cost=total,
            )

    if best is None:
        raise ValueError("no valid quantity tier found")
    return best


def newsvendor_optimal_quantity(
    mean_demand: float,
    std_demand: float,
    selling_price: float,
    unit_cost: float,
    salvage_value: float = 0.0,
    shortage_penalty: float = 0.0,
) -> Tuple[float, float]:
    """Compute single-period newsvendor optimal order quantity and critical ratio."""
    if std_demand < 0.0:
        raise ValueError("std_demand must be non-negative")
    underage = selling_price - unit_cost + shortage_penalty
    overage = unit_cost - salvage_value
    if underage <= 0.0 or overage <= 0.0:
        raise ValueError("underage and overage costs must be strictly positive")

    critical_ratio = underage / (underage + overage)
    z = _STD_NORM.inv_cdf(critical_ratio)
    qty = max(0.0, mean_demand + z * std_demand)
    return qty, critical_ratio


def classify_abc(
    sku_annual_spend: Sequence[Tuple[str, float]],
    a_cutoff: float = 0.80,
    b_cutoff: float = 0.95,
) -> Dict[str, str]:
    """Classify SKUs into A/B/C tiers by cumulative share of annual usage value."""
    if not (0.0 < a_cutoff < b_cutoff <= 1.0):
        raise ValueError("cutoffs must satisfy 0 < a_cutoff < b_cutoff <= 1")
    total = sum(max(0.0, spend) for _, spend in sku_annual_spend)
    if total == 0.0:
        return {sku: "C" for sku, _ in sku_annual_spend}

    ordered = sorted(sku_annual_spend, key=lambda item: item[1], reverse=True)
    result: Dict[str, str] = {}
    cumulative = 0.0
    for sku, spend in ordered:
        prev_share = cumulative / total
        cumulative += max(0.0, spend)
        if prev_share < a_cutoff:
            result[sku] = "A"
        elif prev_share < b_cutoff:
            result[sku] = "B"
        else:
            result[sku] = "C"
    return result
