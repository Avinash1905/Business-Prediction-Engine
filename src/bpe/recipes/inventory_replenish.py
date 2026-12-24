"""Inventory replenishment recipe computing EOQ, safety stock, and reorder points."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence


@dataclass(frozen=True)
class SkuInventoryState:
    """Current inventory snapshot and cost parameters for a single SKU."""

    sku_id: str
    avg_daily_demand: float
    std_daily_demand: float
    lead_time_days: float
    on_hand_units: int
    on_order_units: int
    order_setup_cost: float
    holding_cost_per_unit_year: float
    unit_cost: float
    service_level_z: float = 1.65


@dataclass(frozen=True)
class ReplenishmentOrder:
    """Computed replenishment plan for a single SKU."""

    sku_id: str
    eoq_units: int
    safety_stock: int
    reorder_point: int
    inventory_position: int
    recommended_order_qty: int
    estimated_order_cost: float
    days_of_supply: float
    stockout_risk: bool


@dataclass(frozen=True)
class InventoryReplenishResult:
    """Aggregate replenishment recommendation across a SKU catalog."""

    orders: List[ReplenishmentOrder]
    total_order_cost: float
    stockout_risk_skus: List[str]
    orders_triggered: int


def compute_eoq(
    annual_demand: float,
    setup_cost: float,
    holding_cost: float,
) -> int:
    """Calculate Economic Order Quantity rounded up to the nearest integer."""
    if annual_demand <= 0 or setup_cost <= 0 or holding_cost <= 0:
        return 0
    return int(math.ceil(math.sqrt((2.0 * annual_demand * setup_cost) / holding_cost)))


def compute_safety_stock(
    std_daily_demand: float,
    lead_time_days: float,
    service_level_z: float,
) -> int:
    """Calculate safety stock assuming stationary daily demand variance."""
    if std_daily_demand <= 0 or lead_time_days <= 0 or service_level_z <= 0:
        return 0
    return int(math.ceil(service_level_z * std_daily_demand * math.sqrt(lead_time_days)))


def evaluate_sku(sku: SkuInventoryState) -> ReplenishmentOrder:
    """Evaluate reorder necessity and order quantity for a single SKU."""
    if sku.avg_daily_demand < 0 or sku.lead_time_days < 0:
        raise ValueError(f"Negative demand or lead time for SKU {sku.sku_id}")

    annual_demand = sku.avg_daily_demand * 365.0
    eoq = compute_eoq(annual_demand, sku.order_setup_cost, sku.holding_cost_per_unit_year)
    safety = compute_safety_stock(sku.std_daily_demand, sku.lead_time_days, sku.service_level_z)
    lead_demand = sku.avg_daily_demand * sku.lead_time_days
    rop = int(math.ceil(lead_demand + safety))
    position = sku.on_hand_units + sku.on_order_units

    if position <= rop:
        deficit = max(0, rop - position)
        order_qty = max(eoq, deficit + safety)
    else:
        order_qty = 0

    order_cost = (order_qty * sku.unit_cost + sku.order_setup_cost) if order_qty > 0 else 0.0
    days_supply = (sku.on_hand_units / sku.avg_daily_demand) if sku.avg_daily_demand > 0 else float("inf")
    stockout_risk = sku.on_hand_units < lead_demand

    return ReplenishmentOrder(
        sku_id=sku.sku_id,
        eoq_units=eoq,
        safety_stock=safety,
        reorder_point=rop,
        inventory_position=position,
        recommended_order_qty=order_qty,
        estimated_order_cost=round(order_cost, 2),
        days_of_supply=round(days_supply, 2) if math.isfinite(days_supply) else -1.0,
        stockout_risk=stockout_risk,
    )


def run_inventory_replenish_recipe(
    skus: Sequence[SkuInventoryState],
) -> InventoryReplenishResult:
    """Generate prioritized purchase orders across all provided SKUs."""
    orders = [evaluate_sku(sku) for sku in skus]
    orders.sort(key=lambda item: (not item.stockout_risk, item.days_of_supply))
    total_cost = round(sum(o.estimated_order_cost for o in orders), 2)
    risk_skus = [o.sku_id for o in orders if o.stockout_risk]
    triggered = sum(1 for o in orders if o.recommended_order_qty > 0)
    return InventoryReplenishResult(
        orders=orders,
        total_order_cost=total_cost,
        stockout_risk_skus=risk_skus,
        orders_triggered=triggered,
    )


def to_purchase_order_summary(result: InventoryReplenishResult) -> List[Dict[str, object]]:
    """Convert triggered orders into flat dict records ready for ERP export."""
    return [
        {
            "sku_id": o.sku_id,
            "order_qty": o.recommended_order_qty,
            "reorder_point": o.reorder_point,
            "estimated_cost": o.estimated_order_cost,
            "urgent": o.stockout_risk,
        }
        for o in result.orders
        if o.recommended_order_qty > 0
    ]
