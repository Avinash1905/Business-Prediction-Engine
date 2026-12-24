"""Unit tests for inventory optimization invariants (EOQ, safety stock, reorder point)."""

from __future__ import annotations

import importlib
import inspect
import math

import pytest

MODULE_PATH = "bpe.business.inventory"


def eoq(annual_demand: float, ordering_cost: float, holding_cost_per_unit: float) -> float:
    if annual_demand <= 0.0 or ordering_cost <= 0.0 or holding_cost_per_unit <= 0.0:
        raise ValueError("EOQ inputs must be strictly positive")
    return math.sqrt((2.0 * annual_demand * ordering_cost) / holding_cost_per_unit)


def total_inventory_cost(
    quantity: float,
    annual_demand: float,
    ordering_cost: float,
    holding_cost_per_unit: float,
) -> float:
    return (annual_demand / quantity) * ordering_cost + (quantity / 2.0) * holding_cost_per_unit


def safety_stock(z_score: float, demand_std_per_day: float, lead_time_days: float) -> float:
    if z_score < 0.0 or demand_std_per_day < 0.0 or lead_time_days < 0.0:
        raise ValueError("Safety stock inputs must be non-negative")
    return z_score * demand_std_per_day * math.sqrt(lead_time_days)


def reorder_point(avg_daily_demand: float, lead_time_days: float, ss: float) -> float:
    if avg_daily_demand < 0.0 or lead_time_days < 0.0 or ss < 0.0:
        raise ValueError("Reorder point inputs must be non-negative")
    return avg_daily_demand * lead_time_days + ss


def test_bpe_biz_inventory_import_smoke() -> None:
    try:
        module = importlib.import_module(MODULE_PATH)
    except ModuleNotFoundError:
        pytest.skip(f"{MODULE_PATH} is not available in the active environment")
    assert inspect.ismodule(module)


def test_eoq_balances_ordering_and_holding_cost_at_optimum() -> None:
    d, s, h = 12_000.0, 150.0, 4.0
    q_star = eoq(d, s, h)
    ordering_cost = (d / q_star) * s
    holding_cost = (q_star / 2.0) * h
    assert ordering_cost == pytest.approx(holding_cost, rel=1e-12)

    opt_cost = total_inventory_cost(q_star, d, s, h)
    assert opt_cost < total_inventory_cost(q_star * 0.7, d, s, h)
    assert opt_cost < total_inventory_cost(q_star * 1.4, d, s, h)


def test_eoq_scales_with_square_root_of_demand() -> None:
    q1 = eoq(1000.0, 50.0, 2.0)
    q4 = eoq(4000.0, 50.0, 2.0)
    assert q4 == pytest.approx(2.0 * q1, rel=1e-12)


def test_safety_stock_and_rop_monotonicity() -> None:
    ss_90 = safety_stock(z_score=1.28, demand_std_per_day=12.0, lead_time_days=9.0)
    ss_99 = safety_stock(z_score=2.33, demand_std_per_day=12.0, lead_time_days=9.0)
    assert ss_99 > ss_90
    assert ss_90 == pytest.approx(1.28 * 12.0 * 3.0, rel=1e-12)

    rop = reorder_point(avg_daily_demand=40.0, lead_time_days=9.0, ss=ss_90)
    assert rop == pytest.approx(360.0 + ss_90, rel=1e-12)


def test_invalid_eoq_inputs_raise() -> None:
    with pytest.raises(ValueError):
        eoq(0.0, 100.0, 5.0)
    with pytest.raises(ValueError):
        eoq(1000.0, 100.0, -1.0)
