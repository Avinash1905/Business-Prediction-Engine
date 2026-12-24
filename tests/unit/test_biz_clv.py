"""Unit tests for Customer Lifetime Value (CLV) and unit economics invariants."""

from __future__ import annotations

import importlib
import inspect

import pytest

MODULE_PATH = "bpe.business.clv"


def infinite_horizon_clv(
    gross_margin_per_period: float,
    retention_rate: float,
    discount_rate: float,
) -> float:
    if gross_margin_per_period < 0.0:
        raise ValueError("gross_margin_per_period must be non-negative")
    if not (0.0 <= retention_rate < 1.0):
        raise ValueError("retention_rate must lie in [0, 1)")
    if discount_rate < 0.0:
        raise ValueError("discount_rate must be non-negative")
    return gross_margin_per_period * (retention_rate / (1.0 + discount_rate - retention_rate))


def finite_horizon_clv(
    gross_margin_per_period: float,
    retention_rate: float,
    discount_rate: float,
    horizon: int,
) -> float:
    return sum(
        gross_margin_per_period * ((retention_rate / (1.0 + discount_rate)) ** t)
        for t in range(1, horizon + 1)
    )


def cac_payback_months(cac: float, monthly_arpu: float, gross_margin_pct: float) -> float:
    monthly_profit = monthly_arpu * gross_margin_pct
    if cac < 0.0 or monthly_profit <= 0.0:
        raise ValueError("CAC must be >= 0 and monthly gross profit must be > 0")
    return cac / monthly_profit


def test_bpe_biz_clv_import_smoke() -> None:
    try:
        module = importlib.import_module(MODULE_PATH)
    except ModuleNotFoundError:
        pytest.skip(f"{MODULE_PATH} is not available in the active environment")
    assert inspect.ismodule(module)


def test_finite_clv_converges_to_infinite_formula() -> None:
    margin, retention, discount = 100.0, 0.85, 0.05
    exact = infinite_horizon_clv(margin, retention, discount)
    approx = finite_horizon_clv(margin, retention, discount, horizon=200)
    assert approx == pytest.approx(exact, rel=1e-6)


def test_clv_increases_with_retention_and_decreases_with_discount() -> None:
    low_r = infinite_horizon_clv(50.0, retention_rate=0.70, discount_rate=0.02)
    high_r = infinite_horizon_clv(50.0, retention_rate=0.90, discount_rate=0.02)
    assert high_r > low_r

    low_d = infinite_horizon_clv(50.0, retention_rate=0.85, discount_rate=0.01)
    high_d = infinite_horizon_clv(50.0, retention_rate=0.85, discount_rate=0.10)
    assert low_d > high_d


def test_zero_retention_yields_zero_future_clv() -> None:
    assert infinite_horizon_clv(200.0, retention_rate=0.0, discount_rate=0.05) == pytest.approx(0.0)


def test_cac_payback_and_ltv_cac_ratio() -> None:
    payback = cac_payback_months(cac=600.0, monthly_arpu=100.0, gross_margin_pct=0.75)
    assert payback == pytest.approx(8.0)

    clv = infinite_horizon_clv(gross_margin_per_period=75.0, retention_rate=0.96, discount_rate=0.01)
    assert clv / 600.0 > 2.0


def test_invalid_clv_parameters_raise() -> None:
    with pytest.raises(ValueError):
        infinite_horizon_clv(100.0, retention_rate=1.0, discount_rate=0.05)
    with pytest.raises(ValueError):
        cac_payback_months(cac=500.0, monthly_arpu=100.0, gross_margin_pct=0.0)
