"""Unit tests for churn retention, CLV, RFM segmentation, SaaS metrics, and EOQ."""

from __future__ import annotations

import math
from typing import Dict, List

import pytest

from bpe.api.routes_predict import compute_retention_curve


def _discounted_clv(arpu: float, gross_margin: float, monthly_churn: float, discount_rate: float) -> float:
    return (arpu * gross_margin) / (monthly_churn + discount_rate)


def _eoq(annual_demand: float, ordering_cost: float, holding_cost: float) -> float:
    return math.sqrt((2.0 * annual_demand * ordering_cost) / holding_cost)


def _net_revenue_retention(start_mrr: float, expansion: float, contraction: float, churn: float) -> float:
    return (start_mrr + expansion - contraction - churn) / start_mrr


def _rfm_segment(recency_days: int, frequency: int, monetary: float) -> str:
    r = 3 if recency_days <= 30 else (2 if recency_days <= 90 else 1)
    f = 3 if frequency >= 10 else (2 if frequency >= 4 else 1)
    m = 3 if monetary >= 1000 else (2 if monetary >= 300 else 1)
    score = r + f + m
    if score >= 8:
        return "champion"
    if score >= 6:
        return "loyal"
    if r == 1:
        return "at_risk"
    return "regular"


def test_retention_curve_is_monotone_and_sums_to_one() -> None:
    curve = compute_retention_curve(monthly_churn=0.05, months=12)
    assert len(curve) == 12
    retentions = [row["retention"] for row in curve]
    assert retentions == sorted(retentions, reverse=True)
    for row in curve:
        assert row["retention"] + row["churned"] == pytest.approx(1.0, abs=1e-6)
    assert retentions[-1] == pytest.approx(0.95**12, rel=1e-5)


def test_retention_curve_rejects_invalid_churn() -> None:
    with pytest.raises(ValueError):
        compute_retention_curve(monthly_churn=1.0)
    with pytest.raises(ValueError):
        compute_retention_curve(monthly_churn=-0.01)


def test_clv_decreases_with_higher_churn_and_discount() -> None:
    base = _discounted_clv(arpu=100.0, gross_margin=0.8, monthly_churn=0.04, discount_rate=0.01)
    high_churn = _discounted_clv(arpu=100.0, gross_margin=0.8, monthly_churn=0.08, discount_rate=0.01)
    high_disc = _discounted_clv(arpu=100.0, gross_margin=0.8, monthly_churn=0.04, discount_rate=0.03)
    assert base == pytest.approx(1600.0)
    assert high_churn < base
    assert high_disc < base


def test_saas_unit_economics_and_nrr() -> None:
    clv = _discounted_clv(arpu=200.0, gross_margin=0.75, monthly_churn=0.05, discount_rate=0.0)
    cac = 900.0
    ltv_cac = clv / cac
    payback_months = cac / (200.0 * 0.75)
    assert ltv_cac == pytest.approx(10.0 / 3.0)
    assert payback_months == pytest.approx(6.0)

    nrr = _net_revenue_retention(start_mrr=100_000.0, expansion=18_000.0, contraction=3_000.0, churn=5_000.0)
    assert nrr == pytest.approx(1.10)


def test_rfm_segmentation_buckets() -> None:
    assert _rfm_segment(10, 14, 2400.0) == "champion"
    assert _rfm_segment(45, 5, 500.0) == "loyal"
    assert _rfm_segment(180, 1, 120.0) == "at_risk"


def test_eoq_balances_ordering_and_holding_costs() -> None:
    d, s, h = 10_000.0, 250.0, 5.0
    q_star = _eoq(d, s, h)
    assert q_star == pytest.approx(1000.0)
    ordering_cost = (d / q_star) * s
    holding_cost = (q_star / 2.0) * h
    assert ordering_cost == pytest.approx(holding_cost)

    def total_cost(q: float) -> float:
        return (d / q) * s + (q / 2.0) * h

    assert total_cost(q_star) < total_cost(q_star * 0.7)
    assert total_cost(q_star) < total_cost(q_star * 1.4)
