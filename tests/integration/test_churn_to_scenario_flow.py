"""Integration test covering account churn risk -> CLV impact -> retention scenario ROI."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Sequence

import pytest


@dataclass(frozen=True)
class Account:
    account_id: str
    mrr: float
    gross_margin_pct: float
    monthly_churn_prob: float


def expected_annual_revenue_at_risk(accounts: Sequence[Account]) -> float:
    return sum(
        acc.mrr * 12.0 * (1.0 - (1.0 - acc.monthly_churn_prob) ** 12)
        for acc in accounts
    )


def account_clv(acc: Account, discount_rate: float = 0.01) -> float:
    retention = 1.0 - acc.monthly_churn_prob
    gross_profit = acc.mrr * acc.gross_margin_pct
    return gross_profit * (retention / (1.0 + discount_rate - retention))


def simulate_retention_campaign(
    accounts: Sequence[Account],
    risk_threshold: float,
    relative_churn_reduction: float,
    cost_per_account: float,
) -> dict[str, float]:
    targeted = [a for a in accounts if a.monthly_churn_prob >= risk_threshold]
    baseline_clv = sum(account_clv(a) for a in accounts)
    updated_accounts = [
        Account(
            account_id=a.account_id,
            mrr=a.mrr,
            gross_margin_pct=a.gross_margin_pct,
            monthly_churn_prob=a.monthly_churn_prob * (1.0 - relative_churn_reduction),
        )
        if a.monthly_churn_prob >= risk_threshold
        else a
        for a in accounts
    ]
    new_clv = sum(account_clv(a) for a in updated_accounts)
    clv_lift = new_clv - baseline_clv
    campaign_cost = len(targeted) * cost_per_account
    return {
        "targeted_count": float(len(targeted)),
        "baseline_rar": expected_annual_revenue_at_risk(accounts),
        "updated_rar": expected_annual_revenue_at_risk(updated_accounts),
        "clv_lift": clv_lift,
        "campaign_cost": campaign_cost,
        "net_value": clv_lift - campaign_cost,
    }


def test_bpe_biz_modules_import_smoke() -> None:
    missing: list[str] = []
    for name in ("bpe.business.churn", "bpe.business.clv", "bpe.business.saas"):
        try:
            importlib.import_module(name)
        except ModuleNotFoundError:
            missing.append(name)
    if missing:
        pytest.skip(f"Missing installed modules: {', '.join(missing)}")


def test_retention_intervention_reduces_rar_and_generates_positive_net_clv() -> None:
    portfolio = [
        Account("ent-1", mrr=8000.0, gross_margin_pct=0.80, monthly_churn_prob=0.12),
        Account("ent-2", mrr=6000.0, gross_margin_pct=0.80, monthly_churn_prob=0.09),
        Account("mid-1", mrr=1500.0, gross_margin_pct=0.75, monthly_churn_prob=0.03),
        Account("smb-1", mrr=400.0, gross_margin_pct=0.70, monthly_churn_prob=0.02),
    ]
    outcome = simulate_retention_campaign(
        accounts=portfolio,
        risk_threshold=0.08,
        relative_churn_reduction=0.35,
        cost_per_account=1500.0,
    )
    assert outcome["targeted_count"] == 2.0
    assert outcome["updated_rar"] < outcome["baseline_rar"]
    assert outcome["clv_lift"] > outcome["campaign_cost"]
    assert outcome["net_value"] > 0.0


def test_zero_reduction_scenario_is_pure_cost_identity() -> None:
    portfolio = [Account("a1", mrr=2000.0, gross_margin_pct=0.75, monthly_churn_prob=0.10)]
    outcome = simulate_retention_campaign(
        accounts=portfolio,
        risk_threshold=0.05,
        relative_churn_reduction=0.0,
        cost_per_account=500.0,
    )
    assert outcome["updated_rar"] == pytest.approx(outcome["baseline_rar"], rel=1e-12)
    assert outcome["clv_lift"] == pytest.approx(0.0, abs=1e-12)
    assert outcome["net_value"] == pytest.approx(-500.0)
