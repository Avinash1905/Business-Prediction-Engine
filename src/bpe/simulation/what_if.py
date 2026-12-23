"""What-if revenue, margin, pricing, retention, and opex lever simulator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence


@dataclass(frozen=True)
class BusinessBaseline:
    """Baseline annual or quarterly operating state for what-if modeling."""

    customers: float
    arpu: float
    gross_margin_pct: float
    churn_rate: float
    fixed_opex: float
    sales_marketing_spend: float
    new_customers: float = 0.0

    def __post_init__(self) -> None:
        if self.customers < 0.0 or self.arpu < 0.0 or self.new_customers < 0.0:
            raise ValueError("customers, new_customers, and arpu must be non-negative")
        if not (0.0 <= self.gross_margin_pct <= 1.0):
            raise ValueError("gross_margin_pct must be in [0, 1]")
        if not (0.0 <= self.churn_rate <= 1.0):
            raise ValueError("churn_rate must be in [0, 1]")


@dataclass(frozen=True)
class WhatIfLevers:
    """Relative and basis-point adjustments applied to a :class:`BusinessBaseline`."""

    price_change_pct: float = 0.0
    volume_change_pct: float = 0.0
    churn_delta_pp: float = 0.0
    gross_margin_delta_pp: float = 0.0
    opex_change_pct: float = 0.0
    sm_spend_change_pct: float = 0.0
    new_customer_lift_pct: float = 0.0


@dataclass(frozen=True)
class FinancialSnapshot:
    """Projected P&L snapshot derived from baseline plus what-if levers."""

    active_customers: float
    effective_arpu: float
    revenue: float
    cogs: float
    gross_profit: float
    gross_margin_pct: float
    fixed_opex: float
    sales_marketing_spend: float
    ebitda: float
    ebitda_margin_pct: float
    cac: float


@dataclass(frozen=True)
class WhatIfBridge:
    """Incremental EBITDA and revenue bridge from baseline to levered state."""

    baseline: FinancialSnapshot
    projected: FinancialSnapshot
    revenue_delta: float
    gross_profit_delta: float
    ebitda_delta: float
    ebitda_margin_delta_pp: float
    lever_contributions: Dict[str, float]


def evaluate_snapshot(
    base: BusinessBaseline,
    levers: WhatIfLevers | None = None,
) -> FinancialSnapshot:
    """Compute P&L snapshot after applying ``levers`` to ``base``."""
    lv = levers or WhatIfLevers()
    eff_churn = max(0.0, min(1.0, base.churn_rate + lv.churn_delta_pp))
    retained = base.customers * (1.0 - eff_churn) * (1.0 + lv.volume_change_pct)
    added = base.new_customers * (1.0 + lv.new_customer_lift_pct)
    active = max(0.0, retained + added)

    eff_arpu = max(0.0, base.arpu * (1.0 + lv.price_change_pct))
    revenue = active * eff_arpu
    eff_gm = max(0.0, min(1.0, base.gross_margin_pct + lv.gross_margin_delta_pp))
    gross_profit = revenue * eff_gm
    cogs = revenue - gross_profit
    eff_opex = max(0.0, base.fixed_opex * (1.0 + lv.opex_change_pct))
    eff_sm = max(0.0, base.sales_marketing_spend * (1.0 + lv.sm_spend_change_pct))
    ebitda = gross_profit - eff_opex - eff_sm
    ebitda_margin = (ebitda / revenue) if revenue > 0.0 else 0.0
    cac = (eff_sm / added) if added > 0.0 else 0.0

    return FinancialSnapshot(
        active_customers=active,
        effective_arpu=eff_arpu,
        revenue=revenue,
        cogs=cogs,
        gross_profit=gross_profit,
        gross_margin_pct=eff_gm,
        fixed_opex=eff_opex,
        sales_marketing_spend=eff_sm,
        ebitda=ebitda,
        ebitda_margin_pct=ebitda_margin,
        cac=cac,
    )


def run_what_if_bridge(
    base: BusinessBaseline,
    levers: WhatIfLevers,
) -> WhatIfBridge:
    """Apply levers sequentially to produce an exact additive EBITDA bridge."""
    baseline = evaluate_snapshot(base, WhatIfLevers())
    projected = evaluate_snapshot(base, levers)

    # Sequential decomposition order: volume -> churn -> new_cust -> price -> margin -> opex -> s&m
    steps = [
        ("volume", WhatIfLevers(volume_change_pct=levers.volume_change_pct)),
        (
            "churn",
            WhatIfLevers(
                volume_change_pct=levers.volume_change_pct,
                churn_delta_pp=levers.churn_delta_pp,
            ),
        ),
        (
            "new_customers",
            WhatIfLevers(
                volume_change_pct=levers.volume_change_pct,
                churn_delta_pp=levers.churn_delta_pp,
                new_customer_lift_pct=levers.new_customer_lift_pct,
            ),
        ),
        (
            "pricing",
            WhatIfLevers(
                volume_change_pct=levers.volume_change_pct,
                churn_delta_pp=levers.churn_delta_pp,
                new_customer_lift_pct=levers.new_customer_lift_pct,
                price_change_pct=levers.price_change_pct,
            ),
        ),
        (
            "gross_margin",
            WhatIfLevers(
                volume_change_pct=levers.volume_change_pct,
                churn_delta_pp=levers.churn_delta_pp,
                new_customer_lift_pct=levers.new_customer_lift_pct,
                price_change_pct=levers.price_change_pct,
                gross_margin_delta_pp=levers.gross_margin_delta_pp,
            ),
        ),
        (
            "opex",
            WhatIfLevers(
                volume_change_pct=levers.volume_change_pct,
                churn_delta_pp=levers.churn_delta_pp,
                new_customer_lift_pct=levers.new_customer_lift_pct,
                price_change_pct=levers.price_change_pct,
                gross_margin_delta_pp=levers.gross_margin_delta_pp,
                opex_change_pct=levers.opex_change_pct,
            ),
        ),
        ("sales_marketing", levers),
    ]

    contributions: Dict[str, float] = {}
    prev_ebitda = baseline.ebitda
    for name, partial_levers in steps:
        snap = evaluate_snapshot(base, partial_levers)
        contributions[name] = snap.ebitda - prev_ebitda
        prev_ebitda = snap.ebitda

    return WhatIfBridge(
        baseline=baseline,
        projected=projected,
        revenue_delta=projected.revenue - baseline.revenue,
        gross_profit_delta=projected.gross_profit - baseline.gross_profit,
        ebitda_delta=projected.ebitda - baseline.ebitda,
        ebitda_margin_delta_pp=projected.ebitda_margin_pct - baseline.ebitda_margin_pct,
        lever_contributions=contributions,
    )


def rank_single_levers(
    base: BusinessBaseline,
    step_pct: float = 0.05,
    margin_pp: float = 0.01,
) -> List[tuple[str, float]]:
    """Rank individual positive lever actions by incremental EBITDA impact."""
    candidates = [
        ("price_increase", WhatIfLevers(price_change_pct=step_pct)),
        ("volume_growth", WhatIfLevers(volume_change_pct=step_pct)),
        ("churn_reduction", WhatIfLevers(churn_delta_pp=-margin_pp)),
        ("gross_margin_expansion", WhatIfLevers(gross_margin_delta_pp=margin_pp)),
        ("opex_efficiency", WhatIfLevers(opex_change_pct=-step_pct)),
        ("sm_efficiency", WhatIfLevers(sm_spend_change_pct=-step_pct)),
        ("new_customer_lift", WhatIfLevers(new_customer_lift_pct=step_pct)),
    ]
    baseline = evaluate_snapshot(base).ebitda
    impacts = [
        (name, evaluate_snapshot(base, lv).ebitda - baseline)
        for name, lv in candidates
    ]
    impacts.sort(key=lambda item: item[1], reverse=True)
    return impacts


def compare_lever_plans(
    base: BusinessBaseline,
    plans: Sequence[tuple[str, WhatIfLevers]],
) -> List[Dict[str, float | str]]:
    """Compare multiple named what-if lever bundles side by side."""
    base_snap = evaluate_snapshot(base)
    rows: List[Dict[str, float | str]] = []
    for name, lv in plans:
        snap = evaluate_snapshot(base, lv)
        rows.append(
            {
                "plan": name,
                "revenue": snap.revenue,
                "revenue_delta": snap.revenue - base_snap.revenue,
                "ebitda": snap.ebitda,
                "ebitda_delta": snap.ebitda - base_snap.ebitda,
                "ebitda_margin_pct": snap.ebitda_margin_pct,
                "cac": snap.cac,
            }
        )
    return rows
