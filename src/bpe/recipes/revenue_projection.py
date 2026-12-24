"""Cohort-based MRR and ARR revenue projection recipe."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class RevenueAssumptions:
    """Monthly recurring revenue projection parameters."""

    starting_mrr: float
    monthly_new_mrr: float
    new_mrr_growth_rate: float = 0.03
    monthly_churn_rate: float = 0.025
    monthly_expansion_rate: float = 0.015
    months: int = 12


@dataclass(frozen=True)
class MonthlySnapshot:
    """Projected revenue ledger for a single month."""

    month: int
    beginning_mrr: float
    new_mrr: float
    expansion_mrr: float
    churned_mrr: float
    ending_mrr: float
    ending_arr: float


@dataclass(frozen=True)
class RevenueProjectionResult:
    """Multi-scenario revenue projection output."""

    scenarios: Dict[str, List[MonthlySnapshot]]
    base_ending_arr: float
    net_revenue_retention: float
    payback_multiple: float


def _simulate_scenario(
    assumptions: RevenueAssumptions,
    growth_multiplier: float,
    churn_multiplier: float,
) -> List[MonthlySnapshot]:
    """Run monthly MRR waterfall simulation under adjusted multipliers."""
    snapshots: List[MonthlySnapshot] = []
    mrr = assumptions.starting_mrr
    new_mrr = assumptions.monthly_new_mrr
    churn_rate = max(0.0, min(0.95, assumptions.monthly_churn_rate * churn_multiplier))
    exp_rate = max(0.0, assumptions.monthly_expansion_rate * growth_multiplier)

    for month in range(1, assumptions.months + 1):
        beg = mrr
        churned = beg * churn_rate
        expansion = beg * exp_rate
        added = new_mrr * growth_multiplier
        end = max(0.0, beg + added + expansion - churned)
        snapshots.append(
            MonthlySnapshot(
                month=month,
                beginning_mrr=round(beg, 2),
                new_mrr=round(added, 2),
                expansion_mrr=round(expansion, 2),
                churned_mrr=round(churned, 2),
                ending_mrr=round(end, 2),
                ending_arr=round(end * 12.0, 2),
            )
        )
        mrr = end
        new_mrr *= 1.0 + assumptions.new_mrr_growth_rate
    return snapshots


def _compute_annual_nrr(churn_rate: float, expansion_rate: float) -> float:
    """Estimate annual Net Revenue Retention from monthly churn and expansion."""
    monthly_factor = max(0.0, 1.0 - churn_rate + expansion_rate)
    return round(monthly_factor**12, 4)


def run_revenue_projection_recipe(
    assumptions: RevenueAssumptions,
) -> RevenueProjectionResult:
    """Generate downside, base, and upside revenue projection scenarios."""
    if assumptions.starting_mrr < 0 or assumptions.monthly_new_mrr < 0:
        raise ValueError("MRR inputs must be non-negative")
    if assumptions.months <= 0:
        raise ValueError("months must be positive")
    if not (0.0 <= assumptions.monthly_churn_rate < 1.0):
        raise ValueError("monthly_churn_rate must be in [0, 1)")

    scenarios = {
        "downside": _simulate_scenario(assumptions, growth_multiplier=0.80, churn_multiplier=1.35),
        "base": _simulate_scenario(assumptions, growth_multiplier=1.00, churn_multiplier=1.00),
        "upside": _simulate_scenario(assumptions, growth_multiplier=1.20, churn_multiplier=0.75),
    }

    base_end_arr = scenarios["base"][-1].ending_arr
    start_arr = max(assumptions.starting_mrr * 12.0, 1e-6)
    nrr = _compute_annual_nrr(assumptions.monthly_churn_rate, assumptions.monthly_expansion_rate)
    multiple = round(base_end_arr / start_arr, 4)

    return RevenueProjectionResult(
        scenarios=scenarios,
        base_ending_arr=base_end_arr,
        net_revenue_retention=nrr,
        payback_multiple=multiple,
    )


def summarize_scenario_table(result: RevenueProjectionResult) -> List[Dict[str, float | str]]:
    """Build concise comparison rows for each projected scenario."""
    rows: List[Dict[str, float | str]] = []
    for name in ("downside", "base", "upside"):
        series = result.scenarios[name]
        total_new = sum(s.new_mrr for s in series)
        total_churn = sum(s.churned_mrr for s in series)
        rows.append(
            {
                "scenario": name,
                "ending_mrr": series[-1].ending_mrr,
                "ending_arr": series[-1].ending_arr,
                "total_new_mrr": round(total_new, 2),
                "total_churned_mrr": round(total_churn, 2),
            }
        )
    return rows
