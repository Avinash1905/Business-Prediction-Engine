"""Unit economics, LTV:CAC ratio, CAC payback, and break-even analyzer."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Mapping, Sequence


@dataclass(frozen=True)
class UnitEconomicsInput:
    """Core revenue, cost, retention, and acquisition inputs per customer."""

    arpu_monthly: float
    gross_margin: float
    monthly_churn_rate: float
    cac: float
    variable_cost_monthly: float = 0.0
    annual_discount_rate: float = 0.0
    onboarding_cost: float = 0.0

    def __post_init__(self) -> None:
        if self.arpu_monthly < 0.0 or self.variable_cost_monthly < 0.0:
            raise ValueError("arpu_monthly and variable_cost_monthly must be non-negative")
        if not (0.0 <= self.gross_margin <= 1.0):
            raise ValueError("gross_margin must be in [0, 1]")
        if not (0.0 < self.monthly_churn_rate <= 1.0):
            raise ValueError("monthly_churn_rate must be in (0, 1]")
        if self.cac < 0.0 or self.onboarding_cost < 0.0:
            raise ValueError("cac and onboarding_cost must be non-negative")
        if self.annual_discount_rate < 0.0:
            raise ValueError("annual_discount_rate must be non-negative")


@dataclass(frozen=True)
class UnitEconomicsReport:
    """Derived unit economics KPIs and viability rating."""

    gross_profit_monthly: float
    contribution_margin_monthly: float
    contribution_margin_pct: float
    expected_lifetime_months: float
    ltv_undiscounted: float
    ltv_discounted: float
    fully_loaded_cac: float
    ltv_to_cac: float
    cac_payback_months: float
    break_even_churn_rate: float
    rating: str
    diagnostics: List[str]


@dataclass(frozen=True)
class CapitalEfficiencyReport:
    """Macro capital efficiency indicators (burn multiple, net burn, runway)."""

    net_burn_monthly: float
    burn_multiple: float
    runway_months: float
    efficiency_band: str


def _classify_health(ltv_cac: float, payback_months: float, gross_margin: float) -> tuple[str, List[str]]:
    notes: List[str] = []
    if ltv_cac < 1.0:
        notes.append("LTV is below CAC; acquisition destroys value.")
    elif ltv_cac < 3.0:
        notes.append("LTV:CAC below 3.0x target; tighten acquisition or improve retention.")
    elif ltv_cac > 5.0:
        notes.append("LTV:CAC above 5.0x; consider investing more aggressively in growth.")

    if payback_months > 18.0:
        notes.append("CAC payback exceeds 18 months; working-capital intensity is high.")
    elif payback_months <= 12.0:
        notes.append("CAC payback is within the healthy 12-month benchmark.")

    if gross_margin < 0.60:
        notes.append("Gross margin below 60% limits scalability.")

    if ltv_cac >= 3.0 and payback_months <= 12.0 and gross_margin >= 0.70:
        return "excellent", notes
    if ltv_cac >= 3.0 and payback_months <= 18.0:
        return "healthy", notes
    if ltv_cac >= 1.5 and payback_months <= 24.0:
        return "watch", notes
    return "distressed", notes


def analyze_unit_economics(inp: UnitEconomicsInput) -> UnitEconomicsReport:
    """Compute monthly contribution, discounted LTV, LTV:CAC, and payback period."""
    gross_profit = inp.arpu_monthly * inp.gross_margin
    contribution = gross_profit - inp.variable_cost_monthly
    contrib_pct = (contribution / inp.arpu_monthly) if inp.arpu_monthly > 0.0 else 0.0
    lifetime_months = 1.0 / inp.monthly_churn_rate

    ltv_undisc = max(0.0, contribution * lifetime_months)
    monthly_discount = (1.0 + inp.annual_discount_rate) ** (1.0 / 12.0) - 1.0
    denom = inp.monthly_churn_rate + monthly_discount
    ltv_disc = max(0.0, contribution / denom) if denom > 0.0 else ltv_undisc

    loaded_cac = inp.cac + inp.onboarding_cost
    ltv_cac = (ltv_disc / loaded_cac) if loaded_cac > 0.0 else math.inf
    payback = (loaded_cac / contribution) if contribution > 0.0 else math.inf
    break_even_churn = (contribution / loaded_cac) if loaded_cac > 0.0 else 1.0

    rating, diagnostics = _classify_health(ltv_cac, payback, inp.gross_margin)
    return UnitEconomicsReport(
        gross_profit_monthly=gross_profit,
        contribution_margin_monthly=contribution,
        contribution_margin_pct=contrib_pct,
        expected_lifetime_months=lifetime_months,
        ltv_undiscounted=ltv_undisc,
        ltv_discounted=ltv_disc,
        fully_loaded_cac=loaded_cac,
        ltv_to_cac=ltv_cac,
        cac_payback_months=payback,
        break_even_churn_rate=min(1.0, max(0.0, break_even_churn)),
        rating=rating,
        diagnostics=diagnostics,
    )


def compare_channel_economics(
    channels: Mapping[str, UnitEconomicsInput],
) -> List[tuple[str, UnitEconomicsReport]]:
    """Evaluate multiple acquisition channels and sort by descending LTV:CAC."""
    results = [(name, analyze_unit_economics(inp)) for name, inp in channels.items()]
    results.sort(key=lambda item: item[1].ltv_to_cac, reverse=True)
    return results


def break_even_units(
    fixed_costs: float,
    price_per_unit: float,
    variable_cost_per_unit: float,
) -> float:
    """Compute break-even unit volume: ``FixedCosts / (Price - VariableCost)``."""
    if fixed_costs < 0.0:
        raise ValueError("fixed_costs must be non-negative")
    unit_contrib = price_per_unit - variable_cost_per_unit
    if unit_contrib <= 0.0:
        raise ValueError("price_per_unit must exceed variable_cost_per_unit")
    return fixed_costs / unit_contrib


def margin_of_safety(actual_revenue: float, break_even_revenue: float) -> float:
    """Compute margin of safety as a fraction of actual revenue."""
    if actual_revenue <= 0.0:
        return 0.0
    return (actual_revenue - break_even_revenue) / actual_revenue


def analyze_capital_efficiency(
    cash_balance: float,
    net_burn_monthly: float,
    net_new_arr_monthly: float,
) -> CapitalEfficiencyReport:
    """Compute burn multiple and runway months from monthly cash burn and ARR added."""
    if cash_balance < 0.0:
        raise ValueError("cash_balance must be non-negative")
    if net_burn_monthly <= 0.0:
        return CapitalEfficiencyReport(
            net_burn_monthly=net_burn_monthly,
            burn_multiple=0.0,
            runway_months=math.inf,
            efficiency_band="cash_flow_positive",
        )

    runway = cash_balance / net_burn_monthly
    if net_new_arr_monthly <= 0.0:
        burn_multiple = math.inf
    else:
        burn_multiple = net_burn_monthly / net_new_arr_monthly

    if burn_multiple < 1.0:
        band = "amazing"
    elif burn_multiple <= 1.5:
        band = "good"
    elif burn_multiple <= 2.0:
        band = "suspect"
    else:
        band = "concerning"

    return CapitalEfficiencyReport(
        net_burn_monthly=net_burn_monthly,
        burn_multiple=burn_multiple,
        runway_months=runway,
        efficiency_band=band,
    )


def blended_cac(channel_spends: Mapping[str, float], new_customers: int) -> float:
    """Compute blended CAC across all paid acquisition channels."""
    if new_customers <= 0:
        raise ValueError("new_customers must be strictly positive")
    return sum(max(0.0, spend) for spend in channel_spends.values()) / new_customers


def required_ltv_for_target_ratio(cac: float, target_ratio: float = 3.0) -> float:
    """Return minimum LTV needed to satisfy ``LTV:CAC >= target_ratio``."""
    if cac < 0.0 or target_ratio <= 0.0:
        raise ValueError("cac must be >= 0 and target_ratio > 0")
    return cac * target_ratio


def cohort_payback_curve(
    monthly_contribution: float,
    loaded_cac: float,
    months: int = 24,
    monthly_churn_rate: float = 0.0,
) -> List[float]:
    """Return cumulative churn-adjusted recovered cash balance relative to ``-loaded_cac``."""
    if months <= 0:
        raise ValueError("months must be positive")
    if not (0.0 <= monthly_churn_rate <= 1.0):
        raise ValueError("monthly_churn_rate must be in [0, 1]")
    balance = -loaded_cac
    survival = 1.0
    curve: List[float] = []
    for _ in range(months):
        survival *= 1.0 - monthly_churn_rate
        balance += monthly_contribution * survival
        curve.append(balance)
    return curve
