"""SaaS MRR, ARR, NRR, GRR, and cohort retention analytics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple


@dataclass(frozen=True)
class MRRPeriodSnapshot:
    """MRR movement waterfall for a single accounting period (typically a month)."""

    period: str
    starting_mrr: float
    new_mrr: float
    expansion_mrr: float
    reactivation_mrr: float
    contraction_mrr: float
    churned_mrr: float
    ending_mrr: float
    net_new_mrr: float
    arr: float
    nrr: float
    grr: float
    quick_ratio: float
    logo_churn_rate: float


@dataclass(frozen=True)
class CohortRetentionRow:
    """Retention ratios across ages 0..K for a single signup cohort."""

    cohort: str
    cohort_size: int
    initial_mrr: float
    logo_retention: List[float]
    revenue_retention: List[float]


def compute_mrr_waterfall(
    period: str,
    previous_accounts: Mapping[str, float],
    current_accounts: Mapping[str, float],
    ever_seen_accounts: Iterable[str] = (),
) -> MRRPeriodSnapshot:
    """Compute MRR movement metrics between two account-level MRR snapshots.

    Account MRRs must be non-negative; accounts absent from a mapping have 0 MRR.
    ``ever_seen_accounts`` distinguishes reactivation from brand-new logos.
    """
    prior_seen = set(ever_seen_accounts) | set(previous_accounts.keys())
    all_ids = set(previous_accounts.keys()) | set(current_accounts.keys())

    starting_mrr = 0.0
    ending_mrr = 0.0
    new_mrr = 0.0
    expansion_mrr = 0.0
    reactivation_mrr = 0.0
    contraction_mrr = 0.0
    churned_mrr = 0.0
    starting_logos = 0
    churned_logos = 0

    for acc_id in all_ids:
        prev = float(previous_accounts.get(acc_id, 0.0))
        curr = float(current_accounts.get(acc_id, 0.0))
        if prev < 0.0 or curr < 0.0:
            raise ValueError("account MRR values must be non-negative")

        starting_mrr += prev
        ending_mrr += curr

        if prev > 0.0:
            starting_logos += 1
            if curr == 0.0:
                churned_mrr += prev
                churned_logos += 1
            elif curr > prev:
                expansion_mrr += curr - prev
            elif curr < prev:
                contraction_mrr += prev - curr
        elif curr > 0.0:
            if acc_id in prior_seen:
                reactivation_mrr += curr
            else:
                new_mrr += curr

    net_new_mrr = new_mrr + expansion_mrr + reactivation_mrr - contraction_mrr - churned_mrr
    gross_inflow = new_mrr + expansion_mrr + reactivation_mrr
    gross_outflow = contraction_mrr + churned_mrr
    quick_ratio = (gross_inflow / gross_outflow) if gross_outflow > 0.0 else (
        float("inf") if gross_inflow > 0.0 else 0.0
    )

    if starting_mrr > 0.0:
        nrr = (starting_mrr + expansion_mrr - contraction_mrr - churned_mrr) / starting_mrr
        grr = max(0.0, (starting_mrr - contraction_mrr - churned_mrr) / starting_mrr)
    else:
        nrr = 0.0
        grr = 0.0

    logo_churn = (churned_logos / starting_logos) if starting_logos > 0 else 0.0

    return MRRPeriodSnapshot(
        period=period,
        starting_mrr=starting_mrr,
        new_mrr=new_mrr,
        expansion_mrr=expansion_mrr,
        reactivation_mrr=reactivation_mrr,
        contraction_mrr=contraction_mrr,
        churned_mrr=churned_mrr,
        ending_mrr=ending_mrr,
        net_new_mrr=net_new_mrr,
        arr=ending_mrr * 12.0,
        nrr=nrr,
        grr=grr,
        quick_ratio=quick_ratio,
        logo_churn_rate=logo_churn,
    )


def compute_mrr_series(
    period_snapshots: Sequence[Tuple[str, Mapping[str, float]]],
) -> List[MRRPeriodSnapshot]:
    """Build a sequential MRR waterfall series across ordered ``(period, accounts)`` pairs."""
    if not period_snapshots:
        return []
    results: List[MRRPeriodSnapshot] = []
    ever_seen: set[str] = set()
    prev_accounts: Mapping[str, float] = {}
    for period, accounts in period_snapshots:
        snap = compute_mrr_waterfall(
            period=period,
            previous_accounts=prev_accounts,
            current_accounts=accounts,
            ever_seen_accounts=ever_seen,
        )
        results.append(snap)
        ever_seen.update(aid for aid, val in accounts.items() if val > 0.0)
        prev_accounts = accounts
    return results


def build_cohort_triangle(
    period_snapshots: Sequence[Tuple[str, Mapping[str, float]]],
) -> List[CohortRetentionRow]:
    """Construct logo and net dollar retention triangles keyed by acquisition period."""
    if not period_snapshots:
        return []

    cohort_of: Dict[str, int] = {}
    cohort_names: List[str] = [p for p, _ in period_snapshots]
    for idx, (_, accounts) in enumerate(period_snapshots):
        for aid, mrr in accounts.items():
            if mrr > 0.0 and aid not in cohort_of:
                cohort_of[aid] = idx

    rows: List[CohortRetentionRow] = []
    n_periods = len(period_snapshots)
    for c_idx, cohort_name in enumerate(cohort_names):
        members = [aid for aid, start_idx in cohort_of.items() if start_idx == c_idx]
        if not members:
            rows.append(
                CohortRetentionRow(
                    cohort=cohort_name,
                    cohort_size=0,
                    initial_mrr=0.0,
                    logo_retention=[],
                    revenue_retention=[],
                )
            )
            continue

        initial_map = period_snapshots[c_idx][1]
        initial_mrr = sum(float(initial_map.get(aid, 0.0)) for aid in members)
        cohort_size = len(members)
        logo_ret: List[float] = []
        rev_ret: List[float] = []

        for age in range(n_periods - c_idx):
            snap = period_snapshots[c_idx + age][1]
            active_logos = sum(1 for aid in members if float(snap.get(aid, 0.0)) > 0.0)
            active_mrr = sum(float(snap.get(aid, 0.0)) for aid in members)
            logo_ret.append(active_logos / cohort_size)
            rev_ret.append((active_mrr / initial_mrr) if initial_mrr > 0.0 else 0.0)

        rows.append(
            CohortRetentionRow(
                cohort=cohort_name,
                cohort_size=cohort_size,
                initial_mrr=initial_mrr,
                logo_retention=logo_ret,
                revenue_retention=rev_ret,
            )
        )
    return rows


def annualized_nrr(monthly_nrr: float) -> float:
    """Compound a monthly NRR ratio to an annualized NRR ratio."""
    if monthly_nrr < 0.0:
        raise ValueError("monthly_nrr must be non-negative")
    return monthly_nrr ** 12


def rule_of_40(yoy_revenue_growth: float, free_cash_flow_margin: float) -> float:
    """Compute SaaS Rule of 40 score (in percentage points if inputs are fractions)."""
    return (yoy_revenue_growth + free_cash_flow_margin) * 100.0


def magic_number(
    current_quarter_rev: float,
    previous_quarter_rev: float,
    prior_quarter_sales_marketing: float,
) -> float:
    """Compute SaaS Sales Efficiency Magic Number."""
    if prior_quarter_sales_marketing <= 0.0:
        raise ValueError("prior_quarter_sales_marketing must be strictly positive")
    return ((current_quarter_rev - previous_quarter_rev) * 4.0) / prior_quarter_sales_marketing


def summarize_saas_health(series: Sequence[MRRPeriodSnapshot]) -> Dict[str, float]:
    """Summarize latest and trailing-average KPIs from an MRR waterfall series."""
    if not series:
        return {}
    latest = series[-1]
    avg_nrr = sum(s.nrr for s in series) / len(series)
    avg_grr = sum(s.grr for s in series) / len(series)
    finite_qr = [s.quick_ratio for s in series if s.quick_ratio != float("inf")]
    avg_qr = (sum(finite_qr) / len(finite_qr)) if finite_qr else 0.0
    total_net_new = sum(s.net_new_mrr for s in series)
    return {
        "latest_mrr": latest.ending_mrr,
        "latest_arr": latest.arr,
        "total_net_new_mrr": total_net_new,
        "mean_nrr": avg_nrr,
        "mean_grr": avg_grr,
        "mean_quick_ratio": avg_qr,
        "latest_logo_churn": latest.logo_churn_rate,
    }
