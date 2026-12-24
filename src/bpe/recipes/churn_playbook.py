"""Budget-constrained churn retention playbook recipe."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence


@dataclass(frozen=True)
class AccountProfile:
    """Customer account attributes used for churn scoring and prioritization."""

    account_id: str
    arr: float
    tenure_months: int
    support_tickets_30d: int
    usage_drop_pct: float
    nps_score: int


@dataclass(frozen=True)
class RetentionAction:
    """Recommended intervention assigned to an account."""

    account_id: str
    churn_probability: float
    risk_tier: str
    action: str
    intervention_cost: float
    expected_saved_arr: float
    roi: float


@dataclass(frozen=True)
class ChurnPlaybookResult:
    """Prioritized retention plan within the available budget."""

    actions: List[RetentionAction]
    total_expected_saved_arr: float
    budget_used: float
    budget_remaining: float
    tier_counts: Dict[str, int]


_ACTION_CATALOG: Dict[str, tuple[float, float]] = {
    "executive_qbr_and_discount": (450.0, 0.42),
    "csm_success_workshop": (180.0, 0.28),
    "automated_reengagement": (25.0, 0.12),
    "monitor_only": (0.0, 0.0),
}


def score_churn_probability(account: AccountProfile) -> float:
    """Estimate churn probability via calibrated logistic heuristic."""
    logit = (
        -1.45
        + 0.42 * account.support_tickets_30d
        + 2.60 * max(0.0, min(1.0, account.usage_drop_pct))
        - 0.03 * max(0, account.tenure_months)
        - 0.14 * account.nps_score
    )
    logit = max(-20.0, min(20.0, logit))
    return round(1.0 / (1.0 + math.exp(-logit)), 4)


def classify_risk_tier(probability: float) -> str:
    """Map churn probability to a business risk tier."""
    if probability >= 0.70:
        return "critical"
    if probability >= 0.45:
        return "high"
    if probability >= 0.25:
        return "medium"
    return "low"


def _candidate_action(tier: str, arr: float) -> str:
    """Pick default intervention template for a tier and ARR size."""
    if tier == "critical" and arr >= 10000.0:
        return "executive_qbr_and_discount"
    if tier in ("critical", "high"):
        return "csm_success_workshop"
    if tier == "medium":
        return "automated_reengagement"
    return "monitor_only"


def run_churn_playbook_recipe(
    accounts: Sequence[AccountProfile],
    intervention_budget: float,
) -> ChurnPlaybookResult:
    """Prioritize retention interventions greedily by expected saved ARR per dollar."""
    if intervention_budget < 0.0:
        raise ValueError("intervention_budget must be non-negative")

    evaluated: List[RetentionAction] = []
    tier_counts: Dict[str, int] = {"critical": 0, "high": 0, "medium": 0, "low": 0}

    for acct in accounts:
        prob = score_churn_probability(acct)
        tier = classify_risk_tier(prob)
        tier_counts[tier] += 1
        action_name = _candidate_action(tier, acct.arr)
        cost, lift = _ACTION_CATALOG[action_name]
        saved = acct.arr * prob * lift
        roi = (saved - cost) / cost if cost > 0.0 else 0.0
        evaluated.append(
            RetentionAction(
                account_id=acct.account_id,
                churn_probability=prob,
                risk_tier=tier,
                action=action_name,
                intervention_cost=cost,
                expected_saved_arr=round(saved, 2),
                roi=round(roi, 4),
            )
        )

    evaluated.sort(key=lambda item: (item.roi, item.expected_saved_arr), reverse=True)

    selected: List[RetentionAction] = []
    budget_used = 0.0
    total_saved = 0.0

    for rec in evaluated:
        if rec.intervention_cost == 0.0:
            selected.append(rec)
            continue
        if rec.expected_saved_arr >= rec.intervention_cost and (budget_used + rec.intervention_cost) <= intervention_budget:
            budget_used += rec.intervention_cost
            total_saved += rec.expected_saved_arr
            selected.append(rec)
        else:
            selected.append(
                RetentionAction(
                    account_id=rec.account_id,
                    churn_probability=rec.churn_probability,
                    risk_tier=rec.risk_tier,
                    action="monitor_only",
                    intervention_cost=0.0,
                    expected_saved_arr=0.0,
                    roi=0.0,
                )
            )

    return ChurnPlaybookResult(
        actions=selected,
        total_expected_saved_arr=round(total_saved, 2),
        budget_used=round(budget_used, 2),
        budget_remaining=round(intervention_budget - budget_used, 2),
        tier_counts=tier_counts,
    )
