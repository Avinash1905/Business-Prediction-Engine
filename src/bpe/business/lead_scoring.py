"""Lead propensity scoring and sales pipeline velocity analytics."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, Iterable, List, Mapping, Sequence


@dataclass(frozen=True)
class LeadProfile:
    """Firmographic fit and behavioral engagement signals for a single lead."""

    lead_id: str
    fit_signals: Mapping[str, float] = field(default_factory=dict)
    engagement_events: Mapping[str, int] = field(default_factory=dict)
    days_since_last_activity: float = 0.0
    estimated_acv: float = 0.0

    def __post_init__(self) -> None:
        if self.days_since_last_activity < 0.0:
            raise ValueError("days_since_last_activity must be non-negative")
        if self.estimated_acv < 0.0:
            raise ValueError("estimated_acv must be non-negative")


@dataclass(frozen=True)
class LeadScoringConfig:
    """Scoring weights, decay half-life, and qualification cutoffs."""

    fit_weights: Mapping[str, float] = field(
        default_factory=lambda: {
            "company_size_match": 20.0,
            "industry_match": 15.0,
            "budget_confirmed": 20.0,
            "decision_maker": 15.0,
        }
    )
    engagement_weights: Mapping[str, float] = field(
        default_factory=lambda: {
            "demo_request": 30.0,
            "pricing_page_view": 10.0,
            "whitepaper_download": 6.0,
            "webinar_attended": 12.0,
            "email_reply": 8.0,
        }
    )
    engagement_cap: float = 60.0
    decay_half_life_days: float = 21.0
    sql_threshold: float = 75.0
    mql_threshold: float = 45.0

    def __post_init__(self) -> None:
        if self.decay_half_life_days <= 0.0:
            raise ValueError("decay_half_life_days must be strictly positive")
        if not (0.0 < self.mql_threshold < self.sql_threshold <= 100.0):
            raise ValueError("thresholds must satisfy 0 < mql < sql <= 100")


@dataclass(frozen=True)
class ScoredLead:
    """Lead scoring output with fit, decayed engagement, and qualification grade."""

    lead_id: str
    fit_score: float
    engagement_score: float
    decay_factor: float
    total_score: float
    grade: str
    qualification: str
    expected_value: float


@dataclass(frozen=True)
class PipelineOpportunity:
    """Open sales opportunity used for weighted pipeline and velocity estimation."""

    opportunity_id: str
    stage: str
    amount: float
    win_probability: float
    age_days: float = 0.0

    def __post_init__(self) -> None:
        if self.amount < 0.0 or self.age_days < 0.0:
            raise ValueError("amount and age_days must be non-negative")
        if not (0.0 <= self.win_probability <= 1.0):
            raise ValueError("win_probability must be in [0, 1]")


@dataclass(frozen=True)
class PipelineVelocityReport:
    """Sales pipeline velocity summary (revenue generated per day/month)."""

    qualified_opportunities: int
    average_deal_value: float
    win_rate: float
    sales_cycle_days: float
    daily_velocity: float
    monthly_velocity: float
    total_pipeline_value: float
    weighted_pipeline_value: float
    stage_breakdown: Dict[str, float]


def _score_to_grade(score: float) -> str:
    if score >= 80.0:
        return "A"
    if score >= 65.0:
        return "B"
    if score >= 50.0:
        return "C"
    if score >= 35.0:
        return "D"
    return "F"


def score_lead(
    profile: LeadProfile,
    config: LeadScoringConfig | None = None,
    conversion_scale: float = 0.004,
) -> ScoredLead:
    """Compute fit score, recency-decayed engagement score, and qualification tier."""
    cfg = config or LeadScoringConfig()
    raw_fit = 0.0
    max_fit = sum(max(0.0, w) for w in cfg.fit_weights.values()) or 1.0
    for key, weight in cfg.fit_weights.items():
        val = max(0.0, min(1.0, float(profile.fit_signals.get(key, 0.0))))
        raw_fit += val * weight
    fit_score = min(40.0, (raw_fit / max_fit) * 40.0)

    raw_eng = 0.0
    for key, weight in cfg.engagement_weights.items():
        count = max(0, int(profile.engagement_events.get(key, 0)))
        raw_eng += count * weight

    decay = math.exp(-math.log(2.0) * profile.days_since_last_activity / cfg.decay_half_life_days)
    eng_score = min(cfg.engagement_cap, raw_eng * decay)
    total = max(0.0, min(100.0, fit_score + eng_score))

    if total >= cfg.sql_threshold:
        qualification = "SQL"
    elif total >= cfg.mql_threshold:
        qualification = "MQL"
    else:
        qualification = "nurture"

    est_prob = max(0.0, min(1.0, total * conversion_scale))
    return ScoredLead(
        lead_id=profile.lead_id,
        fit_score=fit_score,
        engagement_score=eng_score,
        decay_factor=decay,
        total_score=total,
        grade=_score_to_grade(total),
        qualification=qualification,
        expected_value=profile.estimated_acv * est_prob,
    )


def rank_leads(
    profiles: Iterable[LeadProfile],
    config: LeadScoringConfig | None = None,
) -> List[ScoredLead]:
    """Score and rank leads by descending total score and expected value."""
    cfg = config or LeadScoringConfig()
    scored = [score_lead(p, config=cfg) for p in profiles]
    scored.sort(key=lambda s: (s.total_score, s.expected_value), reverse=True)
    return scored


def compute_pipeline_velocity(
    opportunities: Sequence[PipelineOpportunity],
    win_rate: float,
    sales_cycle_days: float,
) -> PipelineVelocityReport:
    """Compute sales pipeline velocity: ``(N * ACV * WinRate) / SalesCycleDays``."""
    if not (0.0 <= win_rate <= 1.0):
        raise ValueError("win_rate must be in [0, 1]")
    if sales_cycle_days <= 0.0:
        raise ValueError("sales_cycle_days must be strictly positive")

    n = len(opportunities)
    if n == 0:
        return PipelineVelocityReport(
            qualified_opportunities=0,
            average_deal_value=0.0,
            win_rate=win_rate,
            sales_cycle_days=sales_cycle_days,
            daily_velocity=0.0,
            monthly_velocity=0.0,
            total_pipeline_value=0.0,
            weighted_pipeline_value=0.0,
            stage_breakdown={},
        )

    total_val = sum(opp.amount for opp in opportunities)
    weighted_val = sum(opp.amount * opp.win_probability for opp in opportunities)
    avg_deal = total_val / n
    daily_velocity = (n * avg_deal * win_rate) / sales_cycle_days

    stages: Dict[str, float] = {}
    for opp in opportunities:
        stages[opp.stage] = stages.get(opp.stage, 0.0) + opp.amount

    return PipelineVelocityReport(
        qualified_opportunities=n,
        average_deal_value=avg_deal,
        win_rate=win_rate,
        sales_cycle_days=sales_cycle_days,
        daily_velocity=daily_velocity,
        monthly_velocity=daily_velocity * 30.0,
        total_pipeline_value=total_val,
        weighted_pipeline_value=weighted_val,
        stage_breakdown=stages,
    )


def velocity_lever_impact(
    num_opportunities: int,
    avg_deal_value: float,
    win_rate: float,
    sales_cycle_days: float,
    improvement_pct: float = 0.10,
) -> Dict[str, float]:
    """Compare daily velocity gain from improving each velocity lever by ``improvement_pct``."""
    if num_opportunities <= 0 or avg_deal_value < 0.0 or sales_cycle_days <= 0.0:
        raise ValueError("opportunities and sales_cycle_days must be > 0, avg_deal_value >= 0")
    if not (0.0 < win_rate <= 1.0):
        raise ValueError("win_rate must be in (0, 1]")

    base = (num_opportunities * avg_deal_value * win_rate) / sales_cycle_days
    mult = 1.0 + improvement_pct
    return {
        "baseline_daily_velocity": base,
        "opportunities_gain": base * mult - base,
        "deal_size_gain": base * mult - base,
        "win_rate_gain": (num_opportunities * avg_deal_value * min(1.0, win_rate * mult)) / sales_cycle_days - base,
        "cycle_reduction_gain": (num_opportunities * avg_deal_value * win_rate) / max(1e-6, sales_cycle_days * (1.0 - improvement_pct)) - base,
    }
