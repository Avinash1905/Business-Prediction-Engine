"""RFM (Recency, Frequency, Monetary) customer segmentation and tier routing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Mapping, Sequence, Tuple


@dataclass(frozen=True)
class RFMRecord:
    """Raw recency, frequency, and monetary metrics for one customer."""

    customer_id: str
    recency_days: float
    frequency: int
    monetary: float

    def __post_init__(self) -> None:
        if self.recency_days < 0.0:
            raise ValueError("recency_days must be non-negative")
        if self.frequency < 0:
            raise ValueError("frequency must be non-negative")
        if self.monetary < 0.0:
            raise ValueError("monetary must be non-negative")


@dataclass(frozen=True)
class RFMScore:
    """Scored and segmented RFM profile for one customer."""

    customer_id: str
    recency_days: float
    frequency: int
    monetary: float
    r_score: int
    f_score: int
    m_score: int
    rfm_code: str
    weighted_score: float
    segment: str
    action_tier: str


@dataclass(frozen=True)
class SegmentSummary:
    """Aggregated statistics for a single RFM segment."""

    segment: str
    customer_count: int
    customer_share: float
    total_monetary: float
    revenue_share: float
    mean_recency: float
    mean_frequency: float
    mean_monetary: float


DEFAULT_TIER_ACTIONS: Dict[str, str] = {
    "champions": "vip_retention",
    "loyal": "upsell_cross_sell",
    "potential_loyalist": "nurture_membership",
    "new_customers": "onboarding_activation",
    "promising": "engagement_offer",
    "need_attention": "reactivation_reminder",
    "at_risk": "winback_priority",
    "cant_lose_them": "executive_outreach",
    "hibernating": "low_cost_reengagement",
    "lost": "suppress_or_sunset",
}


def aggregate_transactions(
    transactions: Iterable[Tuple[str, float, float]],
    reference_day: float,
) -> List[RFMRecord]:
    """Aggregate ``(customer_id, day_timestamp, amount)`` tuples into RFM records.

    ``reference_day`` is the snapshot day; recency is ``reference_day - last_day``.
    """
    grouped: Dict[str, List[float]] = {}
    last_day: Dict[str, float] = {}
    for cid, day, amount in transactions:
        if amount < 0.0:
            raise ValueError("transaction amount must be non-negative")
        if day > reference_day:
            raise ValueError("transaction day cannot exceed reference_day")
        grouped.setdefault(cid, []).append(amount)
        if cid not in last_day or day > last_day[cid]:
            last_day[cid] = day

    records: List[RFMRecord] = []
    for cid, amounts in sorted(grouped.items()):
        records.append(
            RFMRecord(
                customer_id=cid,
                recency_days=reference_day - last_day[cid],
                frequency=len(amounts),
                monetary=sum(amounts),
            )
        )
    return records


def _quantile_cutoffs(values: Sequence[float], bins: int) -> List[float]:
    """Compute ascending quantile cutoffs dividing ``values`` into ``bins`` groups."""
    sorted_vals = sorted(values)
    n = len(sorted_vals)
    cutoffs: List[float] = []
    for k in range(1, bins):
        pos = (n - 1) * (k / bins)
        low = int(pos)
        high = min(n - 1, low + 1)
        frac = pos - low
        cutoffs.append(sorted_vals[low] * (1.0 - frac) + sorted_vals[high] * frac)
    return cutoffs


def _score_value(value: float, cutoffs: Sequence[float], reverse: bool = False) -> int:
    """Assign a 1..bins score given ascending quantile cutoffs."""
    score = 1
    for cutoff in cutoffs:
        if value > cutoff:
            score += 1
        else:
            break
    if reverse:
        bins = len(cutoffs) + 1
        return bins + 1 - score
    return score


def classify_rfm_segment(r: int, f: int, m: int) -> str:
    """Map 1..5 RFM scores into a named marketing segment."""
    fm = (f + m) / 2.0
    if r >= 4 and f >= 4 and m >= 4:
        return "champions"
    if r >= 3 and fm >= 4.0:
        return "loyal"
    if r >= 4 and f in (2, 3):
        return "potential_loyalist"
    if r == 5 and f == 1:
        return "new_customers"
    if r == 4 and f == 1:
        return "promising"
    if r == 3 and f == 3:
        return "need_attention"
    if r <= 2 and f >= 4 and m >= 4:
        return "cant_lose_them"
    if r <= 2 and fm >= 3.0:
        return "at_risk"
    if r == 2 and f <= 2:
        return "hibernating"
    if r == 1 and f <= 2:
        return "lost"
    return "need_attention"


def score_rfm(
    records: Sequence[RFMRecord],
    bins: int = 5,
    weights: Tuple[float, float, float] = (0.35, 0.35, 0.30),
    tier_map: Mapping[str, str] | None = None,
) -> List[RFMScore]:
    """Score a population of :class:`RFMRecord` values and route into action tiers."""
    if not records:
        return []
    if bins < 2:
        raise ValueError("bins must be at least 2")
    if abs(sum(weights) - 1.0) > 1e-6 or any(w < 0.0 for w in weights):
        raise ValueError("weights must be non-negative and sum to 1.0")

    routing = tier_map or DEFAULT_TIER_ACTIONS
    r_cuts = _quantile_cutoffs([rec.recency_days for rec in records], bins)
    f_cuts = _quantile_cutoffs([float(rec.frequency) for rec in records], bins)
    m_cuts = _quantile_cutoffs([rec.monetary for rec in records], bins)

    w_r, w_f, w_m = weights
    scores: List[RFMScore] = []
    for rec in records:
        r_s = _score_value(rec.recency_days, r_cuts, reverse=True)
        f_s = _score_value(float(rec.frequency), f_cuts, reverse=False)
        m_s = _score_value(rec.monetary, m_cuts, reverse=False)
        # Scale classification thresholds if bins != 5
        r_5 = round(1 + (r_s - 1) * 4 / (bins - 1))
        f_5 = round(1 + (f_s - 1) * 4 / (bins - 1))
        m_5 = round(1 + (m_s - 1) * 4 / (bins - 1))
        segment = classify_rfm_segment(r_5, f_5, m_5)
        weighted = w_r * r_s + w_f * f_s + w_m * m_s
        scores.append(
            RFMScore(
                customer_id=rec.customer_id,
                recency_days=rec.recency_days,
                frequency=rec.frequency,
                monetary=rec.monetary,
                r_score=r_s,
                f_score=f_s,
                m_score=m_s,
                rfm_code=f"{r_s}{f_s}{m_s}",
                weighted_score=weighted,
                segment=segment,
                action_tier=routing.get(segment, "standard_nurture"),
            )
        )

    scores.sort(key=lambda item: (item.weighted_score, item.monetary), reverse=True)
    return scores


def route_customers_by_tier(
    scores: Sequence[RFMScore],
    custom_router: Callable[[RFMScore], str] | None = None,
) -> Dict[str, List[RFMScore]]:
    """Group scored customers by action tier (or custom routing function)."""
    routed: Dict[str, List[RFMScore]] = {}
    for item in scores:
        key = custom_router(item) if custom_router is not None else item.action_tier
        routed.setdefault(key, []).append(item)
    return routed


def summarize_segments(scores: Sequence[RFMScore]) -> List[SegmentSummary]:
    """Compute customer and revenue shares for each segment."""
    if not scores:
        return []
    total_customers = len(scores)
    total_revenue = sum(item.monetary for item in scores)

    buckets: Dict[str, List[RFMScore]] = {}
    for item in scores:
        buckets.setdefault(item.segment, []).append(item)

    summaries: List[SegmentSummary] = []
    for seg, items in buckets.items():
        cnt = len(items)
        rev = sum(i.monetary for i in items)
        summaries.append(
            SegmentSummary(
                segment=seg,
                customer_count=cnt,
                customer_share=cnt / total_customers,
                total_monetary=rev,
                revenue_share=(rev / total_revenue) if total_revenue > 0.0 else 0.0,
                mean_recency=sum(i.recency_days for i in items) / cnt,
                mean_frequency=sum(i.frequency for i in items) / cnt,
                mean_monetary=rev / cnt,
            )
        )
    summaries.sort(key=lambda s: s.total_monetary, reverse=True)
    return summaries
