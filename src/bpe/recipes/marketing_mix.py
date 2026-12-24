"""Marketing mix modeling recipe with adstock, saturation, and budget allocation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence


@dataclass(frozen=True)
class ChannelInput:
    """Historical spend and saturation curve parameters for a channel."""

    name: str
    spend_series: List[float]
    decay: float
    half_saturation: float
    slope: float
    max_response: float
    min_share: float = 0.05
    max_share: float = 0.60


@dataclass(frozen=True)
class ChannelAttribution:
    """Attributed contribution and efficiency metrics for a channel."""

    name: str
    total_spend: float
    attributed_response: float
    avg_roas: float
    marginal_roas: float
    recommended_budget: float


@dataclass(frozen=True)
class MarketingMixResult:
    """Marketing mix attribution and optimized spend allocation."""

    attributions: List[ChannelAttribution]
    current_total_response: float
    optimized_total_response: float
    projected_lift_pct: float


def apply_geometric_adstock(spend: Sequence[float], decay: float) -> List[float]:
    """Transform a spend series via geometric carryover adstock."""
    if not (0.0 <= decay < 1.0):
        raise ValueError("decay must be in [0, 1)")
    out: List[float] = []
    carry = 0.0
    for amount in spend:
        carry = amount + decay * carry
        out.append(carry)
    return out


def hill_response(x: float, half_saturation: float, slope: float, max_response: float) -> float:
    """Evaluate Hill saturation curve for an effective spend level."""
    if x <= 0.0:
        return 0.0
    xs = x**slope
    ks = half_saturation**slope
    return max_response * (xs / (xs + ks))


def marginal_hill_response(x: float, half_saturation: float, slope: float, max_response: float) -> float:
    """Numerical derivative of Hill curve representing marginal return."""
    eps = max(1.0, x * 0.005)
    return (
        hill_response(x + eps, half_saturation, slope, max_response)
        - hill_response(max(0.0, x - eps), half_saturation, slope, max_response)
    ) / (2.0 * eps)


def _optimize_budget(
    channels: Sequence[ChannelInput],
    total_budget: float,
    steps: int = 200,
) -> Dict[str, float]:
    """Greedy marginal-return allocation honoring channel min/max budget shares."""
    alloc: Dict[str, float] = {ch.name: total_budget * ch.min_share for ch in channels}
    caps: Dict[str, float] = {ch.name: total_budget * ch.max_share for ch in channels}
    remaining = max(0.0, total_budget - sum(alloc.values()))
    if remaining <= 0.0:
        return alloc

    chunk = remaining / float(steps)
    for _ in range(steps):
        best_ch = None
        best_marginal = -1.0
        for ch in channels:
            if alloc[ch.name] + chunk > caps[ch.name] + 1e-9:
                continue
            m = marginal_hill_response(alloc[ch.name], ch.half_saturation, ch.slope, ch.max_response)
            if m > best_marginal:
                best_marginal = m
                best_ch = ch
        if best_ch is None:
            break
        alloc[best_ch.name] += chunk
    return alloc


def run_marketing_mix_recipe(
    channels: Sequence[ChannelInput],
    total_budget: float,
) -> MarketingMixResult:
    """Compute channel attributions and propose an optimized budget mix."""
    if not channels:
        raise ValueError("At least one channel is required")
    if total_budget <= 0:
        raise ValueError("total_budget must be positive")
    if sum(ch.min_share for ch in channels) > 1.0 + 1e-9:
        raise ValueError("Sum of channel min_share values cannot exceed 1.0")

    optimized = _optimize_budget(channels, total_budget)
    attributions: List[ChannelAttribution] = []
    cur_total = 0.0
    opt_total = 0.0

    for ch in channels:
        adstocked = apply_geometric_adstock(ch.spend_series, ch.decay)
        resp_series = [hill_response(val, ch.half_saturation, ch.slope, ch.max_response) for val in adstocked]
        total_spend = sum(ch.spend_series)
        total_resp = sum(resp_series)
        avg_roas = total_resp / total_spend if total_spend > 0 else 0.0
        rec_budget = optimized[ch.name]
        cur_avg_spend = total_spend / max(len(ch.spend_series), 1)
        m_roas = marginal_hill_response(cur_avg_spend, ch.half_saturation, ch.slope, ch.max_response)

        cur_total += hill_response(cur_avg_spend, ch.half_saturation, ch.slope, ch.max_response)
        opt_total += hill_response(rec_budget, ch.half_saturation, ch.slope, ch.max_response)

        attributions.append(
            ChannelAttribution(
                name=ch.name,
                total_spend=round(total_spend, 2),
                attributed_response=round(total_resp, 2),
                avg_roas=round(avg_roas, 4),
                marginal_roas=round(m_roas, 4),
                recommended_budget=round(rec_budget, 2),
            )
        )

    lift_pct = ((opt_total - cur_total) / cur_total * 100.0) if not math.isclose(cur_total, 0.0) else 0.0
    return MarketingMixResult(
        attributions=attributions,
        current_total_response=round(cur_total, 2),
        optimized_total_response=round(opt_total, 2),
        projected_lift_pct=round(lift_pct, 2),
    )
