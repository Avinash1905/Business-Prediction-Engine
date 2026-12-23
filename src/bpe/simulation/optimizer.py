"""Constrained marketing mix budget optimizer via projected gradient ascent."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Sequence


@dataclass(frozen=True)
class ChannelResponse:
    """Diminishing-returns marketing channel response curve with spend bounds.

    Supports ``kind="hill"`` (``scale * x^alpha / (half_sat^alpha + x^alpha)``)
    and ``kind="log"`` (``scale * ln(1 + x / half_sat)``).
    """

    name: str
    scale: float
    half_saturation: float
    alpha: float = 1.0
    min_spend: float = 0.0
    max_spend: float = math.inf
    kind: str = "log"

    def __post_init__(self) -> None:
        if self.scale < 0.0 or self.half_saturation <= 0.0 or self.alpha <= 0.0:
            raise ValueError("scale >= 0, half_saturation > 0, and alpha > 0 required")
        if self.min_spend < 0.0 or self.max_spend < self.min_spend:
            raise ValueError("require 0 <= min_spend <= max_spend")
        if self.kind not in {"log", "hill"}:
            raise ValueError("kind must be 'log' or 'hill'")

    def response(self, spend: float) -> float:
        """Evaluate expected return (revenue or conversions) at ``spend``."""
        x = max(0.0, spend)
        if self.kind == "log":
            return self.scale * math.log1p(x / self.half_saturation)
        if x == 0.0:
            return 0.0
        xa = x**self.alpha
        ha = self.half_saturation**self.alpha
        return self.scale * (xa / (ha + xa))

    def marginal_response(self, spend: float) -> float:
        """Evaluate first derivative ``d(response)/d(spend)`` at ``spend``."""
        x = max(0.0, spend)
        if self.kind == "log":
            return self.scale / (self.half_saturation + x)
        if x == 0.0:
            if self.alpha < 1.0:
                return math.inf
            if self.alpha == 1.0:
                return self.scale / self.half_saturation
            return 0.0
        xa = x**self.alpha
        ha = self.half_saturation**self.alpha
        denom = ha + xa
        return self.scale * (self.alpha * ha * (x ** (self.alpha - 1.0))) / (denom * denom)


@dataclass(frozen=True)
class AllocationResult:
    """Optimized budget allocation with per-channel returns and marginal ROI."""

    total_budget: float
    total_allocated: float
    total_return: float
    blended_roi: float
    channel_spend: Dict[str, float]
    channel_return: Dict[str, float]
    channel_marginal_roi: Dict[str, float]
    iterations: int


def project_bounded_simplex(
    values: Sequence[float],
    budget: float,
    lower_bounds: Sequence[float],
    upper_bounds: Sequence[float],
    tol: float = 1e-9,
    max_iter: int = 100,
) -> List[float]:
    """Project ``values`` onto ``{x : sum(x) == budget, lower <= x <= upper}``.

    Solves ``sum(clip(v_i - tau, l_i, u_i)) == budget`` via monotone bisection on ``tau``.
    """
    n = len(values)
    if not (n == len(lower_bounds) == len(upper_bounds)):
        raise ValueError("values and bound sequences must have equal length")
    lo_sum = sum(lower_bounds)
    hi_sum = sum(upper_bounds)
    if budget < lo_sum - 1e-9:
        raise ValueError("budget is smaller than sum of lower bounds")
    if budget > hi_sum + 1e-9:
        raise ValueError("budget exceeds sum of upper bounds")

    def _clip_sum(tau: float) -> float:
        return sum(
            max(lo, min(hi, v - tau))
            for v, lo, hi in zip(values, lower_bounds, upper_bounds)
        )

    tau_low = min(v - hi if math.isfinite(hi) else v - budget for v, hi in zip(values, upper_bounds))
    tau_high = max(v - lo for v, lo in zip(values, lower_bounds))

    for _ in range(max_iter):
        mid = 0.5 * (tau_low + tau_high)
        s = _clip_sum(mid)
        if abs(s - budget) <= tol:
            tau_low = tau_high = mid
            break
        if s > budget:
            tau_low = mid
        else:
            tau_high = mid

    tau = 0.5 * (tau_low + tau_high)
    return [
        max(lo, min(hi, v - tau))
        for v, lo, hi in zip(values, lower_bounds, upper_bounds)
    ]


def optimize_marketing_mix(
    channels: Sequence[ChannelResponse],
    total_budget: float,
    max_iterations: int = 300,
    tol: float = 1e-6,
    initial_step: float | None = None,
) -> AllocationResult:
    """Maximize aggregate channel response subject to budget and box constraints."""
    if not channels:
        raise ValueError("channels must not be empty")
    if total_budget < 0.0:
        raise ValueError("total_budget must be non-negative")

    lows = [ch.min_spend for ch in channels]
    highs = [ch.max_spend for ch in channels]
    x = project_bounded_simplex([total_budget / len(channels)] * len(channels), total_budget, lows, highs)

    def _objective(alloc: Sequence[float]) -> float:
        return sum(ch.response(spend) for ch, spend in zip(channels, alloc))

    def _gradient(alloc: Sequence[float]) -> List[float]:
        grads: List[float] = []
        for ch, spend in zip(channels, alloc):
            g = ch.marginal_response(spend)
            grads.append(g if math.isfinite(g) else 1e9)
        return grads

    base_step = initial_step if initial_step is not None else max(1.0, total_budget * 0.25)
    cur_obj = _objective(x)
    iters = 0

    for step_idx in range(1, max_iterations + 1):
        iters = step_idx
        grad = _gradient(x)
        step = base_step
        accepted = False
        new_x = x
        new_obj = cur_obj

        # Backtracking line search over projected gradient step
        for _ in range(25):
            candidate = [xi + step * gi for xi, gi in zip(x, grad)]
            proj = project_bounded_simplex(candidate, total_budget, lows, highs)
            cand_obj = _objective(proj)
            if cand_obj >= cur_obj - 1e-12:
                new_x = proj
                new_obj = cand_obj
                accepted = True
                break
            step *= 0.5

        if not accepted:
            break
        diff = max(abs(a - b) for a, b in zip(new_x, x))
        x = new_x
        if abs(new_obj - cur_obj) <= tol and diff <= tol:
            cur_obj = new_obj
            break
        cur_obj = new_obj

    ch_spend = {ch.name: spend for ch, spend in zip(channels, x)}
    ch_ret = {ch.name: ch.response(spend) for ch, spend in zip(channels, x)}
    ch_mroi = {ch.name: ch.marginal_response(spend) for ch, spend in zip(channels, x)}
    allocated = sum(x)
    total_ret = sum(ch_ret.values())

    return AllocationResult(
        total_budget=total_budget,
        total_allocated=allocated,
        total_return=total_ret,
        blended_roi=(total_ret / allocated) if allocated > 0.0 else 0.0,
        channel_spend=ch_spend,
        channel_return=ch_ret,
        channel_marginal_roi=ch_mroi,
        iterations=iters,
    )


def greedy_incremental_allocation(
    channels: Sequence[ChannelResponse],
    total_budget: float,
    step_size: float,
) -> AllocationResult:
    """Allocate budget in discrete increments to the highest marginal-return channel."""
    if not channels or total_budget < 0.0 or step_size <= 0.0:
        raise ValueError("require non-empty channels, budget >= 0, step_size > 0")

    spend = [ch.min_spend for ch in channels]
    remaining = total_budget - sum(spend)
    if remaining < -1e-9:
        raise ValueError("total_budget is smaller than sum of channel min_spend values")
    remaining = max(0.0, remaining)

    steps = 0
    while remaining > 1e-9:
        inc = min(step_size, remaining)
        eligible = [i for i, ch in enumerate(channels) if spend[i] + inc <= ch.max_spend + 1e-9]
        if not eligible:
            break
        best_idx = max(
            eligible,
            key=lambda i: (channels[i].response(spend[i] + inc) - channels[i].response(spend[i])) / inc,
        )
        spend[best_idx] += inc
        remaining -= inc
        steps += 1

    ch_spend = {ch.name: s for ch, s in zip(channels, spend)}
    ch_ret = {ch.name: ch.response(s) for ch, s in zip(channels, spend)}
    ch_mroi = {ch.name: ch.marginal_response(s) for ch, s in zip(channels, spend)}
    allocated = sum(spend)
    total_ret = sum(ch_ret.values())
    return AllocationResult(
        total_budget=total_budget,
        total_allocated=allocated,
        total_return=total_ret,
        blended_roi=(total_ret / allocated) if allocated > 0.0 else 0.0,
        channel_spend=ch_spend,
        channel_return=ch_ret,
        channel_marginal_roi=ch_mroi,
        iterations=steps,
    )
