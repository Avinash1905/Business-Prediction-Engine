"""Multi-touch, exact Shapley, and Markov-chain marketing attribution."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, FrozenSet, Iterable, List, Mapping, Sequence, Set, Tuple


@dataclass(frozen=True)
class CustomerJourney:
    """Ordered sequence of marketing touchpoints leading to conversion or drop-off."""

    journey_id: str
    channels: Tuple[str, ...]
    converted: bool
    value: float = 1.0

    def __post_init__(self) -> None:
        if self.value < 0.0:
            raise ValueError("value must be non-negative")


def _normalize_credits(raw: Mapping[str, float], target_total: float) -> Dict[str, float]:
    total = sum(raw.values())
    if total <= 0.0 or target_total == 0.0:
        return {k: 0.0 for k in raw}
    scale = target_total / total
    return {k: v * scale for k, v in raw.items()}


def attribute_heuristic(
    journeys: Sequence[CustomerJourney],
    model: str = "linear",
    half_life_steps: float = 2.0,
    edge_weight: float = 0.40,
) -> Dict[str, float]:
    """Attribute conversion value using classic heuristic multi-touch models.

    Supported models: ``first_touch``, ``last_touch``, ``linear``,
    ``time_decay``, and ``position_based``.
    """
    credits: Dict[str, float] = {}
    valid_models = {"first_touch", "last_touch", "linear", "time_decay", "position_based"}
    if model not in valid_models:
        raise ValueError(f"unsupported model '{model}'; choose from {sorted(valid_models)}")
    if half_life_steps <= 0.0:
        raise ValueError("half_life_steps must be strictly positive")
    if not (0.0 <= edge_weight <= 0.5):
        raise ValueError("edge_weight must be in [0.0, 0.5]")

    for journey in journeys:
        if not journey.converted or not journey.channels or journey.value == 0.0:
            continue
        ch = journey.channels
        n = len(ch)
        val = journey.value

        if model == "first_touch":
            credits[ch[0]] = credits.get(ch[0], 0.0) + val
        elif model == "last_touch":
            credits[ch[-1]] = credits.get(ch[-1], 0.0) + val
        elif model == "linear":
            share = val / n
            for c in ch:
                credits[c] = credits.get(c, 0.0) + share
        elif model == "time_decay":
            raw_weights = [
                math.exp(-math.log(2.0) * (n - 1 - idx) / half_life_steps)
                for idx in range(n)
            ]
            w_sum = sum(raw_weights)
            for c, w in zip(ch, raw_weights):
                credits[c] = credits.get(c, 0.0) + val * (w / w_sum)
        elif model == "position_based":
            if n == 1:
                credits[ch[0]] = credits.get(ch[0], 0.0) + val
            elif n == 2:
                credits[ch[0]] = credits.get(ch[0], 0.0) + val * 0.5
                credits[ch[1]] = credits.get(ch[1], 0.0) + val * 0.5
            else:
                middle_share = (1.0 - 2.0 * edge_weight) / (n - 2)
                credits[ch[0]] = credits.get(ch[0], 0.0) + val * edge_weight
                credits[ch[-1]] = credits.get(ch[-1], 0.0) + val * edge_weight
                for c in ch[1:-1]:
                    credits[c] = credits.get(c, 0.0) + val * middle_share

    return credits


def build_coalition_values(journeys: Sequence[CustomerJourney]) -> Dict[FrozenSet[str], float]:
    """Aggregate total conversion value for every observed unique channel subset."""
    values: Dict[FrozenSet[str], float] = {}
    for journey in journeys:
        if not journey.converted or not journey.channels:
            continue
        subset = frozenset(journey.channels)
        values[subset] = values.get(subset, 0.0) + journey.value
    return values


def compute_shapley_attribution(
    journeys: Sequence[CustomerJourney],
) -> Dict[str, float]:
    """Compute exact cooperative-game Shapley attribution values across channels.

    Uses the additive characteristic function where ``v(S)`` equals the sum of
    converted value for journeys whose distinct channel set is a subset of ``S``
    (equivalently, each observed coalition splits its value fairly across its
    present members when computed via marginal contributions).
    """
    subset_values = build_coalition_values(journeys)
    all_channels: List[str] = sorted({c for sub in subset_values for c in sub})
    n = len(all_channels)
    if n == 0:
        return {}

    # Exact coalition-decomposition identity for super-additive subset sums:
    # For each converted journey coalition T, Shapley assigns |T|^(-1) * val(T)
    # to each member when v(S) = sum_{T <= S} val(T) (Harsanyi dividend theorem).
    if n > 12:
        shapley: Dict[str, float] = {c: 0.0 for c in all_channels}
        for coalition, val in subset_values.items():
            share = val / len(coalition)
            for c in coalition:
                shapley[c] += share
        return shapley

    # Explicit coalition marginal formula using memoized subset values for transparency
    def v(coalition: FrozenSet[str]) -> float:
        return sum(val for t_set, val in subset_values.items() if t_set.issubset(coalition))

    fact = [math.factorial(k) for k in range(n + 1)]
    channel_set = set(all_channels)
    shapley = {c: 0.0 for c in all_channels}

    # Iterate only over unique subsets induced by observed channel combinations
    subsets: Set[FrozenSet[str]] = {frozenset()}
    for c in all_channels:
        subsets |= {s | {c} for s in subsets}

    v_cache: Dict[FrozenSet[str], float] = {s: v(s) for s in subsets}
    for player in all_channels:
        others = channel_set - {player}
        phi = 0.0
        for s in subsets:
            if player in s or not s.issubset(others):
                continue
            k = len(s)
            weight = (fact[k] * fact[n - k - 1]) / fact[n]
            phi += weight * (v_cache[s | {player}] - v_cache[s])
        shapley[player] = phi

    total_value = sum(subset_values.values())
    return _normalize_credits(shapley, total_value)


def compute_markov_attribution(
    journeys: Sequence[CustomerJourney],
) -> Dict[str, float]:
    """Compute first-order Markov-chain removal-effect attribution.

    Builds transition probabilities among ``(start)``, channels, ``(conv)``,
    and ``(null)``, then measures the relative conversion drop when each channel
    is replaced with an absorbing ``(null)`` state.
    """
    start_state = "__START__"
    conv_state = "__CONV__"
    null_state = "__NULL__"

    counts: Dict[str, Dict[str, float]] = {}
    channels: Set[str] = set()
    total_conv_value = 0.0

    for journey in journeys:
        if not journey.channels:
            continue
        channels.update(journey.channels)
        seq = [start_state, *journey.channels, conv_state if journey.converted else null_state]
        if journey.converted:
            total_conv_value += journey.value
        for src, dst in zip(seq[:-1], seq[1:]):
            row = counts.setdefault(src, {})
            row[dst] = row.get(dst, 0.0) + 1.0

    if not channels or total_conv_value == 0.0:
        return {c: 0.0 for c in sorted(channels)}

    transitions: Dict[str, Dict[str, float]] = {}
    for src, row in counts.items():
        row_sum = sum(row.values())
        if row_sum > 0.0:
            transitions[src] = {dst: cnt / row_sum for dst, cnt in row.items()}

    def _absorption_prob(removed: str | None = None, max_iter: int = 200, tol: float = 1e-10) -> float:
        states = [start_state, *sorted(c for c in channels if c != removed)]
        prob: Dict[str, float] = {st: 0.0 for st in states}
        prob[conv_state] = 1.0
        prob[null_state] = 0.0
        if removed is not None:
            prob[removed] = 0.0

        for _ in range(max_iter):
            max_diff = 0.0
            for st in states:
                row = transitions.get(st)
                if not row:
                    continue
                new_val = sum(p * prob.get(dst, 0.0) for dst, p in row.items())
                diff = abs(new_val - prob[st])
                if diff > max_diff:
                    max_diff = diff
                prob[st] = new_val
            if max_diff < tol:
                break
        return prob[start_state]

    base_conv = _absorption_prob(removed=None)
    if base_conv <= 0.0:
        return {c: 0.0 for c in sorted(channels)}

    removal_effects: Dict[str, float] = {}
    for ch in sorted(channels):
        with_removed = _absorption_prob(removed=ch)
        removal_effects[ch] = max(0.0, 1.0 - with_removed / base_conv)

    return _normalize_credits(removal_effects, total_conv_value)


def compare_attribution_models(
    journeys: Sequence[CustomerJourney],
) -> Dict[str, Dict[str, float]]:
    """Run heuristic, Shapley, and Markov attribution models side by side."""
    return {
        "first_touch": attribute_heuristic(journeys, model="first_touch"),
        "last_touch": attribute_heuristic(journeys, model="last_touch"),
        "linear": attribute_heuristic(journeys, model="linear"),
        "time_decay": attribute_heuristic(journeys, model="time_decay"),
        "position_based": attribute_heuristic(journeys, model="position_based"),
        "shapley": compute_shapley_attribution(journeys),
        "markov": compute_markov_attribution(journeys),
    }


def compute_channel_roas(
    attributed_revenue: Mapping[str, float],
    channel_spend: Mapping[str, float],
) -> Dict[str, float]:
    """Compute Return on Ad Spend (ROAS) per channel."""
    roas: Dict[str, float] = {}
    for ch, rev in attributed_revenue.items():
        spend = float(channel_spend.get(ch, 0.0))
        roas[ch] = (rev / spend) if spend > 0.0 else 0.0
    return roas
