"""Decile lift tables, cumulative gain curves, KS statistic, and top-k ranking."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Sequence, Tuple


def _sort_pairs(
    y_true: Sequence[int],
    y_score: Sequence[float],
) -> List[Tuple[int, float]]:
    if len(y_true) == 0:
        raise ValueError("Input sequences must not be empty.")
    if len(y_true) != len(y_score):
        raise ValueError("y_true and y_score must have equal length.")
    pairs: List[Tuple[int, float]] = []
    for idx, (yt, ys) in enumerate(zip(y_true, y_score)):
        if yt not in (0, 1):
            raise ValueError(f"Expected binary label 0/1 at index {idx}, got {yt}.")
        sf = float(ys)
        if not math.isfinite(sf):
            raise ValueError(f"Non-finite score at index {idx}.")
        pairs.append((int(yt), sf))
    pairs.sort(key=lambda item: item[1], reverse=True)
    return pairs


@dataclass(frozen=True)
class LiftBucket:
    """Statistics for a single score quantile bucket (e.g., decile)."""

    bucket: int
    n_total: int
    n_pos: int
    n_neg: int
    min_score: float
    max_score: float
    response_rate: float
    lift: float
    cumulative_population_share: float
    cumulative_pos_share: float
    cumulative_neg_share: float
    cumulative_lift: float
    ks: float

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class KSResult:
    """Kolmogorov-Smirnov separation summary between positive and negative scores."""

    ks_statistic: float
    threshold: float
    positive_cdf: float
    negative_cdf: float
    population_fraction: float


@dataclass(frozen=True)
class RankingSummary:
    """Composite ranking evaluation summary for propensity/risk scoring models."""

    n_samples: int
    n_positives: int
    base_rate: float
    ks: KSResult
    gini: float
    top_decile_lift: float
    top_20_capture_rate: float
    lift_table: List[LiftBucket]

    def to_dict(self) -> Dict[str, object]:
        return {
            "n_samples": self.n_samples,
            "n_positives": self.n_positives,
            "base_rate": self.base_rate,
            "ks": asdict(self.ks),
            "gini": self.gini,
            "top_decile_lift": self.top_decile_lift,
            "top_20_capture_rate": self.top_20_capture_rate,
            "lift_table": [b.to_dict() for b in self.lift_table],
        }


def compute_lift_table(
    y_true: Sequence[int],
    y_score: Sequence[float],
    n_buckets: int = 10,
) -> List[LiftBucket]:
    """Build a sorted decile/quantile lift table from highest to lowest score."""
    if n_buckets < 2:
        raise ValueError("n_buckets must be at least 2.")
    pairs = _sort_pairs(y_true, y_score)
    total = len(pairs)
    total_pos = sum(label for label, _ in pairs)
    total_neg = total - total_pos
    if total_pos == 0 or total_neg == 0:
        raise ValueError("Lift table requires both positive and negative outcomes.")

    base_rate = total_pos / total
    effective_buckets = min(n_buckets, total)
    buckets: List[LiftBucket] = []

    cum_total = 0
    cum_pos = 0
    cum_neg = 0

    for b in range(effective_buckets):
        start = (b * total) // effective_buckets
        end = ((b + 1) * total) // effective_buckets
        chunk = pairs[start:end]
        n_b = len(chunk)
        n_pos = sum(label for label, _ in chunk)
        n_neg = n_b - n_pos
        scores_b = [s for _, s in chunk]

        cum_total += n_b
        cum_pos += n_pos
        cum_neg += n_neg

        pop_share = cum_total / total
        pos_share = cum_pos / total_pos
        neg_share = cum_neg / total_neg
        resp_rate = n_pos / n_b
        cum_rate = cum_pos / cum_total

        buckets.append(
            LiftBucket(
                bucket=b + 1,
                n_total=n_b,
                n_pos=n_pos,
                n_neg=n_neg,
                min_score=min(scores_b),
                max_score=max(scores_b),
                response_rate=resp_rate,
                lift=resp_rate / base_rate,
                cumulative_population_share=pop_share,
                cumulative_pos_share=pos_share,
                cumulative_neg_share=neg_share,
                cumulative_lift=cum_rate / base_rate,
                ks=abs(pos_share - neg_share),
            )
        )
    return buckets


def cumulative_gain_curve(
    y_true: Sequence[int],
    y_score: Sequence[float],
) -> Tuple[List[float], List[float]]:
    """Compute cumulative gain coordinates (population_fraction, positive_capture)."""
    pairs = _sort_pairs(y_true, y_score)
    total = len(pairs)
    total_pos = sum(label for label, _ in pairs)
    if total_pos == 0:
        raise ValueError("Cumulative gain requires at least one positive label.")

    pop_frac = [0.0]
    gain = [0.0]
    cum_pos = 0
    for idx, (label, _) in enumerate(pairs, start=1):
        cum_pos += label
        pop_frac.append(idx / total)
        gain.append(cum_pos / total_pos)
    return pop_frac, gain


def ks_statistic(y_true: Sequence[int], y_score: Sequence[float]) -> KSResult:
    """Compute the two-sample Kolmogorov-Smirnov separation statistic."""
    pairs = _sort_pairs(y_true, y_score)
    total = len(pairs)
    total_pos = sum(label for label, _ in pairs)
    total_neg = total - total_pos
    if total_pos == 0 or total_neg == 0:
        raise ValueError("KS statistic requires both positive and negative outcomes.")

    cum_pos = 0
    cum_neg = 0
    best_ks = -1.0
    best_res = KSResult(0.0, pairs[0][1], 0.0, 0.0, 0.0)

    i = 0
    while i < total:
        score_val = pairs[i][1]
        while i < total and pairs[i][1] == score_val:
            if pairs[i][0] == 1:
                cum_pos += 1
            else:
                cum_neg += 1
            i += 1
        p_cdf = cum_pos / total_pos
        n_cdf = cum_neg / total_neg
        diff = abs(p_cdf - n_cdf)
        if diff > best_ks:
            best_ks = diff
            best_res = KSResult(
                ks_statistic=diff,
                threshold=score_val,
                positive_cdf=p_cdf,
                negative_cdf=n_cdf,
                population_fraction=i / total,
            )
    return best_res


def gini_coefficient(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Compute Somers' D / Gini coefficient normalized by positive-negative pairs."""
    pop_frac, gain = cumulative_gain_curve(y_true, y_score)
    total = len(y_true)
    total_pos = sum(int(y) for y in y_true)
    base_rate = total_pos / total
    if base_rate >= 1.0:
        return 0.0
    auc_gain = sum(
        0.5 * (gain[i] + gain[i - 1]) * (pop_frac[i] - pop_frac[i - 1])
        for i in range(1, len(pop_frac))
    )
    # Transform cumulative gain AUC to Gini = (2 * AUC_gain - 1) / (1 - base_rate)
    return (2.0 * auc_gain - 1.0) / (1.0 - base_rate)


def precision_at_k(
    y_true: Sequence[int],
    y_score: Sequence[float],
    k: int,
) -> float:
    """Compute precision among the top-k highest scored items."""
    if k <= 0:
        raise ValueError("k must be positive.")
    pairs = _sort_pairs(y_true, y_score)
    top_k = pairs[: min(k, len(pairs))]
    return sum(label for label, _ in top_k) / len(top_k)


def recall_at_k(
    y_true: Sequence[int],
    y_score: Sequence[float],
    k: int,
) -> float:
    """Compute recall (capture rate) among the top-k highest scored items."""
    if k <= 0:
        raise ValueError("k must be positive.")
    pairs = _sort_pairs(y_true, y_score)
    total_pos = sum(label for label, _ in pairs)
    if total_pos == 0:
        raise ValueError("recall_at_k requires at least one positive example.")
    top_k = pairs[: min(k, len(pairs))]
    return sum(label for label, _ in top_k) / total_pos


def capture_rate_at_fraction(
    y_true: Sequence[int],
    y_score: Sequence[float],
    fraction: float,
) -> float:
    """Compute positive capture rate in the top fraction of the population."""
    if not (0.0 < fraction <= 1.0):
        raise ValueError("fraction must lie in (0, 1].")
    k = max(1, int(math.ceil(len(y_true) * fraction)))
    return recall_at_k(y_true, y_score, k)


def evaluate_ranking(
    y_true: Sequence[int],
    y_score: Sequence[float],
    n_buckets: int = 10,
) -> RankingSummary:
    """Build a complete ranking summary with lift table, KS, and Gini."""
    table = compute_lift_table(y_true, y_score, n_buckets=n_buckets)
    ks_res = ks_statistic(y_true, y_score)
    n_pos = sum(int(y) for y in y_true)
    return RankingSummary(
        n_samples=len(y_true),
        n_positives=n_pos,
        base_rate=n_pos / len(y_true),
        ks=ks_res,
        gini=gini_coefficient(y_true, y_score),
        top_decile_lift=table[0].lift,
        top_20_capture_rate=capture_rate_at_fraction(y_true, y_score, 0.20),
        lift_table=table,
    )
