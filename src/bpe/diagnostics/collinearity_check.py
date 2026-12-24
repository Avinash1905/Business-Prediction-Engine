"""Multicollinearity diagnostic computing pairwise correlations and VIF scores."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Sequence, Tuple


@dataclass(frozen=True)
class CollinearPair:
    """Pair of features exceeding the absolute correlation threshold."""

    feature_a: str
    feature_b: str
    correlation: float


@dataclass
class CollinearityReport:
    """Diagnostic summary of correlated feature pairs and estimated VIF values."""

    high_pairs: List[CollinearPair] = field(default_factory=list)
    vif_scores: Dict[str, float] = field(default_factory=dict)
    flagged_features: List[str] = field(default_factory=list)


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Compute Pearson correlation coefficient between two equal-length vectors."""
    n = len(xs)
    if n < 3:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = sum((x - mx) ** 2 for x in xs)
    dy = sum((y - my) ** 2 for y in ys)
    denom = math.sqrt(dx * dy)
    if denom < 1e-12:
        return 0.0
    return max(-1.0, min(1.0, num / denom))


def _invert_matrix(matrix: List[List[float]]) -> List[List[float]] | None:
    """Invert a small square matrix using Gauss-Jordan elimination."""
    n = len(matrix)
    aug = [row[:] + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-10:
            return None
        aug[col], aug[pivot] = aug[pivot], aug[col]
        div = aug[col][col]
        aug[col] = [val / div for val in aug[col]]
        for row in range(n):
            if row == col:
                continue
            factor = aug[row][col]
            aug[row] = [aug[row][c] - factor * aug[col][c] for c in range(2 * n)]
    return [row[n:] for row in aug]


def check_collinearity(
    features: Mapping[str, Sequence[float]],
    corr_threshold: float = 0.85,
    vif_threshold: float = 10.0,
) -> CollinearityReport:
    """Detect highly correlated feature pairs and compute Variance Inflation Factors."""
    names = sorted(features)
    if len(names) < 2:
        return CollinearityReport()

    lengths = {len(features[n]) for n in names}
    if len(lengths) != 1:
        raise ValueError("All feature columns must have identical length")

    corr_matrix: List[List[float]] = []
    high_pairs: List[CollinearPair] = []

    for i, name_a in enumerate(names):
        row: List[float] = []
        for j, name_b in enumerate(names):
            r = 1.0 if i == j else _pearson(features[name_a], features[name_b])
            row.append(r)
            if j > i and abs(r) >= corr_threshold:
                high_pairs.append(CollinearPair(name_a, name_b, round(r, 4)))
        corr_matrix.append(row)

    high_pairs.sort(key=lambda pair: abs(pair.correlation), reverse=True)

    inv = _invert_matrix(corr_matrix)
    vif_scores: Dict[str, float] = {}
    flagged: List[str] = []

    if inv is not None:
        for idx, name in enumerate(names):
            vif = max(1.0, inv[idx][idx])
            vif_scores[name] = round(vif, 4)
            if vif >= vif_threshold:
                flagged.append(name)
    else:
        for idx, name in enumerate(names):
            max_r = max((abs(corr_matrix[idx][j]) for j in range(len(names)) if j != idx), default=0.0)
            vif = float("inf") if max_r >= 0.9999 else 1.0 / (1.0 - max_r * max_r)
            vif_scores[name] = round(vif, 4) if math.isfinite(vif) else 9999.0
            if vif >= vif_threshold:
                flagged.append(name)

    return CollinearityReport(high_pairs=high_pairs, vif_scores=vif_scores, flagged_features=flagged)
