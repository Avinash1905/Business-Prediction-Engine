"""Model-agnostic permutation importance, surrogate LIME, and Shapley values."""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from statistics import mean, pstdev
from typing import Callable, Dict, List, Optional, Sequence

PredictFn = Callable[[Sequence[Sequence[float]]], Sequence[float]]
MetricFn = Callable[[Sequence[float], Sequence[float]], float]


@dataclass(frozen=True)
class FeatureImportance:
    """Global permutation importance summary for a single feature."""

    feature: str
    mean_importance: float
    std_importance: float
    raw_scores: List[float]

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def permutation_importance(
    predict_fn: PredictFn,
    X: Sequence[Sequence[float]],
    y: Sequence[float],
    metric_fn: MetricFn,
    feature_names: Optional[Sequence[str]] = None,
    n_repeats: int = 5,
    higher_is_better: bool = True,
    seed: int = 42,
) -> List[FeatureImportance]:
    """Compute global permutation importance by measuring metric degradation."""
    if not X:
        raise ValueError("X must not be empty.")
    n_rows = len(X)
    n_cols = len(X[0])
    if len(y) != n_rows:
        raise ValueError("y length must match number of rows in X.")
    if n_repeats < 1:
        raise ValueError("n_repeats must be >= 1.")

    names = list(feature_names) if feature_names is not None else [f"f{i}" for i in range(n_cols)]
    if len(names) != n_cols:
        raise ValueError("feature_names length must match number of columns in X.")

    rng = random.Random(seed)
    base_preds = predict_fn(X)
    base_score = float(metric_fn(y, base_preds))
    rows_copy = [list(row) for row in X]

    results: List[FeatureImportance] = []
    for col in range(n_cols):
        original_col = [rows_copy[r][col] for r in range(n_rows)]
        deltas: List[float] = []
        for _ in range(n_repeats):
            permuted = list(original_col)
            rng.shuffle(permuted)
            for r in range(n_rows):
                rows_copy[r][col] = permuted[r]
            perm_score = float(metric_fn(y, predict_fn(rows_copy)))
            delta = (base_score - perm_score) if higher_is_better else (perm_score - base_score)
            deltas.append(delta)
        for r in range(n_rows):
            rows_copy[r][col] = original_col[r]
        results.append(
            FeatureImportance(
                feature=names[col],
                mean_importance=mean(deltas),
                std_importance=pstdev(deltas) if len(deltas) > 1 else 0.0,
                raw_scores=deltas,
            )
        )

    results.sort(key=lambda item: item.mean_importance, reverse=True)
    return results


def _solve_linear_system(a: List[List[float]], b: List[float]) -> List[float]:
    """Solve Ax = b using Gaussian elimination with partial pivoting."""
    n = len(b)
    mat = [list(row) + [b[i]] for i, row in enumerate(a)]

    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(mat[r][col]))
        if abs(mat[pivot][col]) < 1e-12:
            raise ValueError("Singular matrix encountered in local surrogate solve.")
        mat[col], mat[pivot] = mat[pivot], mat[col]

        div = mat[col][col]
        for j in range(col, n + 1):
            mat[col][j] /= div
        for row in range(n):
            if row == col:
                continue
            factor = mat[row][col]
            for j in range(col, n + 1):
                mat[row][j] -= factor * mat[col][j]

    return [mat[i][n] for i in range(n)]


@dataclass(frozen=True)
class LocalAttribution:
    """Local feature contribution explanation for a single instance."""

    instance_prediction: float
    base_value: float
    attributions: Dict[str, float]
    method: str
    surrogate_r2: Optional[float] = None

    def top_features(self, k: int = 5) -> List[tuple[str, float]]:
        return sorted(
            self.attributions.items(), key=lambda item: abs(item[1]), reverse=True
        )[:k]


def local_surrogate_attribution(
    predict_fn: PredictFn,
    instance: Sequence[float],
    background: Sequence[Sequence[float]],
    feature_names: Optional[Sequence[str]] = None,
    n_samples: int = 200,
    kernel_width: Optional[float] = None,
    ridge_alpha: float = 1e-2,
    seed: int = 42,
) -> LocalAttribution:
    """Fit a LIME-style distance-weighted ridge linear surrogate around an instance."""
    if not background:
        raise ValueError("background dataset must not be empty.")
    n_cols = len(instance)
    names = list(feature_names) if feature_names is not None else [f"f{i}" for i in range(n_cols)]
    if len(names) != n_cols:
        raise ValueError("feature_names length must match instance length.")

    rng = random.Random(seed)
    x0 = [float(v) for v in instance]
    stds = []
    for c in range(n_cols):
        col_vals = [float(row[c]) for row in background]
        m = sum(col_vals) / len(col_vals)
        var = sum((v - m) ** 2 for v in col_vals) / len(col_vals)
        stds.append(math.sqrt(var) if var > 1e-12 else 1.0)

    kw = kernel_width if kernel_width is not None else max(0.75 * math.sqrt(n_cols), 1.0)
    perturbed: List[List[float]] = [list(x0)]
    deltas: List[List[float]] = [[0.0] * n_cols]
    weights: List[float] = [1.0]

    for _ in range(n_samples):
        noise = [rng.gauss(0.0, 0.5) for _ in range(n_cols)]
        sample = [x0[c] + noise[c] * stds[c] for c in range(n_cols)]
        dist_sq = sum(z * z for z in noise)
        w = math.exp(-dist_sq / (kw * kw))
        perturbed.append(sample)
        deltas.append([sample[c] - x0[c] for c in range(n_cols)])
        weights.append(w)

    preds = [float(p) for p in predict_fn(perturbed)]
    y0 = preds[0]

    # Build weighted normal equations for [intercept, beta_1..beta_p].
    dim = n_cols + 1
    xtx = [[0.0] * dim for _ in range(dim)]
    xty = [0.0] * dim
    for d, y, w in zip(deltas, preds, weights):
        row = [1.0] + d
        for i in range(dim):
            xty[i] += w * row[i] * y
            for j in range(dim):
                xtx[i][j] += w * row[i] * row[j]
    for i in range(1, dim):
        xtx[i][i] += ridge_alpha

    params = _solve_linear_system(xtx, xty)
    intercept, betas = params[0], params[1:]

    # Weighted R^2 of local linear surrogate.
    w_sum = sum(weights)
    y_mean = sum(w * y for w, y in zip(weights, preds)) / w_sum
    ss_res = sum(
        w * (y - (intercept + sum(b * d_i for b, d_i in zip(betas, d)))) ** 2
        for w, y, d in zip(weights, preds, deltas)
    )
    ss_tot = sum(w * (y - y_mean) ** 2 for w, y in zip(weights, preds))
    surr_r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 1.0

    # Express local attribution as beta_j * (x0_j - background_mean_j).
    attributions: Dict[str, float] = {}
    for c, name in enumerate(names):
        bg_mean = sum(float(row[c]) for row in background) / len(background)
        attributions[name] = betas[c] * (x0[c] - bg_mean)

    return LocalAttribution(
        instance_prediction=y0,
        base_value=intercept,
        attributions=attributions,
        method="local_surrogate",
        surrogate_r2=surr_r2,
    )


def shapley_attribution(
    predict_fn: PredictFn,
    instance: Sequence[float],
    background: Sequence[Sequence[float]],
    feature_names: Optional[Sequence[str]] = None,
    n_permutations: int = 40,
    seed: int = 42,
) -> LocalAttribution:
    """Estimate local Shapley values via Monte Carlo coalition permutations."""
    if not background:
        raise ValueError("background dataset must not be empty.")
    n_cols = len(instance)
    names = list(feature_names) if feature_names is not None else [f"f{i}" for i in range(n_cols)]
    if len(names) != n_cols:
        raise ValueError("feature_names length must match instance length.")
    if n_permutations < 1:
        raise ValueError("n_permutations must be >= 1.")

    rng = random.Random(seed)
    x0 = [float(v) for v in instance]
    y0 = float(predict_fn([x0])[0])
    bg_preds = [float(p) for p in predict_fn(background)]
    base_val = sum(bg_preds) / len(bg_preds)

    totals = [0.0] * n_cols
    indices = list(range(n_cols))

    for _ in range(n_permutations):
        bg_row = [float(v) for v in rng.choice(background)]
        order = list(indices)
        rng.shuffle(order)

        batch: List[List[float]] = [list(bg_row)]
        curr = list(bg_row)
        for feat_idx in order:
            curr = list(curr)
            curr[feat_idx] = x0[feat_idx]
            batch.append(curr)

        preds = [float(p) for p in predict_fn(batch)]
        for step, feat_idx in enumerate(order):
            totals[feat_idx] += preds[step + 1] - preds[step]

    attributions = {
        names[i]: totals[i] / n_permutations for i in range(n_cols)
    }
    return LocalAttribution(
        instance_prediction=y0,
        base_value=base_val,
        attributions=attributions,
        method="shapley_mc",
        surrogate_r2=None,
    )
