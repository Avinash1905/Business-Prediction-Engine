"""Difference-in-Differences (DiD) and two-model (T-learner) uplift estimators."""

from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import NormalDist
from typing import Dict, List, Sequence, Tuple


_STD_NORM = NormalDist(0.0, 1.0)


@dataclass(frozen=True)
class DiDResult:
    """Difference-in-Differences ATT estimate with asymptotic inference."""

    control_pre_mean: float
    control_post_mean: float
    treated_pre_mean: float
    treated_post_mean: float
    control_diff: float
    treated_diff: float
    att_estimate: float
    std_error: float
    z_stat: float
    p_value: float
    ci_low: float
    ci_high: float
    significant: bool


@dataclass(frozen=True)
class UpliftDecile:
    """Uplift gain summary for one ranked targeting bucket."""

    bucket: int
    count: int
    treated_count: int
    control_count: int
    mean_predicted_uplift: float
    observed_uplift: float


@dataclass(frozen=True)
class TwoModelUpliftModel:
    """T-learner uplift estimator backed by two L2-regularized linear models."""

    treated_weights: List[float]
    treated_intercept: float
    control_weights: List[float]
    control_intercept: float

    def predict_treated(self, x: Sequence[float]) -> float:
        return self.treated_intercept + sum(w * xi for w, xi in zip(self.treated_weights, x))

    def predict_control(self, x: Sequence[float]) -> float:
        return self.control_intercept + sum(w * xi for w, xi in zip(self.control_weights, x))

    def predict_uplift(self, x: Sequence[float]) -> float:
        """Predict Conditional Average Treatment Effect (CATE) ``E[Y1 - Y0 | X]``."""
        return self.predict_treated(x) - self.predict_control(x)

    def predict_batch(self, xs: Sequence[Sequence[float]]) -> List[float]:
        return [self.predict_uplift(x) for x in xs]


def _mean_var(values: Sequence[float]) -> Tuple[float, float]:
    n = len(values)
    if n < 1:
        raise ValueError("each DiD cell must contain at least one observation")
    mean = sum(values) / n
    if n == 1:
        return mean, 0.0
    var = sum((x - mean) ** 2 for x in values) / (n - 1)
    return mean, var


def estimate_diff_in_diff(
    control_pre: Sequence[float],
    control_post: Sequence[float],
    treated_pre: Sequence[float],
    treated_post: Sequence[float],
    alpha: float = 0.05,
) -> DiDResult:
    """Compute the 2x2 Difference-in-Differences ATT estimate and Wald CI."""
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")

    c_pre_m, c_pre_v = _mean_var(control_pre)
    c_post_m, c_post_v = _mean_var(control_post)
    t_pre_m, t_pre_v = _mean_var(treated_pre)
    t_post_m, t_post_v = _mean_var(treated_post)

    c_diff = c_post_m - c_pre_m
    t_diff = t_post_m - t_pre_m
    att = t_diff - c_diff

    se = math.sqrt(
        c_pre_v / len(control_pre)
        + c_post_v / len(control_post)
        + t_pre_v / len(treated_pre)
        + t_post_v / len(treated_post)
    )
    z_stat = (att / se) if se > 0.0 else 0.0
    p_val = 2.0 * (1.0 - _STD_NORM.cdf(abs(z_stat)))
    z_ci = _STD_NORM.inv_cdf(1.0 - alpha / 2.0)

    return DiDResult(
        control_pre_mean=c_pre_m,
        control_post_mean=c_post_m,
        treated_pre_mean=t_pre_m,
        treated_post_mean=t_post_m,
        control_diff=c_diff,
        treated_diff=t_diff,
        att_estimate=att,
        std_error=se,
        z_stat=z_stat,
        p_value=max(0.0, min(1.0, p_val)),
        ci_low=att - z_ci * se,
        ci_high=att + z_ci * se,
        significant=p_val < alpha,
    )


def check_parallel_trends(
    control_pre_series: Sequence[float],
    treated_pre_series: Sequence[float],
) -> Dict[str, float]:
    """Compare pre-treatment linear trend slopes for control vs. treated series."""
    if len(control_pre_series) != len(treated_pre_series) or len(control_pre_series) < 2:
        raise ValueError("pre-treatment series must have equal length >= 2")
    n = len(control_pre_series)
    t_mean = (n - 1) / 2.0
    s_tt = sum((t - t_mean) ** 2 for t in range(n))
    c_mean = sum(control_pre_series) / n
    tr_mean = sum(treated_pre_series) / n
    c_slope = sum((t - t_mean) * (y - c_mean) for t, y in enumerate(control_pre_series)) / s_tt
    tr_slope = sum((t - t_mean) * (y - tr_mean) for t, y in enumerate(treated_pre_series)) / s_tt
    return {
        "control_slope": c_slope,
        "treated_slope": tr_slope,
        "slope_difference": tr_slope - c_slope,
    }


def _solve_linear_system(a: List[List[float]], b: List[float]) -> List[float]:
    """Gaussian elimination with partial pivoting for small dense systems."""
    n = len(b)
    mat = [row[:] + [rhs] for row, rhs in zip(a, b)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(mat[r][col]))
        mat[col], mat[pivot] = mat[pivot], mat[col]
        diag = mat[col][col]
        if abs(diag) <= 1e-12:
            diag = 1e-12
        for j in range(col, n + 1):
            mat[col][j] /= diag
        for r in range(n):
            if r == col:
                continue
            factor = mat[r][col]
            for j in range(col, n + 1):
                mat[r][j] -= factor * mat[col][j]
    return [mat[i][n] for i in range(n)]


def _fit_ridge(
    xs: Sequence[Sequence[float]],
    ys: Sequence[float],
    l2_reg: float = 1.0,
) -> Tuple[List[float], float]:
    """Fit centered OLS with L2 penalty on weights (intercept unpenalized)."""
    n = len(xs)
    if n == 0:
        raise ValueError("cannot fit ridge model on empty data")
    d = len(xs[0])
    x_means = [sum(row[j] for row in xs) / n for j in range(d)]
    y_mean = sum(ys) / n

    xtx = [[0.0] * d for _ in range(d)]
    xty = [0.0] * d
    for row, y in zip(xs, ys):
        yc = y - y_mean
        xc = [row[j] - x_means[j] for j in range(d)]
        for i in range(d):
            xty[i] += xc[i] * yc
            for j in range(d):
                xtx[i][j] += xc[i] * xc[j]

    for i in range(d):
        xtx[i][i] += l2_reg

    weights = _solve_linear_system(xtx, xty)
    intercept = y_mean - sum(w * xm for w, xm in zip(weights, x_means))
    return weights, intercept


def fit_two_model_uplift(
    features: Sequence[Sequence[float]],
    treatments: Sequence[int],
    outcomes: Sequence[float],
    l2_reg: float = 1.0,
) -> TwoModelUpliftModel:
    """Fit a T-learner uplift model separating treated (T=1) and control (T=0) arms."""
    if not (len(features) == len(treatments) == len(outcomes)) or not features:
        raise ValueError("features, treatments, and outcomes must be non-empty and aligned")

    t_x = [x for x, t in zip(features, treatments) if t == 1]
    t_y = [y for y, t in zip(outcomes, treatments) if t == 1]
    c_x = [x for x, t in zip(features, treatments) if t == 0]
    c_y = [y for y, t in zip(outcomes, treatments) if t == 0]
    if not t_x or not c_x:
        raise ValueError("both treated (1) and control (0) groups must be non-empty")

    tw, ti = _fit_ridge(t_x, t_y, l2_reg=l2_reg)
    cw, ci = _fit_ridge(c_x, c_y, l2_reg=l2_reg)
    return TwoModelUpliftModel(
        treated_weights=tw,
        treated_intercept=ti,
        control_weights=cw,
        control_intercept=ci,
    )


def evaluate_uplift_deciles(
    predicted_uplift: Sequence[float],
    treatments: Sequence[int],
    outcomes: Sequence[float],
    buckets: int = 5,
) -> List[UpliftDecile]:
    """Bucket scored population from highest to lowest predicted uplift and measure lift."""
    n = len(predicted_uplift)
    if not (n == len(treatments) == len(outcomes)) or n == 0:
        raise ValueError("inputs must be non-empty and aligned")
    buckets = max(1, min(buckets, n))
    ranked = sorted(
        zip(predicted_uplift, treatments, outcomes),
        key=lambda item: item[0],
        reverse=True,
    )

    results: List[UpliftDecile] = []
    for b in range(buckets):
        start = (n * b) // buckets
        end = (n * (b + 1)) // buckets
        chunk = ranked[start:end]
        t_vals = [y for _, t, y in chunk if t == 1]
        c_vals = [y for _, t, y in chunk if t == 0]
        obs_lift = (
            (sum(t_vals) / len(t_vals)) - (sum(c_vals) / len(c_vals))
            if t_vals and c_vals
            else 0.0
        )
        results.append(
            UpliftDecile(
                bucket=b + 1,
                count=len(chunk),
                treated_count=len(t_vals),
                control_count=len(c_vals),
                mean_predicted_uplift=sum(p for p, _, _ in chunk) / len(chunk),
                observed_uplift=obs_lift,
            )
        )
    return results
