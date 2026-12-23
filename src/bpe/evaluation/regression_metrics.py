"""Regression and time-series forecast error metrics using Python stdlib."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from statistics import median
from typing import Dict, List, Optional, Sequence, Tuple


def _validate_pair(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    sample_weight: Optional[Sequence[float]] = None,
) -> Tuple[List[float], List[float], List[float]]:
    if len(y_true) == 0:
        raise ValueError("Input sequences must not be empty.")
    if len(y_true) != len(y_pred):
        raise ValueError(
            f"Length mismatch: y_true has {len(y_true)} items, y_pred has {len(y_pred)}."
        )
    actuals = [float(v) for v in y_true]
    preds = [float(v) for v in y_pred]
    for idx, (yt, yp) in enumerate(zip(actuals, preds)):
        if not (math.isfinite(yt) and math.isfinite(yp)):
            raise ValueError(f"Non-finite value detected at index {idx}.")

    if sample_weight is None:
        weights = [1.0] * len(actuals)
    else:
        if len(sample_weight) != len(actuals):
            raise ValueError("sample_weight length must match y_true length.")
        weights = [float(w) for w in sample_weight]
        if any(not math.isfinite(w) or w < 0.0 for w in weights):
            raise ValueError("sample_weight values must be finite and non-negative.")
        if sum(weights) <= 0.0:
            raise ValueError("Sum of sample_weight must be strictly positive.")
    return actuals, preds, weights


def _weighted_mean(values: Sequence[float], weights: Sequence[float]) -> float:
    return sum(v * w for v, w in zip(values, weights)) / sum(weights)


def mean_absolute_error(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    sample_weight: Optional[Sequence[float]] = None,
) -> float:
    """Compute (optionally weighted) Mean Absolute Error (MAE)."""
    actuals, preds, weights = _validate_pair(y_true, y_pred, sample_weight)
    return _weighted_mean([abs(yt - yp) for yt, yp in zip(actuals, preds)], weights)


def mean_squared_error(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    sample_weight: Optional[Sequence[float]] = None,
) -> float:
    """Compute (optionally weighted) Mean Squared Error (MSE)."""
    actuals, preds, weights = _validate_pair(y_true, y_pred, sample_weight)
    return _weighted_mean([(yt - yp) ** 2 for yt, yp in zip(actuals, preds)], weights)


def root_mean_squared_error(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    sample_weight: Optional[Sequence[float]] = None,
) -> float:
    """Compute Root Mean Squared Error (RMSE)."""
    return math.sqrt(mean_squared_error(y_true, y_pred, sample_weight=sample_weight))


def median_absolute_error(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Compute Median Absolute Error (MedAE)."""
    actuals, preds, _ = _validate_pair(y_true, y_pred)
    return float(median(abs(yt - yp) for yt, yp in zip(actuals, preds)))


def mean_bias_error(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    sample_weight: Optional[Sequence[float]] = None,
) -> float:
    """Compute Mean Forecast Error / Bias (mean(y_pred - y_true))."""
    actuals, preds, weights = _validate_pair(y_true, y_pred, sample_weight)
    return _weighted_mean([yp - yt for yt, yp in zip(actuals, preds)], weights)


def mean_absolute_percentage_error(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    epsilon: float = 1e-12,
) -> float:
    """Compute Mean Absolute Percentage Error (MAPE) in fractional units."""
    if epsilon <= 0.0:
        raise ValueError("epsilon must be positive.")
    actuals, preds, _ = _validate_pair(y_true, y_pred)
    return sum(
        abs(yt - yp) / max(abs(yt), epsilon) for yt, yp in zip(actuals, preds)
    ) / len(actuals)


def symmetric_mape(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    epsilon: float = 1e-12,
) -> float:
    """Compute symmetric MAPE (sMAPE) bounded in [0, 2]."""
    if epsilon <= 0.0:
        raise ValueError("epsilon must be positive.")
    actuals, preds, _ = _validate_pair(y_true, y_pred)
    total = 0.0
    for yt, yp in zip(actuals, preds):
        denom = abs(yt) + abs(yp)
        total += 0.0 if denom < epsilon else (2.0 * abs(yt - yp) / denom)
    return total / len(actuals)


def weighted_absolute_percentage_error(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    epsilon: float = 1e-12,
) -> float:
    """Compute WAPE: sum(|y_true - y_pred|) / sum(|y_true|)."""
    actuals, preds, _ = _validate_pair(y_true, y_pred)
    denom = sum(abs(yt) for yt in actuals)
    if denom < epsilon:
        raise ValueError("Sum of absolute actual values is too close to zero for WAPE.")
    return sum(abs(yt - yp) for yt, yp in zip(actuals, preds)) / denom


def _naive_scale(
    y_train: Sequence[float],
    seasonality: int,
    squared: bool = False,
) -> float:
    if seasonality < 1:
        raise ValueError("seasonality must be >= 1.")
    if len(y_train) <= seasonality:
        raise ValueError(
            f"y_train length ({len(y_train)}) must exceed seasonality ({seasonality})."
        )
    diffs = [
        float(y_train[i]) - float(y_train[i - seasonality])
        for i in range(seasonality, len(y_train))
    ]
    if squared:
        scale = sum(d * d for d in diffs) / len(diffs)
    else:
        scale = sum(abs(d) for d in diffs) / len(diffs)
    if scale <= 0.0:
        raise ValueError("Naive seasonal baseline error is zero; cannot scale metric.")
    return scale


def mean_absolute_scaled_error(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    y_train: Sequence[float],
    seasonality: int = 1,
) -> float:
    """Compute Mean Absolute Scaled Error (MASE) against seasonal naive baseline."""
    mae = mean_absolute_error(y_true, y_pred)
    scale = _naive_scale(y_train, seasonality=seasonality, squared=False)
    return mae / scale


def root_mean_squared_scaled_error(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    y_train: Sequence[float],
    seasonality: int = 1,
) -> float:
    """Compute Root Mean Squared Scaled Error (RMSSE)."""
    mse = mean_squared_error(y_true, y_pred)
    scale = _naive_scale(y_train, seasonality=seasonality, squared=True)
    return math.sqrt(mse / scale)


def r2_score(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    sample_weight: Optional[Sequence[float]] = None,
) -> float:
    """Compute coefficient of determination (R^2)."""
    actuals, preds, weights = _validate_pair(y_true, y_pred, sample_weight)
    y_mean = _weighted_mean(actuals, weights)
    ss_res = sum(w * (yt - yp) ** 2 for yt, yp, w in zip(actuals, preds, weights))
    ss_tot = sum(w * (yt - y_mean) ** 2 for yt, w in zip(actuals, weights))
    if ss_tot == 0.0:
        return 1.0 if ss_res == 0.0 else 0.0
    return 1.0 - (ss_res / ss_tot)


def adjusted_r2_score(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    n_features: int,
) -> float:
    """Compute adjusted R^2 accounting for predictor count."""
    n = len(y_true)
    if n_features < 0:
        raise ValueError("n_features must be non-negative.")
    if n <= n_features + 1:
        raise ValueError("Sample size must exceed n_features + 1 for adjusted R^2.")
    r2 = r2_score(y_true, y_pred)
    return 1.0 - (1.0 - r2) * (n - 1) / (n - n_features - 1)


def pinball_loss(
    y_true: Sequence[float],
    y_pred_quantile: Sequence[float],
    quantile: float,
) -> float:
    """Compute pinball (quantile) loss for a target quantile in (0, 1)."""
    if not (0.0 < quantile < 1.0):
        raise ValueError("quantile must lie strictly between 0 and 1.")
    actuals, preds, _ = _validate_pair(y_true, y_pred_quantile)
    losses = []
    for yt, qp in zip(actuals, preds):
        diff = yt - qp
        losses.append(quantile * diff if diff >= 0.0 else (quantile - 1.0) * diff)
    return sum(losses) / len(losses)


def prediction_interval_coverage(
    y_true: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
) -> float:
    """Compute empirical prediction interval coverage probability (PICP)."""
    actuals, lo, _ = _validate_pair(y_true, lower)
    _, hi, _ = _validate_pair(y_true, upper)
    covered = 0
    for yt, l_val, u_val in zip(actuals, lo, hi):
        if l_val > u_val:
            raise ValueError("Interval lower bound cannot exceed upper bound.")
        if l_val <= yt <= u_val:
            covered += 1
    return covered / len(actuals)


def winkler_score(
    y_true: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
    alpha: float = 0.1,
) -> float:
    """Compute mean Winkler interval score for nominal (1 - alpha) intervals."""
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie strictly between 0 and 1.")
    actuals, lo, _ = _validate_pair(y_true, lower)
    _, hi, _ = _validate_pair(y_true, upper)
    total = 0.0
    penalty = 2.0 / alpha
    for yt, l_val, u_val in zip(actuals, lo, hi):
        if l_val > u_val:
            raise ValueError("Interval lower bound cannot exceed upper bound.")
        score = u_val - l_val
        if yt < l_val:
            score += penalty * (l_val - yt)
        elif yt > u_val:
            score += penalty * (yt - u_val)
        total += score
    return total / len(actuals)


@dataclass(frozen=True)
class RegressionReport:
    """Structured summary of core regression metrics."""

    n_samples: int
    mae: float
    mse: float
    rmse: float
    medae: float
    bias: float
    r2: float
    adjusted_r2: Optional[float]

    def to_dict(self) -> Dict[str, Optional[float]]:
        return asdict(self)


@dataclass(frozen=True)
class ForecastReport:
    """Structured summary of point and optional interval forecast metrics."""

    n_samples: int
    mae: float
    rmse: float
    bias: float
    mape: float
    smape: float
    wape: Optional[float]
    mase: Optional[float]
    rmsse: Optional[float]
    coverage: Optional[float]
    winkler: Optional[float]

    def to_dict(self) -> Dict[str, Optional[float]]:
        return asdict(self)


def evaluate_regression(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    n_features: Optional[int] = None,
) -> RegressionReport:
    """Evaluate a regression model across standard error and goodness-of-fit metrics."""
    mse = mean_squared_error(y_true, y_pred)
    adj_r2 = (
        adjusted_r2_score(y_true, y_pred, n_features)
        if n_features is not None and len(y_true) > n_features + 1
        else None
    )
    return RegressionReport(
        n_samples=len(y_true),
        mae=mean_absolute_error(y_true, y_pred),
        mse=mse,
        rmse=math.sqrt(mse),
        medae=median_absolute_error(y_true, y_pred),
        bias=mean_bias_error(y_true, y_pred),
        r2=r2_score(y_true, y_pred),
        adjusted_r2=adj_r2,
    )


def evaluate_forecast(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    y_train: Optional[Sequence[float]] = None,
    seasonality: int = 1,
    lower: Optional[Sequence[float]] = None,
    upper: Optional[Sequence[float]] = None,
    alpha: float = 0.1,
) -> ForecastReport:
    """Evaluate a time-series forecast across accuracy, scale-free, and interval metrics."""
    wape_val: Optional[float]
    try:
        wape_val = weighted_absolute_percentage_error(y_true, y_pred)
    except ValueError:
        wape_val = None

    mase_val: Optional[float] = None
    rmsse_val: Optional[float] = None
    if y_train is not None and len(y_train) > seasonality:
        try:
            mase_val = mean_absolute_scaled_error(
                y_true, y_pred, y_train, seasonality=seasonality
            )
            rmsse_val = root_mean_squared_scaled_error(
                y_true, y_pred, y_train, seasonality=seasonality
            )
        except ValueError:
            mase_val = None
            rmsse_val = None

    coverage_val: Optional[float] = None
    winkler_val: Optional[float] = None
    if lower is not None and upper is not None:
        coverage_val = prediction_interval_coverage(y_true, lower, upper)
        winkler_val = winkler_score(y_true, lower, upper, alpha=alpha)

    return ForecastReport(
        n_samples=len(y_true),
        mae=mean_absolute_error(y_true, y_pred),
        rmse=root_mean_squared_error(y_true, y_pred),
        bias=mean_bias_error(y_true, y_pred),
        mape=mean_absolute_percentage_error(y_true, y_pred),
        smape=symmetric_mape(y_true, y_pred),
        wape=wape_val,
        mase=mase_val,
        rmsse=rmsse_val,
        coverage=coverage_val,
        winkler=winkler_val,
    )
