"""Customer churn propensity scoring and survival hazard modeling."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple


@dataclass(frozen=True)
class SurvivalObservation:
    """Single customer tenure observation for survival analysis.

    Attributes:
        tenure: Observed duration (e.g., months) until event or censoring.
        churned: True if the customer churned at ``tenure``, False if right-censored.
    """

    tenure: float
    churned: bool

    def __post_init__(self) -> None:
        if self.tenure < 0.0:
            raise ValueError("tenure must be non-negative")


@dataclass(frozen=True)
class HazardPoint:
    """Estimated survival, hazard, and cumulative hazard at a time point."""

    time: float
    at_risk: int
    events: int
    censored: int
    survival: float
    hazard: float
    cumulative_hazard: float
    std_error: float


@dataclass(frozen=True)
class ChurnModelConfig:
    """Linear-logistic churn scoring weights and risk thresholds."""

    intercept: float = -1.6
    weights: Mapping[str, float] = field(
        default_factory=lambda: {
            "days_since_login": 0.045,
            "support_tickets_30d": 0.35,
            "usage_drop_pct": 0.03,
            "tenure_months": -0.08,
            "nps_score": -0.04,
            "failed_payments_90d": 0.75,
        }
    )
    high_risk_threshold: float = 0.65
    medium_risk_threshold: float = 0.35

    def __post_init__(self) -> None:
        if not (0.0 < self.medium_risk_threshold < self.high_risk_threshold < 1.0):
            raise ValueError("thresholds must satisfy 0 < medium < high < 1")


@dataclass(frozen=True)
class ChurnPrediction:
    """Customer-level churn probability, tier, and expected remaining lifetime."""

    customer_id: str
    log_odds: float
    churn_probability: float
    risk_tier: str
    expected_lifetime_periods: float
    feature_contributions: Dict[str, float]


def _sigmoid(x: float) -> float:
    """Numerically stable logistic sigmoid."""
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def compute_kaplan_meier(observations: Sequence[SurvivalObservation]) -> List[HazardPoint]:
    """Compute the Kaplan-Meier survival curve with Greenwood standard errors.

    Returns one :class:`HazardPoint` per distinct observed event/censor time,
    sorted in ascending order.
    """
    if not observations:
        return []

    buckets: Dict[float, List[int]] = {}
    for obs in observations:
        entry = buckets.setdefault(obs.tenure, [0, 0])
        if obs.churned:
            entry[0] += 1
        else:
            entry[1] += 1

    at_risk = len(observations)
    survival = 1.0
    cum_hazard = 0.0
    greenwood_sum = 0.0
    curve: List[HazardPoint] = []

    for time_pt in sorted(buckets.keys()):
        events, censored = buckets[time_pt]
        if at_risk <= 0:
            break
        hazard = events / at_risk
        if events > 0:
            survival *= 1.0 - hazard
            cum_hazard += hazard
            denom = at_risk * (at_risk - events)
            if denom > 0:
                greenwood_sum += events / denom
        std_err = survival * math.sqrt(max(0.0, greenwood_sum))
        curve.append(
            HazardPoint(
                time=time_pt,
                at_risk=at_risk,
                events=events,
                censored=censored,
                survival=survival,
                hazard=hazard,
                cumulative_hazard=cum_hazard,
                std_error=std_err,
            )
        )
        at_risk -= events + censored

    return curve


def median_survival_time(curve: Sequence[HazardPoint]) -> float | None:
    """Return the first time where estimated survival drops to or below 0.5."""
    for point in curve:
        if point.survival <= 0.5:
            return point.time
    return None


@dataclass(frozen=True)
class WeibullHazardModel:
    """Parametric Weibull survival and hazard model.

    Survival function: ``S(t) = exp(-(t / scale) ** shape)``.
    ``shape < 1`` models decreasing hazard (early churn); ``shape > 1`` models
    increasing hazard (wear-out); ``shape == 1`` reduces to exponential.
    """

    shape: float
    scale: float

    def __post_init__(self) -> None:
        if self.shape <= 0.0 or self.scale <= 0.0:
            raise ValueError("shape and scale must be strictly positive")

    def survival(self, t: float) -> float:
        """Return survival probability S(t)."""
        if t < 0.0:
            raise ValueError("t must be non-negative")
        return math.exp(-((t / self.scale) ** self.shape))

    def hazard(self, t: float) -> float:
        """Return instantaneous hazard rate h(t)."""
        if t < 0.0:
            raise ValueError("t must be non-negative")
        if t == 0.0:
            if self.shape < 1.0:
                return math.inf
            if self.shape == 1.0:
                return 1.0 / self.scale
            return 0.0
        return (self.shape / self.scale) * ((t / self.scale) ** (self.shape - 1.0))

    def cumulative_hazard(self, t: float) -> float:
        """Return cumulative hazard H(t) = (t / scale) ** shape."""
        if t < 0.0:
            raise ValueError("t must be non-negative")
        return (t / self.scale) ** self.shape

    def interval_churn_probability(self, start: float, end: float) -> float:
        """Return conditional probability of churning in (start, end] given survival to start."""
        if start < 0.0 or end < start:
            raise ValueError("require 0 <= start <= end")
        s_start = self.survival(start)
        if s_start == 0.0:
            return 1.0
        return max(0.0, min(1.0, 1.0 - self.survival(end) / s_start))

    def expected_lifetime(self) -> float:
        """Return E[T] = scale * Gamma(1 + 1 / shape)."""
        return self.scale * math.gamma(1.0 + 1.0 / self.shape)


def fit_weibull_from_km(curve: Sequence[HazardPoint]) -> WeibullHazardModel:
    """Fit a Weibull model via log-log OLS on a Kaplan-Meier survival curve.

    Uses points where ``t > 0`` and ``0 < S(t) < 1`` because
    ``ln(-ln(S(t))) = shape * ln(t) - shape * ln(scale)``.
    """
    xs: List[float] = []
    ys: List[float] = []
    for pt in curve:
        if pt.time > 0.0 and 0.0 < pt.survival < 1.0:
            xs.append(math.log(pt.time))
            ys.append(math.log(-math.log(pt.survival)))

    if len(xs) < 2:
        raise ValueError("at least two interior survival points are required to fit Weibull")

    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    sxx = sum((x - x_mean) ** 2 for x in xs)
    if sxx <= 1e-12:
        raise ValueError("insufficient time spread to fit Weibull model")
    sxy = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    shape = max(1e-3, sxy / sxx)
    intercept = y_mean - shape * x_mean
    scale = math.exp(-intercept / shape)
    return WeibullHazardModel(shape=shape, scale=scale)


def expected_remaining_lifetime(per_period_churn_prob: float, max_periods: int = 120) -> float:
    """Compute truncated expected remaining lifetime under constant discrete hazard."""
    if not (0.0 <= per_period_churn_prob <= 1.0):
        raise ValueError("per_period_churn_prob must be in [0, 1]")
    if max_periods <= 0:
        raise ValueError("max_periods must be positive")
    if per_period_churn_prob == 0.0:
        return float(max_periods)
    if per_period_churn_prob == 1.0:
        return 0.0
    retention = 1.0 - per_period_churn_prob
    return retention * (1.0 - retention**max_periods) / per_period_churn_prob


def score_customer_churn(
    customer_id: str,
    features: Mapping[str, float],
    config: ChurnModelConfig | None = None,
    max_lifetime_periods: int = 60,
) -> ChurnPrediction:
    """Score a single customer using a logistic churn model."""
    cfg = config or ChurnModelConfig()
    log_odds = cfg.intercept
    contributions: Dict[str, float] = {}
    for name, weight in cfg.weights.items():
        value = float(features.get(name, 0.0))
        contrib = weight * value
        contributions[name] = contrib
        log_odds += contrib

    prob = _sigmoid(log_odds)
    if prob >= cfg.high_risk_threshold:
        tier = "high"
    elif prob >= cfg.medium_risk_threshold:
        tier = "medium"
    else:
        tier = "low"

    erl = expected_remaining_lifetime(prob, max_periods=max_lifetime_periods)
    return ChurnPrediction(
        customer_id=customer_id,
        log_odds=log_odds,
        churn_probability=prob,
        risk_tier=tier,
        expected_lifetime_periods=erl,
        feature_contributions=contributions,
    )


def score_customer_batch(
    customers: Iterable[Tuple[str, Mapping[str, float]]],
    config: ChurnModelConfig | None = None,
) -> List[ChurnPrediction]:
    """Score an iterable of ``(customer_id, features)`` tuples sorted by descending risk."""
    cfg = config or ChurnModelConfig()
    results = [score_customer_churn(cid, feats, config=cfg) for cid, feats in customers]
    results.sort(key=lambda pred: pred.churn_probability, reverse=True)
    return results
