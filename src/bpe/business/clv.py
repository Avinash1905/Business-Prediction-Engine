"""Cohort DCF and probabilistic customer lifetime value (CLV) estimators."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Sequence


@dataclass(frozen=True)
class CohortCLVPeriod:
    """Discounted cash-flow breakdown for a single period."""

    period: int
    retention_rate: float
    survival_probability: float
    expected_margin: float
    discounted_value: float
    cumulative_clv: float


@dataclass(frozen=True)
class CohortCLVResult:
    """Result of a finite-horizon cohort DCF CLV projection."""

    gross_clv: float
    net_clv: float
    acquisition_cost: float
    periods: List[CohortCLVPeriod]


@dataclass(frozen=True)
class BGNBDParams:
    """Parameters for a BG/NBD-style probabilistic customer activity model.

    ``r, alpha`` govern the Gamma transaction rate distribution.
    ``a, b`` govern the Beta dropout probability distribution after each purchase.
    """

    r: float
    alpha: float
    a: float
    b: float

    def __post_init__(self) -> None:
        if min(self.r, self.alpha, self.a, self.b) <= 0.0:
            raise ValueError("all BG/NBD parameters must be strictly positive")


@dataclass(frozen=True)
class GammaGammaParams:
    """Parameters for the Gamma-Gamma monetary value sub-model."""

    p: float
    q: float
    v: float

    def __post_init__(self) -> None:
        if min(self.p, self.q, self.v) <= 0.0:
            raise ValueError("all Gamma-Gamma parameters must be strictly positive")
        if self.q <= 1.0:
            raise ValueError("q must exceed 1.0 for finite expected monetary value")


@dataclass(frozen=True)
class ProbabilisticCLVEstimate:
    """Individual customer probabilistic CLV estimate."""

    customer_id: str
    probability_alive: float
    expected_purchases: float
    expected_order_value: float
    discounted_clv: float


def steady_state_clv(
    margin_per_period: float,
    retention_rate: float,
    discount_rate: float,
    acquisition_cost: float = 0.0,
) -> float:
    """Compute infinite-horizon contractual CLV.

    Formula: ``M * r / (1 + d - r) - CAC`` (beginning-of-period margin excluded;
    assumes cash flows arrive at the end of each retained period).
    """
    if not (0.0 <= retention_rate < 1.0):
        raise ValueError("retention_rate must be in [0, 1)")
    if discount_rate <= -1.0:
        raise ValueError("discount_rate must be > -1")
    denom = 1.0 + discount_rate - retention_rate
    if denom <= 0.0:
        raise ValueError("1 + discount_rate - retention_rate must be positive")
    return margin_per_period * (retention_rate / denom) - acquisition_cost


def project_cohort_dcf_clv(
    margins_by_period: Sequence[float],
    retention_rates_by_period: Sequence[float],
    discount_rate: float,
    acquisition_cost: float = 0.0,
    include_period_zero_margin: bool = True,
) -> CohortCLVResult:
    """Compute finite-horizon cohort DCF CLV with time-varying margins and retention."""
    if not margins_by_period:
        raise ValueError("margins_by_period must not be empty")
    if len(margins_by_period) != len(retention_rates_by_period):
        raise ValueError("margins_by_period and retention_rates_by_period must have equal length")
    if discount_rate <= -1.0:
        raise ValueError("discount_rate must be > -1")

    periods: List[CohortCLVPeriod] = []
    survival = 1.0
    cumulative = 0.0

    for idx, (margin, ret) in enumerate(zip(margins_by_period, retention_rates_by_period)):
        if not (0.0 <= ret <= 1.0):
            raise ValueError("retention rates must lie in [0, 1]")
        if idx == 0 and include_period_zero_margin:
            survival = 1.0
        else:
            survival *= ret
        expected_margin = survival * margin
        discount_factor = (1.0 + discount_rate) ** idx
        pv = expected_margin / discount_factor
        cumulative += pv
        periods.append(
            CohortCLVPeriod(
                period=idx,
                retention_rate=ret,
                survival_probability=survival,
                expected_margin=expected_margin,
                discounted_value=pv,
                cumulative_clv=cumulative,
            )
        )

    return CohortCLVResult(
        gross_clv=cumulative,
        net_clv=cumulative - acquisition_cost,
        acquisition_cost=acquisition_cost,
        periods=periods,
    )


def _hyp2f1_series(a: float, b: float, c: float, z: float, max_terms: int = 200) -> float:
    """Evaluate Gauss hypergeometric 2F1(a, b; c; z) for |z| < 1 via power series."""
    if abs(z) >= 1.0:
        # Pfaff transformation for real z < -1: (1-z)^(-a) * 2F1(a, c-b; c; z/(z-1))
        if z < -1.0:
            transformed = z / (z - 1.0)
            return ((1.0 - z) ** (-a)) * _hyp2f1_series(a, c - b, c, transformed, max_terms=max_terms)
        z = max(-0.999999, min(0.999999, z))

    total = 1.0
    term = 1.0
    for n in range(max_terms):
        term *= ((a + n) * (b + n) / ((c + n) * (n + 1))) * z
        total += term
        if abs(term) <= 1e-12 * max(1.0, abs(total)):
            break
    return total


def probability_alive_bgnbd(
    frequency: int,
    recency: float,
    total_age: float,
    params: BGNBDParams,
) -> float:
    """Compute BG/NBD probability that a customer is still active at ``total_age``."""
    if frequency < 0 or recency < 0.0 or total_age < recency:
        raise ValueError("require frequency >= 0 and 0 <= recency <= total_age")
    if frequency == 0:
        return 1.0

    r, alpha, a, b = params.r, params.alpha, params.a, params.b
    ratio = (alpha + total_age) / (alpha + recency)
    log_term = (r + frequency) * math.log(ratio)
    coeff = a / (b + frequency - 1.0)
    if log_term > 700.0:
        return 0.0
    denom = 1.0 + coeff * math.exp(log_term)
    return 1.0 / denom


def expected_purchases_bgnbd(
    horizon: float,
    frequency: int,
    recency: float,
    total_age: float,
    params: BGNBDParams,
) -> float:
    """Compute expected future purchases over ``horizon`` under BG/NBD (Fader et al., 2005)."""
    if horizon <= 0.0:
        return 0.0
    if frequency < 0 or recency < 0.0 or total_age < recency:
        raise ValueError("require frequency >= 0 and 0 <= recency <= total_age")

    r, alpha, a, b = params.r, params.alpha, params.a, params.b
    x = float(frequency)
    z = horizon / (alpha + total_age + horizon)

    hyp = _hyp2f1_series(r + x, b + x, a + b + x - 1.0, z)
    numerator = (a + b + x - 1.0) / (a - 1.0) if abs(a - 1.0) > 1e-6 else None

    if numerator is None:
        # Smooth fallback using conditional transaction rate * alive prob
        rate = (r + x) / (alpha + total_age)
        p_alive = probability_alive_bgnbd(frequency, recency, total_age, params)
        dropout_prob = a / (a + b + x)
        expected_active_horizon = (1.0 - math.exp(-dropout_prob * rate * horizon)) / max(1e-9, dropout_prob * rate)
        return p_alive * rate * expected_active_horizon

    base = (alpha + total_age) / (alpha + total_age + horizon)
    bracket = 1.0 - (base ** (r + x)) * hyp
    delta = 1.0 if x > 0 else 0.0
    if x == 0:
        denom = 1.0
    else:
        ratio = (alpha + total_age) / (alpha + recency)
        log_term = (r + x) * math.log(ratio)
        if log_term > 700.0:
            return 0.0
        denom = 1.0 + delta * (a / (b + x - 1.0)) * math.exp(log_term)
    return max(0.0, (numerator * bracket) / denom)


def expected_monetary_value_gg(
    frequency: int,
    mean_order_value: float,
    params: GammaGammaParams,
) -> float:
    """Compute Gamma-Gamma posterior expected monetary value per transaction."""
    if frequency < 0 or mean_order_value < 0.0:
        raise ValueError("frequency and mean_order_value must be non-negative")
    p, q, v = params.p, params.q, params.v
    prior_mean = (p * v) / (q - 1.0)
    if frequency == 0:
        return prior_mean
    weight = (p * frequency) / (p * frequency + q - 1.0)
    return (1.0 - weight) * prior_mean + weight * mean_order_value


def estimate_probabilistic_clv(
    customer_id: str,
    frequency: int,
    recency: float,
    total_age: float,
    mean_order_value: float,
    bgnbd: BGNBDParams,
    gamma_gamma: GammaGammaParams,
    horizon_periods: int = 12,
    annual_discount_rate: float = 0.10,
    periods_per_year: float = 12.0,
    gross_margin: float = 1.0,
) -> ProbabilisticCLVEstimate:
    """Estimate discounted probabilistic CLV over ``horizon_periods``."""
    if horizon_periods <= 0:
        raise ValueError("horizon_periods must be positive")
    if not (0.0 <= gross_margin <= 1.0):
        raise ValueError("gross_margin must be in [0, 1]")

    p_alive = probability_alive_bgnbd(frequency, recency, total_age, bgnbd)
    exp_value = expected_monetary_value_gg(frequency, mean_order_value, gamma_gamma)
    period_rate = (1.0 + annual_discount_rate) ** (1.0 / periods_per_year) - 1.0

    total_purchases = 0.0
    discounted_clv = 0.0
    prev_cum = 0.0
    for step in range(1, horizon_periods + 1):
        cum = expected_purchases_bgnbd(float(step), frequency, recency, total_age, bgnbd)
        incremental = max(0.0, cum - prev_cum)
        prev_cum = cum
        total_purchases += incremental
        discounted_clv += (incremental * exp_value * gross_margin) / ((1.0 + period_rate) ** step)

    return ProbabilisticCLVEstimate(
        customer_id=customer_id,
        probability_alive=p_alive,
        expected_purchases=total_purchases,
        expected_order_value=exp_value,
        discounted_clv=discounted_clv,
    )


def summarize_clv_portfolio(estimates: Sequence[ProbabilisticCLVEstimate]) -> Dict[str, float]:
    """Return aggregate portfolio metrics for a list of CLV estimates."""
    if not estimates:
        return {"count": 0.0, "total_clv": 0.0, "mean_clv": 0.0, "mean_p_alive": 0.0}
    total = sum(est.discounted_clv for est in estimates)
    avg_alive = sum(est.probability_alive for est in estimates) / len(estimates)
    return {
        "count": float(len(estimates)),
        "total_clv": total,
        "mean_clv": total / len(estimates),
        "mean_p_alive": avg_alive,
    }
