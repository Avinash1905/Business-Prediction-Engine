"""Frequentist A/B test sample size, power, two-proportion z-test, and Welch t-test."""

from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import NormalDist
from typing import Sequence, Tuple


_STD_NORM = NormalDist(0.0, 1.0)


@dataclass(frozen=True)
class ABTestResult:
    """Hypothesis test summary for an A/B comparison."""

    test_type: str
    control_estimate: float
    treatment_estimate: float
    absolute_lift: float
    relative_lift: float | None
    statistic: float
    p_value: float
    alpha: float
    significant: bool
    ci_low: float
    ci_high: float
    degrees_of_freedom: float | None = None


def _critical_z(alpha: float, two_sided: bool) -> float:
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")
    return _STD_NORM.inv_cdf(1.0 - alpha / 2.0) if two_sided else _STD_NORM.inv_cdf(1.0 - alpha)


def sample_size_proportion(
    baseline_rate: float,
    mde_absolute: float,
    alpha: float = 0.05,
    power: float = 0.80,
    two_sided: bool = True,
) -> int:
    """Compute required sample size per variant for a two-proportion z-test."""
    if not (0.0 < baseline_rate < 1.0):
        raise ValueError("baseline_rate must be in (0, 1)")
    p2 = baseline_rate + mde_absolute
    if not (0.0 < p2 < 1.0) or mde_absolute == 0.0:
        raise ValueError("baseline_rate + mde_absolute must be in (0, 1) and mde != 0")
    if not (0.0 < power < 1.0):
        raise ValueError("power must be in (0, 1)")

    z_alpha = _critical_z(alpha, two_sided)
    z_beta = _STD_NORM.inv_cdf(power)
    p_bar = 0.5 * (baseline_rate + p2)
    term1 = z_alpha * math.sqrt(2.0 * p_bar * (1.0 - p_bar))
    term2 = z_beta * math.sqrt(baseline_rate * (1.0 - baseline_rate) + p2 * (1.0 - p2))
    n = ((term1 + term2) / mde_absolute) ** 2
    return int(math.ceil(n))


def sample_size_mean(
    std_dev: float,
    mde_absolute: float,
    alpha: float = 0.05,
    power: float = 0.80,
    two_sided: bool = True,
) -> int:
    """Compute required sample size per variant for a continuous-metric test."""
    if std_dev <= 0.0 or mde_absolute == 0.0:
        raise ValueError("std_dev must be > 0 and mde_absolute != 0")
    if not (0.0 < power < 1.0):
        raise ValueError("power must be in (0, 1)")

    z_alpha = _critical_z(alpha, two_sided)
    z_beta = _STD_NORM.inv_cdf(power)
    n = 2.0 * ((z_alpha + z_beta) * std_dev / mde_absolute) ** 2
    return int(math.ceil(n))


def power_two_proportion(
    p_control: float,
    p_treatment: float,
    n_control: int,
    n_treatment: int,
    alpha: float = 0.05,
    two_sided: bool = True,
) -> float:
    """Compute statistical power for a two-proportion z-test."""
    if min(n_control, n_treatment) <= 0:
        raise ValueError("sample sizes must be positive")
    se_alt = math.sqrt(
        p_control * (1.0 - p_control) / n_control
        + p_treatment * (1.0 - p_treatment) / n_treatment
    )
    if se_alt <= 0.0:
        return 1.0 if p_control != p_treatment else 0.0
    diff = p_treatment - p_control
    z_crit = _critical_z(alpha, two_sided)
    if two_sided:
        return (1.0 - _STD_NORM.cdf(z_crit - diff / se_alt)) + _STD_NORM.cdf(
            -z_crit - diff / se_alt
        )
    return 1.0 - _STD_NORM.cdf(z_crit - abs(diff) / se_alt)


def two_proportion_z_test(
    control_conversions: int,
    control_total: int,
    treatment_conversions: int,
    treatment_total: int,
    alpha: float = 0.05,
    two_sided: bool = True,
) -> ABTestResult:
    """Perform a pooled-variance two-proportion z-test with unpooled Wald CI."""
    if control_total <= 0 or treatment_total <= 0:
        raise ValueError("totals must be strictly positive")
    if not (0 <= control_conversions <= control_total):
        raise ValueError("control_conversions out of bounds")
    if not (0 <= treatment_conversions <= treatment_total):
        raise ValueError("treatment_conversions out of bounds")

    p1 = control_conversions / control_total
    p2 = treatment_conversions / treatment_total
    diff = p2 - p1
    rel_lift = (diff / p1) if p1 > 0.0 else None

    p_pool = (control_conversions + treatment_conversions) / (control_total + treatment_total)
    se_pool = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / control_total + 1.0 / treatment_total))
    z_stat = (diff / se_pool) if se_pool > 0.0 else 0.0

    if two_sided:
        p_val = 2.0 * (1.0 - _STD_NORM.cdf(abs(z_stat)))
    else:
        p_val = 1.0 - _STD_NORM.cdf(z_stat)

    se_unpooled = math.sqrt(
        p1 * (1.0 - p1) / control_total + p2 * (1.0 - p2) / treatment_total
    )
    z_ci = _STD_NORM.inv_cdf(1.0 - alpha / 2.0)
    ci_low = diff - z_ci * se_unpooled
    ci_high = diff + z_ci * se_unpooled

    return ABTestResult(
        test_type="two_proportion_z_test",
        control_estimate=p1,
        treatment_estimate=p2,
        absolute_lift=diff,
        relative_lift=rel_lift,
        statistic=z_stat,
        p_value=max(0.0, min(1.0, p_val)),
        alpha=alpha,
        significant=p_val < alpha,
        ci_low=ci_low,
        ci_high=ci_high,
    )


def _mean_var(values: Sequence[float]) -> Tuple[float, float]:
    n = len(values)
    mean = sum(values) / n
    var = sum((x - mean) ** 2 for x in values) / (n - 1)
    return mean, var


def welch_t_test(
    control_samples: Sequence[float],
    treatment_samples: Sequence[float],
    alpha: float = 0.05,
    two_sided: bool = True,
) -> ABTestResult:
    """Perform Welch's unequal-variance two-sample t-test.

    Uses the normal approximation for p-value/CI when ``df >= 30``, and a
    Student-t quantile/tail approximation for small degrees of freedom.
    """
    n1, n2 = len(control_samples), len(treatment_samples)
    if n1 < 2 or n2 < 2:
        raise ValueError("each sample must contain at least 2 observations")

    m1, v1 = _mean_var(control_samples)
    m2, v2 = _mean_var(treatment_samples)
    diff = m2 - m1
    rel_lift = (diff / abs(m1)) if abs(m1) > 1e-12 else None

    s1 = v1 / n1
    s2 = v2 / n2
    se = math.sqrt(s1 + s2)
    if se <= 0.0:
        return ABTestResult(
            test_type="welch_t_test",
            control_estimate=m1,
            treatment_estimate=m2,
            absolute_lift=diff,
            relative_lift=rel_lift,
            statistic=0.0,
            p_value=1.0 if diff == 0.0 else 0.0,
            alpha=alpha,
            significant=diff != 0.0,
            ci_low=diff,
            ci_high=diff,
            degrees_of_freedom=float(n1 + n2 - 2),
        )

    t_stat = diff / se
    denom = ((s1**2) / (n1 - 1)) + ((s2**2) / (n2 - 1))
    df = ((s1 + s2) ** 2) / denom if denom > 0.0 else float(n1 + n2 - 2)

    # Peizer-Pratt normal approximation to Student's t for clean stdlib computation
    def _t_to_z(t_val: float, nu: float) -> float:
        if nu > 100.0:
            return t_val
        a = nu - 0.5
        b = 48.0 * a * a
        z = a * math.log1p((t_val * t_val) / nu)
        z = math.sqrt(z) * (1.0 + (z * z + 3.0) / b)
        return math.copysign(z, t_val)

    z_eq = _t_to_z(t_stat, df)
    if two_sided:
        p_val = 2.0 * (1.0 - _STD_NORM.cdf(abs(z_eq)))
    else:
        p_val = 1.0 - _STD_NORM.cdf(z_eq)

    # Cornish-Fisher approximation for Student-t critical value
    z_ci = _STD_NORM.inv_cdf(1.0 - alpha / 2.0)
    t_crit = z_ci + (z_ci**3 + z_ci) / (4.0 * max(1.0, df))
    return ABTestResult(
        test_type="welch_t_test",
        control_estimate=m1,
        treatment_estimate=m2,
        absolute_lift=diff,
        relative_lift=rel_lift,
        statistic=t_stat,
        p_value=max(0.0, min(1.0, p_val)),
        alpha=alpha,
        significant=p_val < alpha,
        ci_low=diff - t_crit * se,
        ci_high=diff + t_crit * se,
        degrees_of_freedom=df,
    )


def check_sample_ratio_mismatch(
    control_count: int,
    treatment_count: int,
    expected_treatment_share: float = 0.5,
    alpha: float = 0.001,
) -> Tuple[float, float, bool]:
    """Detect Sample Ratio Mismatch (SRM) via Pearson chi-square test (1 df).

    Returns ``(chi_square_stat, p_value, has_mismatch)``.
    """
    total = control_count + treatment_count
    if total <= 0:
        raise ValueError("total count must be positive")
    if not (0.0 < expected_treatment_share < 1.0):
        raise ValueError("expected_treatment_share must be in (0, 1)")

    exp_t = total * expected_treatment_share
    exp_c = total * (1.0 - expected_treatment_share)
    chi2 = ((control_count - exp_c) ** 2) / exp_c + ((treatment_count - exp_t) ** 2) / exp_t
    # For df=1, chi2 = Z^2 so p = 2 * (1 - Phi(sqrt(chi2)))
    p_val = 2.0 * (1.0 - _STD_NORM.cdf(math.sqrt(max(0.0, chi2))))
    return chi2, max(0.0, min(1.0, p_val)), p_val < alpha
