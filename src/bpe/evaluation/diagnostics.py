"""Residual diagnostics: ACF, PACF, Durbin-Watson, Ljung-Box, and normality."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple


def _gamma_inc_p(a: float, x: float) -> float:
    """Regularized lower incomplete gamma P(a, x) via series/continued fraction."""
    if x < 0.0 or a <= 0.0:
        raise ValueError("Invalid domain for incomplete gamma.")
    if x == 0.0:
        return 0.0
    gln = math.lgamma(a)
    if x < a + 1.0:
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(200):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) <= abs(total) * 1e-12:
                break
        return min(max(total * math.exp(-x + a * math.log(x) - gln), 0.0), 1.0)
    # Lentz continued fraction for upper incomplete gamma Q(a, x).
    return 1.0 - _gamma_inc_q(a, x)


def _gamma_inc_q(a: float, x: float) -> float:
    """Regularized upper incomplete gamma Q(a, x) = 1 - P(a, x)."""
    if x < 0.0 or a <= 0.0:
        raise ValueError("Invalid domain for incomplete gamma.")
    if x == 0.0:
        return 1.0
    if x < a + 1.0:
        return 1.0 - _gamma_inc_p(a, x)
    fpmin = 1e-300
    b = x + 1.0 - a
    c = 1.0 / fpmin
    d = 1.0 / max(abs(b), fpmin)
    h = d
    for i in range(1, 200):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < fpmin:
            d = fpmin
        c = b + an / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-12:
            break
    gln = math.lgamma(a)
    return min(max(math.exp(-x + a * math.log(x) - gln) * h, 0.0), 1.0)


def chi2_survival_function(x: float, df: int) -> float:
    """Compute P(Chi2_df >= x) using the upper regularized incomplete gamma."""
    if df < 1:
        raise ValueError("Degrees of freedom must be >= 1.")
    if x <= 0.0:
        return 1.0
    return _gamma_inc_q(0.5 * df, 0.5 * x)


def _validate_residuals(residuals: Sequence[float], min_len: int = 2) -> List[float]:
    vals = [float(r) for r in residuals]
    if len(vals) < min_len:
        raise ValueError(f"At least {min_len} residuals are required.")
    if any(not math.isfinite(r) for r in vals):
        raise ValueError("Residuals must be finite numbers.")
    return vals


def sample_acf(residuals: Sequence[float], max_lag: int = 10) -> List[float]:
    """Compute sample autocorrelation function for lags 0..max_lag."""
    vals = _validate_residuals(residuals, min_len=2)
    n = len(vals)
    if max_lag < 0 or max_lag >= n:
        raise ValueError(f"max_lag must be in [0, {n - 1}].")
    mu = sum(vals) / n
    centered = [v - mu for v in vals]
    denom = sum(c * c for c in centered)
    if denom == 0.0:
        return [1.0] + [0.0] * max_lag
    acf = [1.0]
    for lag in range(1, max_lag + 1):
        cov = sum(centered[t] * centered[t - lag] for t in range(lag, n))
        acf.append(cov / denom)
    return acf


def sample_pacf(residuals: Sequence[float], max_lag: int = 10) -> List[float]:
    """Compute partial autocorrelation via Durbin-Levinson recursion (lags 0..max_lag)."""
    acf = sample_acf(residuals, max_lag=max_lag)
    pacf = [1.0]
    if max_lag == 0:
        return pacf
    phi: List[List[float]] = [[0.0] * (max_lag + 1) for _ in range(max_lag + 1)]
    phi[1][1] = acf[1]
    pacf.append(acf[1])
    for k in range(2, max_lag + 1):
        num = acf[k] - sum(phi[k - 1][j] * acf[k - j] for j in range(1, k))
        den = 1.0 - sum(phi[k - 1][j] * acf[j] for j in range(1, k))
        val = num / den if abs(den) > 1e-12 else 0.0
        val = max(min(val, 1.0), -1.0)
        phi[k][k] = val
        for j in range(1, k):
            phi[k][j] = phi[k - 1][j] - val * phi[k - 1][k - j]
        pacf.append(val)
    return pacf


def durbin_watson(residuals: Sequence[float]) -> float:
    """Compute Durbin-Watson statistic in [0, 4] (2 indicates no lag-1 autocorr)."""
    vals = _validate_residuals(residuals, min_len=2)
    denom = sum(r * r for r in vals)
    if denom == 0.0:
        return 2.0
    num = sum((vals[i] - vals[i - 1]) ** 2 for i in range(1, len(vals)))
    return num / denom


@dataclass(frozen=True)
class LjungBoxResult:
    """Outcome of the Ljung-Box portmanteau autocorrelation test."""

    statistic: float
    p_value: float
    lags: int
    df: int
    reject_white_noise: bool


def ljung_box_test(
    residuals: Sequence[float],
    lags: int = 10,
    model_df: int = 0,
    alpha: float = 0.05,
) -> LjungBoxResult:
    """Run the Ljung-Box Q-test for joint residual autocorrelation."""
    vals = _validate_residuals(residuals, min_len=3)
    n = len(vals)
    eff_lags = min(lags, n - 1)
    if eff_lags < 1:
        raise ValueError("lags must be >= 1.")
    df = max(1, eff_lags - model_df)
    acf = sample_acf(vals, max_lag=eff_lags)
    q_stat = n * (n + 2) * sum(
        (acf[k] * acf[k]) / (n - k) for k in range(1, eff_lags + 1)
    )
    p_val = chi2_survival_function(q_stat, df=df)
    return LjungBoxResult(
        statistic=q_stat,
        p_value=p_val,
        lags=eff_lags,
        df=df,
        reject_white_noise=p_val < alpha,
    )


@dataclass(frozen=True)
class JarqueBeraResult:
    """Outcome of the Jarque-Bera goodness-of-fit normality test."""

    statistic: float
    p_value: float
    skewness: float
    excess_kurtosis: float
    reject_normality: bool


def jarque_bera_test(
    residuals: Sequence[float],
    alpha: float = 0.05,
) -> JarqueBeraResult:
    """Test residuals for skewness and excess kurtosis relative to a Gaussian."""
    vals = _validate_residuals(residuals, min_len=4)
    n = len(vals)
    mu = sum(vals) / n
    centered = [v - mu for v in vals]
    m2 = sum(c * c for c in centered) / n
    if m2 == 0.0:
        return JarqueBeraResult(0.0, 1.0, 0.0, 0.0, False)
    m3 = sum(c ** 3 for c in centered) / n
    m4 = sum(c ** 4 for c in centered) / n
    skew = m3 / (m2 ** 1.5)
    ex_kurt = (m4 / (m2 * m2)) - 3.0
    jb = (n / 6.0) * (skew * skew + 0.25 * ex_kurt * ex_kurt)
    # Chi-square with df=2 has exact survival function exp(-x / 2).
    p_val = math.exp(-0.5 * jb)
    return JarqueBeraResult(
        statistic=jb,
        p_value=p_val,
        skewness=skew,
        excess_kurtosis=ex_kurt,
        reject_normality=p_val < alpha,
    )


def heteroskedasticity_correlation(
    residuals: Sequence[float],
    fitted: Sequence[float],
) -> float:
    """Pearson correlation between |residuals| and fitted values (0 = homoskedastic)."""
    vals = _validate_residuals(residuals, min_len=2)
    if len(fitted) != len(vals):
        raise ValueError("fitted and residuals must have equal length.")
    abs_r = [abs(r) for r in vals]
    fits = [float(f) for f in fitted]
    mr = sum(abs_r) / len(abs_r)
    mf = sum(fits) / len(fits)
    num = sum((a - mr) * (f - mf) for a, f in zip(abs_r, fits))
    den_r = math.sqrt(sum((a - mr) ** 2 for a in abs_r))
    den_f = math.sqrt(sum((f - mf) ** 2 for f in fits))
    if den_r == 0.0 or den_f == 0.0:
        return 0.0
    return num / (den_r * den_f)


@dataclass(frozen=True)
class ResidualDiagnostics:
    """Full residual diagnostic report for regression and forecast models."""

    n_samples: int
    mean: float
    std: float
    acf: List[float]
    pacf: List[float]
    significant_acf_lags: List[int]
    durbin_watson: float
    ljung_box: LjungBoxResult
    jarque_bera: JarqueBeraResult
    heteroskedasticity_corr: Optional[float]

    def to_dict(self) -> Dict[str, object]:
        payload = asdict(self)
        return payload


def diagnose_residuals(
    residuals: Sequence[float],
    fitted: Optional[Sequence[float]] = None,
    max_lag: int = 10,
    model_df: int = 0,
    alpha: float = 0.05,
) -> ResidualDiagnostics:
    """Run autocorrelation, normality, and variance diagnostics on residuals."""
    vals = _validate_residuals(residuals, min_len=4)
    n = len(vals)
    eff_lag = min(max_lag, n - 1)
    mu = sum(vals) / n
    std = math.sqrt(sum((v - mu) ** 2 for v in vals) / n)
    acf = sample_acf(vals, max_lag=eff_lag)
    pacf = sample_pacf(vals, max_lag=eff_lag)
    band = 1.96 / math.sqrt(n)
    sig_lags = [lag for lag in range(1, len(acf)) if abs(acf[lag]) > band]
    het = heteroskedasticity_correlation(vals, fitted) if fitted is not None else None
    return ResidualDiagnostics(
        n_samples=n,
        mean=mu,
        std=std,
        acf=acf,
        pacf=pacf,
        significant_acf_lags=sig_lags,
        durbin_watson=durbin_watson(vals),
        ljung_box=ljung_box_test(vals, lags=eff_lag, model_df=model_df, alpha=alpha),
        jarque_bera=jarque_bera_test(vals, alpha=alpha),
        heteroskedasticity_corr=het,
    )
