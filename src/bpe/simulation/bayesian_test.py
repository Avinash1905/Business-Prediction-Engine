"""Bayesian Beta-Binomial and conjugate Normal-Normal A/B testing."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from statistics import NormalDist
from typing import Dict, List, Mapping, Sequence, Tuple


_STD_NORM = NormalDist(0.0, 1.0)


@dataclass(frozen=True)
class BetaPosterior:
    """Conjugate Beta(alpha, beta) posterior parameters."""

    alpha: float
    beta: float

    def __post_init__(self) -> None:
        if self.alpha <= 0.0 or self.beta <= 0.0:
            raise ValueError("alpha and beta must be strictly positive")

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def variance(self) -> float:
        s = self.alpha + self.beta
        return (self.alpha * self.beta) / (s * s * (s + 1.0))

    @property
    def std(self) -> float:
        return math.sqrt(self.variance)


@dataclass(frozen=True)
class NormalPosterior:
    """Conjugate Normal(mean, std) posterior parameters."""

    mean: float
    std: float

    def __post_init__(self) -> None:
        if self.std <= 0.0:
            raise ValueError("std must be strictly positive")

    def credible_interval(self, cred_mass: float = 0.95) -> Tuple[float, float]:
        if not (0.0 < cred_mass < 1.0):
            raise ValueError("cred_mass must be in (0, 1)")
        z = _STD_NORM.inv_cdf(0.5 + cred_mass / 2.0)
        return self.mean - z * self.std, self.mean + z * self.std


@dataclass(frozen=True)
class BayesianComparisonResult:
    """Summary of a Bayesian two-variant test."""

    model: str
    control_mean: float
    treatment_mean: float
    expected_lift: float
    prob_treatment_beats_control: float
    expected_loss_choosing_treatment: float
    expected_loss_choosing_control: float
    ci_diff_low: float
    ci_diff_high: float
    decision: str


def update_beta_posterior(
    successes: int,
    trials: int,
    prior_alpha: float = 1.0,
    prior_beta: float = 1.0,
) -> BetaPosterior:
    """Update a Beta prior with Binomial observations."""
    if trials < 0 or not (0 <= successes <= trials):
        raise ValueError("require 0 <= successes <= trials")
    return BetaPosterior(
        alpha=prior_alpha + successes,
        beta=prior_beta + (trials - successes),
    )


def update_normal_posterior(
    samples: Sequence[float],
    prior_mean: float = 0.0,
    prior_std: float = 1e3,
    known_obs_std: float | None = None,
) -> NormalPosterior:
    """Update a Normal prior with continuous observations (conjugate precision weighting)."""
    if not samples:
        return NormalPosterior(mean=prior_mean, std=prior_std)
    if prior_std <= 0.0:
        raise ValueError("prior_std must be strictly positive")

    n = len(samples)
    sample_mean = sum(samples) / n
    if known_obs_std is not None:
        if known_obs_std <= 0.0:
            raise ValueError("known_obs_std must be strictly positive")
        obs_var = known_obs_std**2
    else:
        if n < 2:
            raise ValueError("need at least 2 observations when known_obs_std is None")
        obs_var = sum((x - sample_mean) ** 2 for x in samples) / (n - 1)
        obs_var = max(obs_var, 1e-12)

    prior_prec = 1.0 / (prior_std**2)
    data_prec = n / obs_var
    post_var = 1.0 / (prior_prec + data_prec)
    post_mean = post_var * (prior_prec * prior_mean + data_prec * sample_mean)
    return NormalPosterior(mean=post_mean, std=math.sqrt(post_var))


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    pos = (len(sorted_vals) - 1) * q
    low = int(pos)
    high = min(len(sorted_vals) - 1, low + 1)
    frac = pos - low
    return sorted_vals[low] * (1.0 - frac) + sorted_vals[high] * frac


def _decide(
    prob_b: float,
    loss_b: float,
    loss_a: float,
    loss_threshold: float,
    min_prob: float,
) -> str:
    if prob_b >= min_prob and loss_b <= loss_threshold:
        return "ship_treatment"
    if (1.0 - prob_b) >= min_prob and loss_a <= loss_threshold:
        return "keep_control"
    return "continue_testing"


def compare_beta_binomial(
    control_conversions: int,
    control_total: int,
    treatment_conversions: int,
    treatment_total: int,
    prior_alpha: float = 1.0,
    prior_beta: float = 1.0,
    samples: int = 20000,
    seed: int = 42,
    loss_threshold: float = 0.001,
    min_prob_to_ship: float = 0.95,
    cred_mass: float = 0.95,
) -> BayesianComparisonResult:
    """Compare two Binomial variants using seeded posterior Monte Carlo draws."""
    if samples <= 0:
        raise ValueError("samples must be strictly positive")
    post_c = update_beta_posterior(control_conversions, control_total, prior_alpha, prior_beta)
    post_t = update_beta_posterior(treatment_conversions, treatment_total, prior_alpha, prior_beta)

    rng = random.Random(seed)
    wins_t = 0
    loss_t_sum = 0.0
    loss_c_sum = 0.0
    diffs: List[float] = []

    for _ in range(samples):
        c_val = rng.betavariate(post_c.alpha, post_c.beta)
        t_val = rng.betavariate(post_t.alpha, post_t.beta)
        diff = t_val - c_val
        diffs.append(diff)
        if t_val > c_val:
            wins_t += 1
            loss_c_sum += diff
        else:
            loss_t_sum += -diff

    diffs.sort()
    tail = (1.0 - cred_mass) / 2.0
    prob_t = wins_t / samples
    loss_t = loss_t_sum / samples
    loss_c = loss_c_sum / samples

    return BayesianComparisonResult(
        model="beta_binomial",
        control_mean=post_c.mean,
        treatment_mean=post_t.mean,
        expected_lift=post_t.mean - post_c.mean,
        prob_treatment_beats_control=prob_t,
        expected_loss_choosing_treatment=loss_t,
        expected_loss_choosing_control=loss_c,
        ci_diff_low=_quantile(diffs, tail),
        ci_diff_high=_quantile(diffs, 1.0 - tail),
        decision=_decide(prob_t, loss_t, loss_c, loss_threshold, min_prob_to_ship),
    )


def compare_normal_normal(
    control_samples: Sequence[float],
    treatment_samples: Sequence[float],
    prior_mean: float = 0.0,
    prior_std: float = 1e3,
    loss_threshold: float = 0.05,
    min_prob_to_ship: float = 0.95,
    cred_mass: float = 0.95,
) -> BayesianComparisonResult:
    """Compare two continuous variants analytically via conjugate Normal posteriors."""
    post_c = update_normal_posterior(control_samples, prior_mean=prior_mean, prior_std=prior_std)
    post_t = update_normal_posterior(treatment_samples, prior_mean=prior_mean, prior_std=prior_std)

    diff_mean = post_t.mean - post_c.mean
    diff_std = math.sqrt(post_c.std**2 + post_t.std**2)
    z = diff_mean / diff_std
    prob_t = _STD_NORM.cdf(z)

    # Analytical expected loss E[max(0, C - T)] = sigma * phi(z) - mu * Phi(-z)
    pdf_z = _STD_NORM.pdf(z)
    loss_t = diff_std * pdf_z - diff_mean * (1.0 - prob_t)
    loss_c = diff_std * pdf_z + diff_mean * prob_t

    z_ci = _STD_NORM.inv_cdf(0.5 + cred_mass / 2.0)
    return BayesianComparisonResult(
        model="normal_normal",
        control_mean=post_c.mean,
        treatment_mean=post_t.mean,
        expected_lift=diff_mean,
        prob_treatment_beats_control=prob_t,
        expected_loss_choosing_treatment=max(0.0, loss_t),
        expected_loss_choosing_control=max(0.0, loss_c),
        ci_diff_low=diff_mean - z_ci * diff_std,
        ci_diff_high=diff_mean + z_ci * diff_std,
        decision=_decide(prob_t, max(0.0, loss_t), max(0.0, loss_c), loss_threshold, min_prob_to_ship),
    )


def multivariant_prob_best(
    variants: Mapping[str, Tuple[int, int]],
    prior_alpha: float = 1.0,
    prior_beta: float = 1.0,
    samples: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    """Estimate probability that each variant has the highest true conversion rate."""
    if not variants:
        return {}
    posteriors = {
        name: update_beta_posterior(succ, total, prior_alpha, prior_beta)
        for name, (succ, total) in variants.items()
    }
    wins: Dict[str, int] = {name: 0 for name in posteriors}
    rng = random.Random(seed)
    names = list(posteriors.keys())
    for _ in range(samples):
        best_name = max(names, key=lambda nm: rng.betavariate(posteriors[nm].alpha, posteriors[nm].beta))
        wins[best_name] += 1
    return {name: count / samples for name, count in wins.items()}
