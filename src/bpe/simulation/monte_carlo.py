"""Seeded Monte Carlo P&L, cash balance, and downside-risk simulator."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Dict, List, Mapping, Sequence


@dataclass(frozen=True)
class DistributionSpec:
    """Univariate sampling distribution specification."""

    kind: str
    params: Dict[str, float]
    lower_bound: float | None = None
    upper_bound: float | None = None

    def sample(self, rng: random.Random) -> float:
        if self.kind == "normal":
            val = rng.gauss(self.params["mean"], self.params["std"])
        elif self.kind == "lognormal":
            val = rng.lognormvariate(self.params["mu"], self.params["sigma"])
        elif self.kind == "triangular":
            val = rng.triangular(
                self.params["low"],
                self.params["high"],
                self.params.get("mode", 0.5 * (self.params["low"] + self.params["high"])),
            )
        elif self.kind == "uniform":
            val = rng.uniform(self.params["low"], self.params["high"])
        elif self.kind == "constant":
            val = self.params["value"]
        else:
            raise ValueError(f"unsupported distribution kind: {self.kind}")

        if self.lower_bound is not None:
            val = max(self.lower_bound, val)
        if self.upper_bound is not None:
            val = min(self.upper_bound, val)
        return val


@dataclass(frozen=True)
class DistributionSummary:
    """Descriptive and tail-risk statistics for a simulated metric."""

    mean: float
    std: float
    p05: float
    p10: float
    p25: float
    p50: float
    p75: float
    p90: float
    p95: float
    min_value: float
    max_value: float
    prob_negative: float
    var_95: float
    cvar_95: float


@dataclass(frozen=True)
class MonteCarloPnLConfig:
    """Configuration for a multi-period stochastic P&L and cash simulation."""

    initial_cash: float
    periods: int
    revenue_dist: DistributionSpec
    revenue_growth_dist: DistributionSpec
    gross_margin_dist: DistributionSpec
    opex_dist: DistributionSpec
    iterations: int = 2000
    seed: int = 42
    tax_rate: float = 0.0

    def __post_init__(self) -> None:
        if self.periods <= 0 or self.iterations <= 0:
            raise ValueError("periods and iterations must be strictly positive")
        if not (0.0 <= self.tax_rate < 1.0):
            raise ValueError("tax_rate must be in [0, 1)")


@dataclass(frozen=True)
class MonteCarloPnLResult:
    """Aggregate outputs from a Monte Carlo P&L and cash simulation."""

    iterations: int
    periods: int
    seed: int
    cumulative_profit: DistributionSummary
    ending_cash: DistributionSummary
    total_revenue: DistributionSummary
    prob_cash_exhaustion: float
    period_cash_p10: List[float]
    period_cash_p50: List[float]
    period_cash_p90: List[float]


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = (len(sorted_vals) - 1) * q
    low = int(pos)
    high = min(len(sorted_vals) - 1, low + 1)
    frac = pos - low
    return sorted_vals[low] * (1.0 - frac) + sorted_vals[high] * frac


def summarize_samples(samples: Sequence[float]) -> DistributionSummary:
    """Compute quantiles, VaR(95%), CVaR(95%), and negative-outcome probability."""
    if not samples:
        raise ValueError("samples must not be empty")
    n = len(samples)
    svals = sorted(samples)
    mean = sum(svals) / n
    var = sum((x - mean) ** 2 for x in svals) / max(1, n - 1)
    neg_count = sum(1 for x in svals if x < 0.0)

    # 5th percentile represents the 95% confidence downside outcome
    p05 = _quantile(svals, 0.05)
    tail_cutoff = max(1, int(math.floor(0.05 * n)))
    cvar_95 = sum(svals[:tail_cutoff]) / tail_cutoff

    return DistributionSummary(
        mean=mean,
        std=math.sqrt(var),
        p05=p05,
        p10=_quantile(svals, 0.10),
        p25=_quantile(svals, 0.25),
        p50=_quantile(svals, 0.50),
        p75=_quantile(svals, 0.75),
        p90=_quantile(svals, 0.90),
        p95=_quantile(svals, 0.95),
        min_value=svals[0],
        max_value=svals[-1],
        prob_negative=neg_count / n,
        var_95=p05,
        cvar_95=cvar_95,
    )


def simulate_pnl_and_cash(config: MonteCarloPnLConfig) -> MonteCarloPnLResult:
    """Run seeded Monte Carlo P&L and ending-cash simulation paths."""
    rng = random.Random(config.seed)
    cum_profits: List[float] = []
    ending_cash_vals: List[float] = []
    total_revenues: List[float] = []
    period_cash_matrix: List[List[float]] = [[] for _ in range(config.periods)]
    cash_exhausted = 0

    for _ in range(config.iterations):
        cash = config.initial_cash
        rev = max(0.0, config.revenue_dist.sample(rng))
        cum_profit = 0.0
        tot_rev = 0.0
        exhausted = False

        for p in range(config.periods):
            if p > 0:
                growth = config.revenue_growth_dist.sample(rng)
                rev = max(0.0, rev * (1.0 + growth))
            gm = max(0.0, min(1.0, config.gross_margin_dist.sample(rng)))
            opex = max(0.0, config.opex_dist.sample(rng))
            ebit = rev * gm - opex
            net_income = ebit * (1.0 - config.tax_rate) if ebit > 0.0 else ebit

            cash += net_income
            if cash <= 0.0:
                exhausted = True
            cum_profit += net_income
            tot_rev += rev
            period_cash_matrix[p].append(cash)

        if exhausted:
            cash_exhausted += 1
        cum_profits.append(cum_profit)
        ending_cash_vals.append(cash)
        total_revenues.append(tot_rev)

    p10_path: List[float] = []
    p50_path: List[float] = []
    p90_path: List[float] = []
    for p_vals in period_cash_matrix:
        svals = sorted(p_vals)
        p10_path.append(_quantile(svals, 0.10))
        p50_path.append(_quantile(svals, 0.50))
        p90_path.append(_quantile(svals, 0.90))

    return MonteCarloPnLResult(
        iterations=config.iterations,
        periods=config.periods,
        seed=config.seed,
        cumulative_profit=summarize_samples(cum_profits),
        ending_cash=summarize_samples(ending_cash_vals),
        total_revenue=summarize_samples(total_revenues),
        prob_cash_exhaustion=cash_exhausted / config.iterations,
        period_cash_p10=p10_path,
        period_cash_p50=p50_path,
        period_cash_p90=p90_path,
    )


def run_generic_monte_carlo(
    distributions: Mapping[str, DistributionSpec],
    eval_fn,
    iterations: int = 1000,
    seed: int = 42,
) -> DistributionSummary:
    """Generic seeded Monte Carlo runner over arbitrary named parameter distributions."""
    if iterations <= 0:
        raise ValueError("iterations must be strictly positive")
    rng = random.Random(seed)
    outputs: List[float] = []
    for _ in range(iterations):
        sample = {name: spec.sample(rng) for name, spec in distributions.items()}
        outputs.append(float(eval_fn(sample)))
    return summarize_samples(outputs)
