"""Unit tests for Monte Carlo scenarios, A/B tests, bandits, and marketing mix."""

from __future__ import annotations

import math
import random
from typing import List, Tuple

import pytest

from bpe.api.routes_predict import run_scenario_simulation
from bpe.api.schemas import ScenarioRequest


def _two_proportion_z(c1: int, n1: int, c2: int, n2: int) -> Tuple[float, float]:
    p1 = c1 / n1
    p2 = c2 / n2
    pooled = (c1 + c2) / (n1 + n2)
    se = math.sqrt(pooled * (1.0 - pooled) * (1.0 / n1 + 1.0 / n2))
    z = (p2 - p1) / se if se > 0 else 0.0
    p_value = math.erfc(abs(z) / math.sqrt(2.0))
    return z, p_value


def _thompson_sampling(rates: List[float], rounds: int, seed: int = 7) -> List[int]:
    rng = random.Random(seed)
    alphas = [1.0] * len(rates)
    betas = [1.0] * len(rates)
    pulls = [0] * len(rates)
    for _ in range(rounds):
        samples = [rng.betavariate(a, b) for a, b in zip(alphas, betas)]
        arm = max(range(len(rates)), key=lambda i: samples[i])
        pulls[arm] += 1
        reward = 1.0 if rng.random() < rates[arm] else 0.0
        alphas[arm] += reward
        betas[arm] += 1.0 - reward
    return pulls


def _adstock(spend: List[float], decay: float = 0.5) -> List[float]:
    carried = 0.0
    out: List[float] = []
    for s in spend:
        carried = s + decay * carried
        out.append(carried)
    return out


def _hill_saturation(x: float, half_sat: float = 100.0, slope: float = 1.5) -> float:
    if x <= 0:
        return 0.0
    num = x**slope
    return num / (num + half_sat**slope)


def test_monte_carlo_scenario_is_deterministic_and_ordered() -> None:
    req = ScenarioRequest(
        base_revenue=100_000.0,
        growth_mean=0.06,
        growth_std=0.03,
        churn_rate=0.02,
        periods=12,
        simulations=400,
        seed=123,
    )
    r1 = run_scenario_simulation(req)
    r2 = run_scenario_simulation(req)
    assert r1.model_dump() == r2.model_dump()
    assert r1.p10 <= r1.p50 <= r1.p90
    assert r1.mean > 100_000.0


def test_monte_carlo_zero_volatility_collapses_quantiles() -> None:
    req = ScenarioRequest(
        base_revenue=50_000.0,
        growth_mean=0.05,
        growth_std=0.0,
        churn_rate=0.02,
        periods=6,
        simulations=50,
        seed=1,
    )
    res = run_scenario_simulation(req)
    expected = 50_000.0 * (1.03**6)
    assert res.p10 == pytest.approx(expected, rel=1e-4)
    assert res.p50 == pytest.approx(expected, rel=1e-4)
    assert res.p90 == pytest.approx(expected, rel=1e-4)


def test_ab_test_detects_clear_lift_and_respects_null() -> None:
    z_sig, p_sig = _two_proportion_z(c1=100, n1=1000, c2=160, n2=1000)
    assert z_sig > 3.0
    assert p_sig < 0.005

    z_null, p_null = _two_proportion_z(c1=100, n1=1000, c2=100, n2=1000)
    assert z_null == pytest.approx(0.0)
    assert p_null == pytest.approx(1.0)


def test_thompson_sampling_prefers_best_arm() -> None:
    pulls = _thompson_sampling([0.10, 0.20, 0.55], rounds=600, seed=42)
    assert sum(pulls) == 600
    assert pulls[2] > pulls[0]
    assert pulls[2] > pulls[1]


def test_marketing_mix_adstock_and_hill_saturation() -> None:
    stock = _adstock([100.0, 0.0, 0.0], decay=0.5)
    assert stock == [100.0, 50.0, 25.0]
    assert _hill_saturation(100.0, half_sat=100.0, slope=1.5) == pytest.approx(0.5)
    low = _hill_saturation(50.0)
    mid = _hill_saturation(150.0)
    high = _hill_saturation(400.0)
    assert 0.0 < low < mid < high < 1.0
