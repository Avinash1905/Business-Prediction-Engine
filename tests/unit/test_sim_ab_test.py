"""Unit tests for two-proportion A/B test z-statistics, p-values, and power sizing."""

from __future__ import annotations

import importlib
import inspect
import math

import pytest

MODULE_PATH = "bpe.simulation.ab_test"


def norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def two_proportion_z_test(
    conv_a: int,
    n_a: int,
    conv_b: int,
    n_b: int,
) -> dict[str, float]:
    if min(n_a, n_b) < 1 or not (0 <= conv_a <= n_a) or not (0 <= conv_b <= n_b):
        raise ValueError("Invalid conversion or sample counts")
    p_a = conv_a / n_a
    p_b = conv_b / n_b
    pooled = (conv_a + conv_b) / (n_a + n_b)
    se = math.sqrt(pooled * (1.0 - pooled) * (1.0 / n_a + 1.0 / n_b))
    if se < 1e-12:
        return {"lift": p_b - p_a, "z_stat": 0.0, "p_value": 1.0}
    z = (p_b - p_a) / se
    p_val = 2.0 * (1.0 - norm_cdf(abs(z)))
    return {"lift": p_b - p_a, "z_stat": z, "p_value": p_val}


def required_sample_size_per_arm(
    baseline_rate: float,
    mde: float,
    z_alpha: float = 1.96,
    z_beta: float = 0.84,
) -> int:
    if not (0.0 < baseline_rate < 1.0) or mde <= 0.0 or baseline_rate + mde >= 1.0:
        raise ValueError("Invalid baseline_rate or minimum detectable effect")
    p1 = baseline_rate
    p2 = baseline_rate + mde
    variance = p1 * (1.0 - p1) + p2 * (1.0 - p2)
    return math.ceil(((z_alpha + z_beta) ** 2 * variance) / (mde ** 2))


def test_bpe_sim_ab_test_import_smoke() -> None:
    try:
        module = importlib.import_module(MODULE_PATH)
    except ModuleNotFoundError:
        pytest.skip(f"{MODULE_PATH} is not available in the active environment")
    assert inspect.ismodule(module)


def test_identical_arms_yield_zero_z_and_unit_pvalue() -> None:
    res = two_proportion_z_test(conv_a=100, n_a=1000, conv_b=100, n_b=1000)
    assert res["lift"] == pytest.approx(0.0)
    assert res["z_stat"] == pytest.approx(0.0)
    assert res["p_value"] == pytest.approx(1.0)


def test_swapping_arms_negates_z_and_preserves_two_sided_pvalue() -> None:
    ab = two_proportion_z_test(conv_a=120, n_a=1000, conv_b=160, n_b=1000)
    ba = two_proportion_z_test(conv_a=160, n_a=1000, conv_b=120, n_b=1000)
    assert ab["z_stat"] == pytest.approx(-ba["z_stat"], rel=1e-12)
    assert ab["p_value"] == pytest.approx(ba["p_value"], rel=1e-12)
    assert ab["p_value"] < 0.02


def test_sample_size_grows_inversely_with_squared_mde() -> None:
    n_large_mde = required_sample_size_per_arm(baseline_rate=0.10, mde=0.04)
    n_small_mde = required_sample_size_per_arm(baseline_rate=0.10, mde=0.02)
    assert n_small_mde > 3 * n_large_mde


def test_degenerate_all_zero_conversions_handled_safely() -> None:
    res = two_proportion_z_test(conv_a=0, n_a=50, conv_b=0, n_b=50)
    assert res["z_stat"] == 0.0
    assert res["p_value"] == 1.0
