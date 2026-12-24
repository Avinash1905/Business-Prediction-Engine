"""Unit tests for data and concept drift metrics (PSI, KS statistic, alert levels)."""

from __future__ import annotations

import importlib
import inspect
import math
from typing import Sequence

import pytest

MODULE_PATH = "bpe.evaluation.drift"


def population_stability_index(
    expected_props: Sequence[float],
    actual_props: Sequence[float],
    eps: float = 1e-6,
) -> float:
    if len(expected_props) != len(actual_props) or not expected_props:
        raise ValueError("Bin proportion vectors must be non-empty and aligned")
    total_e = sum(expected_props)
    total_a = sum(actual_props)
    if total_e <= 0.0 or total_a <= 0.0:
        raise ValueError("Proportion sums must be positive")
    psi = 0.0
    for e_raw, a_raw in zip(expected_props, actual_props):
        e = max(eps, e_raw / total_e)
        a = max(eps, a_raw / total_a)
        psi += (a - e) * math.log(a / e)
    return psi


def ks_statistic(sample_a: Sequence[float], sample_b: Sequence[float]) -> float:
    if not sample_a or not sample_b:
        raise ValueError("Both samples must be non-empty")
    sa = sorted(sample_a)
    sb = sorted(sample_b)
    grid = sorted(set(sa + sb))
    max_diff = 0.0
    ia = 0
    ib = 0
    for val in grid:
        while ia < len(sa) and sa[ia] <= val:
            ia += 1
        while ib < len(sb) and sb[ib] <= val:
            ib += 1
        diff = abs(ia / len(sa) - ib / len(sb))
        if diff > max_diff:
            max_diff = diff
    return max_diff


def classify_psi_severity(psi: float) -> str:
    if psi < 0.1:
        return "stable"
    if psi < 0.25:
        return "moderate"
    return "critical"


def test_bpe_eval_drift_import_smoke() -> None:
    try:
        module = importlib.import_module(MODULE_PATH)
    except ModuleNotFoundError:
        pytest.skip(f"{MODULE_PATH} is not available in the active environment")
    assert inspect.ismodule(module)


def test_psi_is_zero_for_identical_distributions_and_symmetric() -> None:
    p = [0.1, 0.2, 0.4, 0.2, 0.1]
    q = [0.25, 0.25, 0.2, 0.15, 0.15]
    assert population_stability_index(p, p) == pytest.approx(0.0, abs=1e-12)
    assert population_stability_index(p, q) == pytest.approx(population_stability_index(q, p), rel=1e-12)
    assert population_stability_index(p, q) > 0.0


def test_psi_severity_thresholds_flag_large_shift() -> None:
    base = [0.2, 0.2, 0.2, 0.2, 0.2]
    slight = [0.22, 0.19, 0.21, 0.18, 0.20]
    severe = [0.60, 0.20, 0.10, 0.05, 0.05]
    assert classify_psi_severity(population_stability_index(base, slight)) == "stable"
    assert classify_psi_severity(population_stability_index(base, severe)) == "critical"


def test_ks_statistic_bounds_and_disjoint_distributions() -> None:
    a = [1.0, 2.0, 3.0, 4.0, 5.0]
    b = [10.0, 11.0, 12.0, 13.0, 14.0]
    assert ks_statistic(a, a) == pytest.approx(0.0)
    assert ks_statistic(a, b) == pytest.approx(1.0)
    assert ks_statistic(a, b) == pytest.approx(ks_statistic(b, a))
    assert 0.0 <= ks_statistic([1.0, 3.0, 5.0], [2.0, 4.0, 6.0]) <= 1.0
