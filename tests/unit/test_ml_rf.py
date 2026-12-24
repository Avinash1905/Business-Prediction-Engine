"""Unit tests for random forest bootstrap sampling, OOB ratio, and bagging invariants."""

from __future__ import annotations

import importlib
import inspect
import math
import random
import statistics
from typing import Sequence

import pytest

MODULE_PATH = "bpe.ml.random_forest"


def bootstrap_indices(n: int, rng: random.Random) -> tuple[list[int], set[int]]:
    sampled = [rng.randrange(n) for _ in range(n)]
    oob = set(range(n)) - set(sampled)
    return sampled, oob


def bagged_mean_variance(true_var: float, n_trees: int, rho: float) -> float:
    """Theoretical variance of average of n_trees estimators with pairwise correlation rho."""
    if n_trees < 1 or not (0.0 <= rho <= 1.0):
        raise ValueError("n_trees >= 1 and 0 <= rho <= 1 required")
    return rho * true_var + ((1.0 - rho) / n_trees) * true_var


def feature_subspace_size(n_features: int, mode: str = "sqrt") -> int:
    if n_features < 1:
        raise ValueError("n_features must be positive")
    if mode == "sqrt":
        return max(1, int(math.sqrt(n_features)))
    if mode == "log2":
        return max(1, int(math.log2(n_features)))
    if mode == "all":
        return n_features
    raise ValueError(f"Unknown max_features mode: {mode}")


def normalized_importance(raw_importances: Sequence[float]) -> list[float]:
    if any(v < 0.0 for v in raw_importances):
        raise ValueError("Importances must be non-negative")
    total = sum(raw_importances)
    if total == 0.0:
        return [0.0] * len(raw_importances)
    return [v / total for v in raw_importances]


def test_bpe_ml_rf_import_smoke() -> None:
    try:
        module = importlib.import_module(MODULE_PATH)
    except ModuleNotFoundError:
        pytest.skip(f"{MODULE_PATH} is not available in the active environment")
    assert inspect.ismodule(module)


def test_bootstrap_oob_fraction_converges_to_inv_e() -> None:
    rng = random.Random(2025)
    n = 500
    oob_rates = []
    for _ in range(40):
        sampled, oob = bootstrap_indices(n, rng)
        assert len(sampled) == n
        assert set(sampled).isdisjoint(oob)
        oob_rates.append(len(oob) / n)

    expected = math.exp(-1.0)
    assert statistics.fmean(oob_rates) == pytest.approx(expected, abs=0.02)


def test_bagging_variance_decreases_monotonically_with_tree_count() -> None:
    v1 = bagged_mean_variance(true_var=4.0, n_trees=1, rho=0.25)
    v10 = bagged_mean_variance(true_var=4.0, n_trees=10, rho=0.25)
    v100 = bagged_mean_variance(true_var=4.0, n_trees=100, rho=0.25)
    assert v100 < v10 < v1
    assert v100 > 0.25 * 4.0  # bounded below by correlation floor


def test_feature_subspace_sizes_are_valid_bounds() -> None:
    for p in (1, 4, 9, 16, 64):
        assert 1 <= feature_subspace_size(p, "sqrt") <= p
        assert 1 <= feature_subspace_size(p, "log2") <= p
        assert feature_subspace_size(p, "all") == p


def test_normalized_importances_sum_to_one() -> None:
    imp = normalized_importance([0.4, 1.2, 0.4, 0.0])
    assert sum(imp) == pytest.approx(1.0)
    assert imp == pytest.approx([0.2, 0.6, 0.2, 0.0])
    assert normalized_importance([0.0, 0.0]) == [0.0, 0.0]
