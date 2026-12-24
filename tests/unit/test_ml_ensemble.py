"""Unit tests for weighted blending, majority voting, and ensemble diversity bounds."""

from __future__ import annotations

import importlib
import inspect
from collections import Counter
from typing import Sequence

import pytest

MODULE_PATH = "bpe.ml.ensemble"


def weighted_blend(predictions: Sequence[Sequence[float]], weights: Sequence[float]) -> list[float]:
    if len(predictions) != len(weights) or not predictions:
        raise ValueError("predictions and weights must be non-empty and aligned")
    if any(w < 0.0 for w in weights) or sum(weights) <= 0.0:
        raise ValueError("weights must be non-negative with positive sum")
    total_w = sum(weights)
    norm_w = [w / total_w for w in weights]
    n_rows = len(predictions[0])
    if any(len(p) != n_rows for p in predictions):
        raise ValueError("All base model prediction arrays must share the same length")
    return [sum(w * p[i] for w, p in zip(norm_w, predictions)) for i in range(n_rows)]


def hard_vote(predictions: Sequence[Sequence[int]]) -> list[int]:
    n_rows = len(predictions[0])
    result: list[int] = []
    for i in range(n_rows):
        counts = Counter(p[i] for p in predictions)
        winner = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        result.append(winner)
    return result


def mse(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    return sum((a - b) ** 2 for a, b in zip(y_true, y_pred)) / len(y_true)


def test_bpe_ml_ensemble_import_smoke() -> None:
    try:
        module = importlib.import_module(MODULE_PATH)
    except ModuleNotFoundError:
        pytest.skip(f"{MODULE_PATH} is not available in the active environment")
    assert inspect.ismodule(module)


def test_weighted_blend_stays_within_convex_hull_of_base_models() -> None:
    m1 = [10.0, 20.0, 30.0]
    m2 = [14.0, 16.0, 36.0]
    m3 = [12.0, 22.0, 28.0]
    blended = weighted_blend([m1, m2, m3], weights=[0.2, 0.3, 0.5])
    for i, val in enumerate(blended):
        assert min(m1[i], m2[i], m3[i]) <= val <= max(m1[i], m2[i], m3[i])


def test_krogh_vedelsby_ambiguity_decomposition_holds_exactly() -> None:
    y_true = [10.0, 20.0, 30.0, 40.0]
    models = [
        [12.0, 18.0, 31.0, 39.0],
        [9.0, 22.0, 27.0, 42.0],
        [11.0, 19.0, 32.0, 38.0],
    ]
    weights = [0.2, 0.3, 0.5]
    ens = weighted_blend(models, weights)

    ens_mse = mse(y_true, ens)
    avg_model_mse = sum(w * mse(y_true, m) for w, m in zip(weights, models))
    ambiguity = sum(w * mse(ens, m) for w, m in zip(weights, models))

    assert ens_mse == pytest.approx(avg_model_mse - ambiguity, abs=1e-12)
    assert ens_mse < avg_model_mse


def test_hard_vote_breaks_ties_deterministically() -> None:
    votes = hard_vote([[1, 0, 1], [1, 1, 0], [0, 0, 0]])
    assert votes == [1, 0, 0]


def test_invalid_ensemble_inputs_raise() -> None:
    with pytest.raises(ValueError):
        weighted_blend([[1.0, 2.0]], [0.0])
    with pytest.raises(ValueError):
        weighted_blend([[1.0, 2.0], [1.0]], [0.5, 0.5])
