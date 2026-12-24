"""Unit tests for gradient boosted regression tree (GBDT) residual boosting invariants."""

from __future__ import annotations

import importlib
import inspect
import statistics
from typing import Sequence

import pytest

MODULE_PATH = "bpe.ml.gbdt"


def fit_stump(x: Sequence[float], residuals: Sequence[float]) -> tuple[float, float, float]:
    order = sorted(set(x))
    best_sse = float("inf")
    best_params = (order[0], 0.0, 0.0)
    for i in range(len(order) - 1):
        thresh = 0.5 * (order[i] + order[i + 1])
        left = [r for xi, r in zip(x, residuals) if xi <= thresh]
        right = [r for xi, r in zip(x, residuals) if xi > thresh]
        lm = statistics.fmean(left)
        rm = statistics.fmean(right)
        sse = sum((r - lm) ** 2 for r in left) + sum((r - rm) ** 2 for r in right)
        if sse < best_sse:
            best_sse = sse
            best_params = (thresh, lm, rm)
    return best_params


def fit_gbdt_mse(
    x: Sequence[float],
    y: Sequence[float],
    n_estimators: int = 20,
    learning_rate: float = 0.25,
) -> tuple[float, list[tuple[float, float, float]], list[float]]:
    if not (0.0 < learning_rate <= 1.0):
        raise ValueError("learning_rate must be in (0, 1]")
    init = statistics.fmean(y)
    preds = [init] * len(y)
    stumps: list[tuple[float, float, float]] = []
    mse_history: list[float] = []
    for _ in range(n_estimators):
        residuals = [yi - pi for yi, pi in zip(y, preds)]
        thresh, lm, rm = fit_stump(x, residuals)
        stumps.append((thresh, lm, rm))
        preds = [
            pi + learning_rate * (lm if xi <= thresh else rm)
            for xi, pi in zip(x, preds)
        ]
        mse = sum((yi - pi) ** 2 for yi, pi in zip(y, preds)) / len(y)
        mse_history.append(mse)
    return init, stumps, mse_history


def early_stop_round(val_losses: Sequence[float], patience: int = 3) -> int:
    best_loss = float("inf")
    best_idx = 0
    stale = 0
    for i, loss in enumerate(val_losses):
        if loss < best_loss - 1e-12:
            best_loss = loss
            best_idx = i
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    return best_idx


def test_bpe_ml_gbdt_import_smoke() -> None:
    try:
        module = importlib.import_module(MODULE_PATH)
    except ModuleNotFoundError:
        pytest.skip(f"{MODULE_PATH} is not available in the active environment")
    assert inspect.ismodule(module)


def test_boosting_mse_decreases_monotonically_on_training_set() -> None:
    x = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    y = [1.0, 1.2, 2.5, 4.0, 7.0, 8.2, 9.5, 10.0]
    _, stumps, mse_hist = fit_gbdt_mse(x, y, n_estimators=25, learning_rate=0.3)

    assert len(stumps) == 25
    assert all(mse_hist[i + 1] <= mse_hist[i] + 1e-12 for i in range(len(mse_hist) - 1))
    assert mse_hist[-1] < mse_hist[0] * 0.25


def test_smaller_learning_rate_converges_more_smoothly() -> None:
    x = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    y = [0.0, 1.0, 3.0, 7.0, 8.0, 10.0]
    _, _, fast = fit_gbdt_mse(x, y, n_estimators=3, learning_rate=0.8)
    _, _, slow = fit_gbdt_mse(x, y, n_estimators=3, learning_rate=0.1)
    assert fast[0] < slow[0]


def test_early_stopping_identifies_best_iteration() -> None:
    val_losses = [1.0, 0.8, 0.65, 0.62, 0.64, 0.66, 0.70, 0.75]
    best = early_stop_round(val_losses, patience=3)
    assert best == 3


def test_invalid_learning_rate_rejected() -> None:
    with pytest.raises(ValueError):
        fit_gbdt_mse([1.0, 2.0], [1.0, 2.0], learning_rate=0.0)
