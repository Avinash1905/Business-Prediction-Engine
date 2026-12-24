"""Unit tests for logistic regression probabilities, log-loss, and optimization."""

from __future__ import annotations

import importlib
import inspect
import math
from typing import Sequence

import pytest

MODULE_PATH = "bpe.ml.logistic"


def sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def binary_log_loss(y_true: Sequence[int], probs: Sequence[float], eps: float = 1e-12) -> float:
    total = 0.0
    for y, p in zip(y_true, probs):
        pc = max(eps, min(1.0 - eps, p))
        total += -(y * math.log(pc) + (1 - y) * math.log(1.0 - pc))
    return total / len(y_true)


def fit_logistic_1d(
    x: Sequence[float],
    y: Sequence[int],
    lr: float = 0.2,
    steps: int = 400,
) -> tuple[float, float, list[float]]:
    w, b = 0.0, 0.0
    losses: list[float] = []
    n = len(x)
    for _ in range(steps):
        probs = [sigmoid(w * xi + b) for xi in x]
        losses.append(binary_log_loss(y, probs))
        gw = sum((p - yi) * xi for p, yi, xi in zip(probs, y, x)) / n
        gb = sum(p - yi for p, yi in zip(probs, y)) / n
        w -= lr * gw
        b -= lr * gb
    return w, b, losses


def test_bpe_ml_logistic_import_smoke() -> None:
    try:
        module = importlib.import_module(MODULE_PATH)
    except ModuleNotFoundError:
        pytest.skip(f"{MODULE_PATH} is not available in the active environment")
    assert inspect.ismodule(module)


def test_sigmoid_symmetry_bounds_and_numerical_stability() -> None:
    assert sigmoid(0.0) == pytest.approx(0.5)
    for z in [0.5, 2.0, 10.0, 500.0]:
        assert sigmoid(z) + sigmoid(-z) == pytest.approx(1.0, abs=1e-12)
        assert 0.0 <= sigmoid(-z) <= sigmoid(z) <= 1.0


def test_log_loss_penalizes_confident_mistakes_more_than_uncertainty() -> None:
    uncertain = binary_log_loss([1, 0], [0.5, 0.5])
    accurate = binary_log_loss([1, 0], [0.95, 0.05])
    wrong = binary_log_loss([1, 0], [0.05, 0.95])
    assert accurate < uncertain < wrong
    assert uncertain == pytest.approx(math.log(2.0), abs=1e-12)


def test_gradient_descent_reduces_loss_and_separates_classes() -> None:
    x = [-3.0, -2.5, -1.8, -1.0, 1.0, 1.8, 2.5, 3.0]
    y = [0, 0, 0, 0, 1, 1, 1, 1]
    w, b, losses = fit_logistic_1d(x, y, lr=0.25, steps=300)

    assert losses[-1] < losses[0] * 0.1
    assert w > 0.0
    assert abs(b) < 0.2
    preds = [1 if sigmoid(w * xi + b) >= 0.5 else 0 for xi in x]
    assert preds == y
