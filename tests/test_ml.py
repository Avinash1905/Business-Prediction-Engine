"""Unit tests for linear/Ridge, logistic regression, tree splits, and ensembles."""

from __future__ import annotations

import math
import random
from typing import List, Tuple

import pytest

from bpe.api.routes_predict import run_prediction
from bpe.api.schemas import PredictRequest


def _fit_ridge_1d(xs: List[float], ys: List[float], l2: float = 0.0) -> Tuple[float, float]:
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs) + l2
    slope = num / den if den > 0 else 0.0
    intercept = my - slope * mx
    return intercept, slope


def _sigmoid(z: float) -> float:
    if z >= 0:
        e = math.exp(-min(z, 60.0))
        return 1.0 / (1.0 + e)
    e = math.exp(max(z, -60.0))
    return e / (1.0 + e)


def _fit_logistic_1d(xs: List[float], ys: List[int], lr: float = 0.2, steps: int = 400) -> Tuple[float, float]:
    w = b = 0.0
    n = float(len(xs))
    for _ in range(steps):
        grad_w = 0.0
        grad_b = 0.0
        for x, y in zip(xs, ys):
            err = _sigmoid(w * x + b) - y
            grad_w += err * x
            grad_b += err
        w -= lr * (grad_w / n)
        b -= lr * (grad_b / n)
    return b, w


def _gini(labels: List[int]) -> float:
    if not labels:
        return 0.0
    n = len(labels)
    p1 = sum(labels) / n
    p0 = 1.0 - p1
    return 1.0 - (p0 * p0 + p1 * p1)


def _best_stump_split(xs: List[float], ys: List[int]) -> Tuple[float, float]:
    candidates = sorted(set(xs))
    best_gain = -1.0
    best_thr = candidates[0]
    parent = _gini(ys)
    n = len(ys)
    for thr in candidates[:-1]:
        left = [y for x, y in zip(xs, ys) if x <= thr]
        right = [y for x, y in zip(xs, ys) if x > thr]
        if not left or not right:
            continue
        weighted = (len(left) / n) * _gini(left) + (len(right) / n) * _gini(right)
        gain = parent - weighted
        if gain > best_gain:
            best_gain = gain
            best_thr = thr
    return best_thr, best_gain


def test_ridge_recovers_line_and_shrinks_with_penalty() -> None:
    xs = [float(i) for i in range(10)]
    ys = [3.0 + 2.5 * x for x in xs]
    b0, w0 = _fit_ridge_1d(xs, ys, l2=0.0)
    b1, w1 = _fit_ridge_1d(xs, ys, l2=50.0)
    assert w0 == pytest.approx(2.5)
    assert b0 == pytest.approx(3.0)
    assert abs(w1) < abs(w0)


def test_logistic_separates_binary_classes() -> None:
    xs = [-3.0, -2.5, -2.0, -1.0, 1.0, 2.0, 2.5, 3.0]
    ys = [0, 0, 0, 0, 1, 1, 1, 1]
    b, w = _fit_logistic_1d(xs, ys)
    resp = run_prediction(
        PredictRequest(
            features=[[x] for x in xs],
            weights=[w],
            intercept=b,
            task="classification",
            threshold=0.5,
        )
    )
    assert resp.probabilities is not None
    assert all(0.0 <= p <= 1.0 for p in resp.probabilities)
    assert resp.predictions == [float(y) for y in ys]


def test_regression_prediction_matches_dot_product() -> None:
    resp = run_prediction(
        PredictRequest(
            features=[[1.0, 2.0], [3.0, -1.0]],
            weights=[2.0, 0.5],
            intercept=1.0,
            task="regression",
        )
    )
    assert resp.probabilities is None
    assert resp.predictions == [pytest.approx(4.0), pytest.approx(6.5)]


def test_prediction_dimension_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        run_prediction(PredictRequest(features=[[1.0, 2.0]], weights=[1.0]))


def test_decision_stump_finds_clean_split_threshold() -> None:
    xs = [1.0, 2.0, 3.0, 4.0, 10.0, 11.0, 12.0, 13.0]
    ys = [0, 0, 0, 0, 1, 1, 1, 1]
    thr, gain = _best_stump_split(xs, ys)
    assert 4.0 <= thr < 10.0
    assert gain == pytest.approx(0.5)


def test_bagging_reduces_estimator_variance(rng: random.Random) -> None:
    true_mean = 100.0
    population = [rng.gauss(true_mean, 15.0) for _ in range(200)]

    single_means = [
        sum(rng.choices(population, k=20)) / 20.0 for _ in range(100)
    ]
    bagged_means = [
        sum(
            sum(rng.choices(population, k=20)) / 20.0
            for _ in range(10)
        )
        / 10.0
        for _ in range(100)
    ]

    def var(vals: List[float]) -> float:
        m = sum(vals) / len(vals)
        return sum((v - m) ** 2 for v in vals) / (len(vals) - 1)

    assert var(bagged_means) < var(single_means)
