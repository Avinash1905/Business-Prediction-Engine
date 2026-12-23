"""Unit tests for evaluation metrics, probability calibration, and drift checks."""

from __future__ import annotations

import math
from typing import List

import pytest

from bpe.api.routes_mlops import compute_ks_statistic, compute_psi, evaluate_drift
from bpe.api.schemas import DriftRequest


def _mae(y_true: List[float], y_pred: List[float]) -> float:
    return sum(abs(a - b) for a, b in zip(y_true, y_pred)) / len(y_true)


def _rmse(y_true: List[float], y_pred: List[float]) -> float:
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(y_true, y_pred)) / len(y_true))


def _brier(y_true: List[int], probs: List[float]) -> float:
    return sum((p - y) ** 2 for y, p in zip(y_true, probs)) / len(y_true)


def _roc_auc(y_true: List[int], scores: List[float]) -> float:
    pos = [s for y, s in zip(y_true, scores) if y == 1]
    neg = [s for y, s in zip(y_true, scores) if y == 0]
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def _ece(y_true: List[int], probs: List[float], bins: int = 5) -> float:
    n = len(y_true)
    error = 0.0
    for b in range(bins):
        lo = b / bins
        hi = (b + 1) / bins
        bucket = [
            (y, p)
            for y, p in zip(y_true, probs)
            if (lo <= p < hi) or (b == bins - 1 and p == 1.0)
        ]
        if not bucket:
            continue
        acc = sum(y for y, _ in bucket) / len(bucket)
        conf = sum(p for _, p in bucket) / len(bucket)
        error += (len(bucket) / n) * abs(acc - conf)
    return error


def test_regression_metrics_ordering() -> None:
    y_true = [10.0, 20.0, 30.0, 40.0]
    y_pred = [11.0, 19.0, 33.0, 38.0]
    assert _mae(y_true, y_true) == 0.0
    assert _rmse(y_true, y_true) == 0.0
    assert _rmse(y_true, y_pred) >= _mae(y_true, y_pred)


def test_classification_auc_brier_and_calibration() -> None:
    y_true = [0, 0, 0, 0, 1, 1, 1, 1]
    perfect = [0.05, 0.1, 0.15, 0.2, 0.8, 0.85, 0.9, 0.95]
    inverted = [1.0 - p for p in perfect]

    assert _roc_auc(y_true, perfect) == pytest.approx(1.0)
    assert _roc_auc(y_true, inverted) == pytest.approx(0.0)
    assert _brier(y_true, perfect) < _brier(y_true, inverted)
    assert 0.0 <= _ece(y_true, perfect, bins=4) <= 1.0


def test_psi_and_ks_near_zero_for_identical_distributions() -> None:
    sample = [float(i) for i in range(40)]
    assert compute_psi(sample, sample, bins=8) == pytest.approx(0.0, abs=1e-6)
    assert compute_ks_statistic(sample, sample) == pytest.approx(0.0)


def test_evaluate_drift_detects_major_shift() -> None:
    ref = [10.0 + i * 0.5 for i in range(40)]
    cur = [35.0 + i * 0.5 for i in range(40)]
    report = evaluate_drift(
        DriftRequest(feature_name="revenue", reference=ref, current=cur, bins=10, psi_threshold=0.2)
    )
    assert report.drifted is True
    assert report.severity == "high"
    assert report.psi > 0.2
    assert report.ks_statistic > 0.5
    assert report.mean_shift == pytest.approx(25.0)


def test_psi_constant_series_returns_zero() -> None:
    assert compute_psi([5.0] * 10, [5.0] * 10, bins=5) == 0.0
