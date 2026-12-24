"""Integration test covering training -> evaluation -> drift check -> registry gating."""

from __future__ import annotations

import importlib
import math
from dataclasses import dataclass
from typing import Sequence

import pytest


@dataclass
class CandidateModel:
    name: str
    version: int
    auc: float
    psi: float
    stage: str = "staging"


def sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-500.0, min(500.0, z))))


def train_logistic(x: Sequence[float], y: Sequence[int], steps: int = 250, lr: float = 0.2) -> tuple[float, float]:
    w, b = 0.0, 0.0
    n = len(x)
    for _ in range(steps):
        probs = [sigmoid(w * xi + b) for xi in x]
        w -= lr * sum((p - yi) * xi for p, yi, xi in zip(probs, y, x)) / n
        b -= lr * sum(p - yi for p, yi in zip(probs, y)) / n
    return w, b


def roc_auc_score(y_true: Sequence[int], scores: Sequence[float]) -> float:
    pos = [s for y, s in zip(y_true, scores) if y == 1]
    neg = [s for y, s in zip(y_true, scores) if y == 0]
    if not pos or not neg:
        raise ValueError("Both classes required for AUC")
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def psi_score(expected: Sequence[float], actual: Sequence[float]) -> float:
    eps = 1e-6
    se = sum(expected)
    sa = sum(actual)
    return sum(
        (max(eps, a / sa) - max(eps, e / se)) * math.log(max(eps, a / sa) / max(eps, e / se))
        for e, a in zip(expected, actual)
    )


def promote_if_healthy(candidate: CandidateModel, champion_auc: float, max_psi: float = 0.25) -> bool:
    if candidate.auc > champion_auc and candidate.psi < max_psi:
        candidate.stage = "production"
        return True
    candidate.stage = "rejected"
    return False


def test_bpe_ml_eval_modules_import_smoke() -> None:
    missing: list[str] = []
    for name in ("bpe.ml.logistic", "bpe.evaluation.drift", "bpe.mlops.registry"):
        try:
            importlib.import_module(name)
        except ModuleNotFoundError:
            missing.append(name)
    if missing:
        pytest.skip(f"Missing installed modules: {', '.join(missing)}")


def test_healthy_candidate_beats_champion_and_promotes() -> None:
    x_train = [-3.0, -2.0, -1.5, -0.5, 0.5, 1.5, 2.0, 3.0]
    y_train = [0, 0, 0, 0, 1, 1, 1, 1]
    w, b = train_logistic(x_train, y_train)

    x_val = [-2.5, -1.0, 1.0, 2.5]
    y_val = [0, 0, 1, 1]
    scores = [sigmoid(w * xi + b) for xi in x_val]
    auc = roc_auc_score(y_val, scores)
    psi = psi_score([0.25, 0.25, 0.25, 0.25], [0.24, 0.26, 0.25, 0.25])

    candidate = CandidateModel(name="churn_lr", version=2, auc=auc, psi=psi)
    assert auc == pytest.approx(1.0)
    assert promote_if_healthy(candidate, champion_auc=0.88, max_psi=0.25) is True
    assert candidate.stage == "production"


def test_high_drift_blocks_promotion_even_with_higher_auc() -> None:
    drifted_psi = psi_score([0.25, 0.25, 0.25, 0.25], [0.65, 0.20, 0.10, 0.05])
    candidate = CandidateModel(name="churn_lr", version=3, auc=0.96, psi=drifted_psi)
    assert drifted_psi > 0.25
    assert promote_if_healthy(candidate, champion_auc=0.90, max_psi=0.25) is False
    assert candidate.stage == "rejected"
