"""Pure-stdlib ML benchmark suite for binary classification baselines."""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import List, Sequence, Tuple


@dataclass(frozen=True)
class MlBenchResult:
    """Evaluation and timing result for one classifier baseline."""

    model_name: str
    dataset: str
    accuracy: float
    f1_score: float
    log_loss: float
    runtime_ms: float


def generate_binary_dataset(
    n_samples: int = 300,
    n_features: int = 4,
    noise_std: float = 0.8,
    seed: int = 42,
) -> Tuple[List[List[float]], List[int]]:
    """Generate a linearly separable binary classification dataset with noise."""
    rng = random.Random(seed)
    true_weights = [1.2, -0.9, 0.7, -0.5]
    xs: List[List[float]] = []
    ys: List[int] = []
    for _ in range(n_samples):
        row = [rng.gauss(0.0, 1.0) for _ in range(n_features)]
        signal = sum(row[i] * true_weights[i % len(true_weights)] for i in range(n_features))
        signal += rng.gauss(0.0, noise_std)
        xs.append(row)
        ys.append(1 if signal >= 0.0 else 0)
    return xs, ys


def _sigmoid(z: float) -> float:
    """Numerically stable sigmoid activation."""
    clipped = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-clipped))


def fit_predict_logistic_gd(
    x_train: Sequence[Sequence[float]],
    y_train: Sequence[int],
    x_test: Sequence[Sequence[float]],
    lr: float = 0.15,
    epochs: int = 80,
) -> List[float]:
    """Train L2-regularized logistic regression via batch gradient descent."""
    n = len(x_train)
    d = len(x_train[0])
    weights = [0.0] * d
    bias = 0.0
    reg = 0.01

    for _ in range(epochs):
        grad_w = [0.0] * d
        grad_b = 0.0
        for row, label in zip(x_train, y_train):
            logit = bias + sum(w * x for w, x in zip(weights, row))
            err = _sigmoid(logit) - float(label)
            grad_b += err
            for j in range(d):
                grad_w[j] += err * row[j]
        bias -= lr * (grad_b / n)
        for j in range(d):
            weights[j] -= lr * ((grad_w[j] / n) + reg * weights[j])

    return [_sigmoid(bias + sum(w * x for w, x in zip(weights, row))) for row in x_test]


def fit_predict_nearest_centroid(
    x_train: Sequence[Sequence[float]],
    y_train: Sequence[int],
    x_test: Sequence[Sequence[float]],
) -> List[float]:
    """Nearest-centroid classifier converting distance margin to probability."""
    d = len(x_train[0])
    centroids = {0: [0.0] * d, 1: [0.0] * d}
    counts = {0: 0, 1: 0}
    for row, label in zip(x_train, y_train):
        counts[label] += 1
        for j in range(d):
            centroids[label][j] += row[j]
    for cls in (0, 1):
        denom = max(counts[cls], 1)
        centroids[cls] = [val / denom for val in centroids[cls]]

    probs: List[float] = []
    for row in x_test:
        d0 = sum((row[j] - centroids[0][j]) ** 2 for j in range(d))
        d1 = sum((row[j] - centroids[1][j]) ** 2 for j in range(d))
        probs.append(_sigmoid(d0 - d1))
    return probs


def _classification_metrics(y_true: Sequence[int], probs: Sequence[float]) -> Tuple[float, float, float]:
    """Compute accuracy, F1 score, and binary log loss."""
    tp = fp = fn = tn = 0
    loss_sum = 0.0
    eps = 1e-9
    for y, p in zip(y_true, probs):
        p_clip = max(eps, min(1.0 - eps, p))
        loss_sum += -(y * math.log(p_clip) + (1 - y) * math.log(1.0 - p_clip))
        pred = 1 if p >= 0.5 else 0
        if pred == 1 and y == 1:
            tp += 1
        elif pred == 1 and y == 0:
            fp += 1
        elif pred == 0 and y == 1:
            fn += 1
        else:
            tn += 1

    n = max(len(y_true), 1)
    acc = (tp + tn) / n
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return acc, f1, loss_sum / n


def run_ml_benchmark(seed: int = 42) -> List[MlBenchResult]:
    """Benchmark logistic regression and nearest-centroid baselines on synthetic data."""
    xs, ys = generate_binary_dataset(n_samples=320, n_features=4, noise_std=0.8, seed=seed)
    split = int(len(xs) * 0.75)
    x_train, x_test = xs[:split], xs[split:]
    y_train, y_test = ys[:split], ys[split:]

    runners = [
        ("logistic_gd", lambda: fit_predict_logistic_gd(x_train, y_train, x_test)),
        ("nearest_centroid", lambda: fit_predict_nearest_centroid(x_train, y_train, x_test)),
    ]

    results: List[MlBenchResult] = []
    for name, fn in runners:
        start = time.perf_counter()
        probs = fn()
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        acc, f1, ll = _classification_metrics(y_test, probs)
        results.append(
            MlBenchResult(
                model_name=name,
                dataset="synthetic_binary",
                accuracy=round(acc, 4),
                f1_score=round(f1, 4),
                log_loss=round(ll, 4),
                runtime_ms=round(elapsed_ms, 4),
            )
        )
    results.sort(key=lambda r: r.log_loss)
    return results
