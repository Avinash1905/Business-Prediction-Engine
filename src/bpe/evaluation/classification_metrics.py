"""Binary classification metrics, curves, and threshold selection."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Sequence, Tuple


def _validate_binary(
    y_true: Sequence[int],
    y_score: Sequence[float],
) -> Tuple[List[int], List[float]]:
    if len(y_true) == 0:
        raise ValueError("Input sequences must not be empty.")
    if len(y_true) != len(y_score):
        raise ValueError("y_true and y_score must have equal length.")
    labels: List[int] = []
    scores: List[float] = []
    for idx, (yt, ys) in enumerate(zip(y_true, y_score)):
        if yt not in (0, 1):
            raise ValueError(f"Binary label must be 0 or 1 at index {idx}, got {yt}.")
        sf = float(ys)
        if not math.isfinite(sf):
            raise ValueError(f"Non-finite score at index {idx}.")
        labels.append(int(yt))
        scores.append(sf)
    return labels, scores


@dataclass(frozen=True)
class ConfusionMatrix:
    """Binary confusion matrix counts and derived scalar metrics."""

    tp: int
    fp: int
    tn: int
    fn: int

    @property
    def total(self) -> int:
        return self.tp + self.fp + self.tn + self.fn

    @property
    def accuracy(self) -> float:
        return (self.tp + self.tn) / self.total if self.total else 0.0

    @property
    def precision(self) -> float:
        denom = self.tp + self.fp
        return self.tp / denom if denom else 0.0

    @property
    def recall(self) -> float:
        denom = self.tp + self.fn
        return self.tp / denom if denom else 0.0

    @property
    def specificity(self) -> float:
        denom = self.tn + self.fp
        return self.tn / denom if denom else 0.0

    @property
    def false_positive_rate(self) -> float:
        return 1.0 - self.specificity

    @property
    def balanced_accuracy(self) -> float:
        return 0.5 * (self.recall + self.specificity)

    def f_beta(self, beta: float = 1.0) -> float:
        if beta <= 0.0:
            raise ValueError("beta must be strictly positive.")
        p, r = self.precision, self.recall
        b2 = beta * beta
        denom = b2 * p + r
        return (1.0 + b2) * p * r / denom if denom else 0.0

    @property
    def f1(self) -> float:
        return self.f_beta(1.0)

    @property
    def mcc(self) -> float:
        num = self.tp * self.tn - self.fp * self.fn
        denom_sq = (
            (self.tp + self.fp)
            * (self.tp + self.fn)
            * (self.tn + self.fp)
            * (self.tn + self.fn)
        )
        return num / math.sqrt(denom_sq) if denom_sq > 0 else 0.0

    @property
    def cohen_kappa(self) -> float:
        if self.total == 0:
            return 0.0
        po = self.accuracy
        pe = (
            (self.tp + self.fp) * (self.tp + self.fn)
            + (self.fn + self.tn) * (self.fp + self.tn)
        ) / (self.total * self.total)
        if pe >= 1.0:
            return 1.0 if po == 1.0 else 0.0
        return (po - pe) / (1.0 - pe)

    def to_dict(self) -> Dict[str, float]:
        return {
            "tp": float(self.tp),
            "fp": float(self.fp),
            "tn": float(self.tn),
            "fn": float(self.fn),
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "specificity": self.specificity,
            "balanced_accuracy": self.balanced_accuracy,
            "f1": self.f1,
            "mcc": self.mcc,
            "cohen_kappa": self.cohen_kappa,
        }


def confusion_matrix(
    y_true: Sequence[int],
    y_score: Sequence[float],
    threshold: float = 0.5,
) -> ConfusionMatrix:
    """Compute a binary confusion matrix at the provided score threshold."""
    labels, scores = _validate_binary(y_true, y_score)
    tp = fp = tn = fn = 0
    for yt, ys in zip(labels, scores):
        pred = 1 if ys >= threshold else 0
        if pred == 1 and yt == 1:
            tp += 1
        elif pred == 1 and yt == 0:
            fp += 1
        elif pred == 0 and yt == 0:
            tn += 1
        else:
            fn += 1
    return ConfusionMatrix(tp=tp, fp=fp, tn=tn, fn=fn)


def roc_curve(
    y_true: Sequence[int],
    y_score: Sequence[float],
) -> Tuple[List[float], List[float], List[float]]:
    """Compute ROC curve (fpr, tpr, thresholds) handling tied scores properly."""
    labels, scores = _validate_binary(y_true, y_score)
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC curve requires both positive and negative examples.")

    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    fpr = [0.0]
    tpr = [0.0]
    thresholds = [math.inf]

    tp = fp = 0
    i = 0
    while i < len(order):
        score_val = scores[order[i]]
        while i < len(order) and scores[order[i]] == score_val:
            if labels[order[i]] == 1:
                tp += 1
            else:
                fp += 1
            i += 1
        fpr.append(fp / n_neg)
        tpr.append(tp / n_pos)
        thresholds.append(score_val)
    return fpr, tpr, thresholds


def _trapezoid(x: Sequence[float], y: Sequence[float]) -> float:
    return sum(
        0.5 * (y[i] + y[i - 1]) * (x[i] - x[i - 1]) for i in range(1, len(x))
    )


def roc_auc_score(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Compute exact tie-aware ROC-AUC via the trapezoidal rule."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return _trapezoid(fpr, tpr)


def precision_recall_curve(
    y_true: Sequence[int],
    y_score: Sequence[float],
) -> Tuple[List[float], List[float], List[float]]:
    """Compute precision-recall curve (precision, recall, thresholds)."""
    labels, scores = _validate_binary(y_true, y_score)
    n_pos = sum(labels)
    if n_pos == 0:
        raise ValueError("Precision-recall curve requires at least one positive example.")

    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    precisions = [1.0]
    recalls = [0.0]
    thresholds: List[float] = []

    tp = fp = 0
    i = 0
    while i < len(order):
        score_val = scores[order[i]]
        while i < len(order) and scores[order[i]] == score_val:
            if labels[order[i]] == 1:
                tp += 1
            else:
                fp += 1
            i += 1
        precisions.append(tp / (tp + fp))
        recalls.append(tp / n_pos)
        thresholds.append(score_val)
    return precisions, recalls, thresholds


def average_precision_score(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Compute Average Precision (step-integrated PR-AUC)."""
    precisions, recalls, _ = precision_recall_curve(y_true, y_score)
    return sum(
        (recalls[i] - recalls[i - 1]) * precisions[i] for i in range(1, len(recalls))
    )


def pr_auc_trapezoid(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Compute trapezoidal area under the precision-recall curve."""
    precisions, recalls, _ = precision_recall_curve(y_true, y_score)
    return _trapezoid(recalls, precisions)


def log_loss(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    epsilon: float = 1e-15,
) -> float:
    """Compute binary cross-entropy (log-loss) with probability clipping."""
    if not (0.0 < epsilon < 0.5):
        raise ValueError("epsilon must lie in (0, 0.5).")
    labels, probs = _validate_binary(y_true, y_prob)
    total = 0.0
    for yt, p in zip(labels, probs):
        p_clip = min(max(p, epsilon), 1.0 - epsilon)
        total -= yt * math.log(p_clip) + (1 - yt) * math.log(1.0 - p_clip)
    return total / len(labels)


def brier_score(y_true: Sequence[int], y_prob: Sequence[float]) -> float:
    """Compute Brier score (mean squared error of predicted probabilities)."""
    labels, probs = _validate_binary(y_true, y_prob)
    return sum((p - yt) ** 2 for yt, p in zip(labels, probs)) / len(labels)


def find_optimal_threshold(
    y_true: Sequence[int],
    y_score: Sequence[float],
    strategy: str = "f1",
    fp_cost: float = 1.0,
    fn_cost: float = 1.0,
) -> Tuple[float, float]:
    """Find the best decision threshold using 'f1', 'youden', or 'cost' strategy."""
    labels, scores = _validate_binary(y_true, y_score)
    candidates = sorted(set(scores))
    best_threshold = 0.5
    best_metric = -math.inf if strategy != "cost" else math.inf

    for thr in candidates:
        cm = confusion_matrix(labels, scores, threshold=thr)
        if strategy == "f1":
            val = cm.f1
            if val > best_metric:
                best_metric, best_threshold = val, thr
        elif strategy == "youden":
            val = cm.recall + cm.specificity - 1.0
            if val > best_metric:
                best_metric, best_threshold = val, thr
        elif strategy == "cost":
            val = (cm.fp * fp_cost + cm.fn * fn_cost) / cm.total
            if val < best_metric:
                best_metric, best_threshold = val, thr
        else:
            raise ValueError(f"Unsupported strategy: {strategy!r}.")
    return best_threshold, best_metric


@dataclass(frozen=True)
class ClassificationReport:
    """Aggregate binary classification performance report."""

    n_samples: int
    prevalence: float
    threshold: float
    confusion: ConfusionMatrix
    roc_auc: float
    pr_auc: float
    log_loss: float
    brier_score: float

    def to_dict(self) -> Dict[str, object]:
        payload = asdict(self)
        payload["confusion"] = self.confusion.to_dict()
        return payload


def evaluate_classification(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    threshold: float = 0.5,
) -> ClassificationReport:
    """Compute a complete binary classification evaluation report."""
    labels, probs = _validate_binary(y_true, y_prob)
    cm = confusion_matrix(labels, probs, threshold=threshold)
    return ClassificationReport(
        n_samples=len(labels),
        prevalence=sum(labels) / len(labels),
        threshold=threshold,
        confusion=cm,
        roc_auc=roc_auc_score(labels, probs),
        pr_auc=average_precision_score(labels, probs),
        log_loss=log_loss(labels, probs),
        brier_score=brier_score(labels, probs),
    )
