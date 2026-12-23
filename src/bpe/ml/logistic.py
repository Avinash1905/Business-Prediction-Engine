"""L2-regularized Logistic Regression for binary and OvR multiclass classification."""

from __future__ import annotations

import math
from typing import Any, Sequence

from bpe.ml.base import (
    BaseEstimator,
    Matrix,
    ModelMetadata,
    accuracy_score,
    validate_x,
    validate_xy,
)


def _sigmoid(z: float) -> float:
    """Numerically stable logistic sigmoid."""
    if z >= 0.0:
        ez = math.exp(-min(z, 60.0))
        return 1.0 / (1.0 + ez)
    ez = math.exp(max(z, -60.0))
    return ez / (1.0 + ez)


def _binary_log_loss(
    x_mat: Matrix,
    y_bin: Sequence[float],
    weights: Sequence[float],
    intercept: float,
    l2_reg: float,
) -> float:
    n = len(x_mat)
    eps = 1e-12
    total = 0.0
    for row, y in zip(x_mat, y_bin):
        z = intercept + math.fsum(w * v for w, v in zip(weights, row))
        p = max(eps, min(1.0 - eps, _sigmoid(z)))
        total -= y * math.log(p) + (1.0 - y) * math.log(1.0 - p)
    reg = 0.5 * l2_reg * math.fsum(w * w for w in weights)
    return (total + reg) / n


class LogisticRegression(BaseEstimator):
    """Regularized Logistic Regression supporting binary and One-vs-Rest multiclass."""

    def __init__(
        self,
        c: float = 1.0,
        learning_rate: float = 0.1,
        max_iter: int = 800,
        tol: float = 1e-6,
        fit_intercept: bool = True,
        standardize: bool = True,
    ) -> None:
        super().__init__()
        if c <= 0.0:
            raise ValueError(f"Inverse regularization strength c must be > 0, got {c}")
        if learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be > 0, got {learning_rate}")
        if max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {max_iter}")
        self.c = c
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol
        self.fit_intercept = fit_intercept
        self.standardize = standardize

        self.classes_: tuple[Any, ...] = ()
        self.coef_: list[list[float]] = []
        self.intercept_: list[float] = []
        self._means: list[float] = []
        self._stds: list[float] = []

    def _fit_scaler(self, x_mat: Matrix) -> Matrix:
        n = len(x_mat)
        p = len(x_mat[0])
        if not self.standardize:
            self._means = [0.0] * p
            self._stds = [1.0] * p
            return x_mat
        means = [math.fsum(row[j] for row in x_mat) / n for j in range(p)]
        stds: list[float] = []
        for j in range(p):
            var = math.fsum((row[j] - means[j]) ** 2 for row in x_mat) / n
            s = math.sqrt(var)
            stds.append(s if s > 1e-12 else 1.0)
        self._means = means
        self._stds = stds
        return [[(row[j] - means[j]) / stds[j] for j in range(p)] for row in x_mat]

    def _transform(self, x_mat: Matrix) -> Matrix:
        if not self.standardize:
            return x_mat
        return [
            [(row[j] - self._means[j]) / self._stds[j] for j in range(self.n_features_in_)]
            for row in x_mat
        ]

    def _fit_binary(self, x_mat: Matrix, y_bin: list[float]) -> tuple[list[float], float]:
        n = len(x_mat)
        p = len(x_mat[0])
        l2_reg = 1.0 / self.c
        w = [0.0] * p
        b = 0.0
        lr = self.learning_rate
        prev_loss = _binary_log_loss(x_mat, y_bin, w, b, l2_reg)

        for _ in range(self.max_iter):
            grad_w = [0.0] * p
            grad_b = 0.0
            for row, y in zip(x_mat, y_bin):
                z = b + math.fsum(wi * vi for wi, vi in zip(w, row))
                err = _sigmoid(z) - y
                grad_b += err
                for j in range(p):
                    grad_w[j] += err * row[j]

            for j in range(p):
                grad_w[j] = (grad_w[j] + l2_reg * w[j]) / n
            grad_b = grad_b / n if self.fit_intercept else 0.0

            grad_norm = math.sqrt(math.fsum(g * g for g in grad_w) + grad_b * grad_b)
            if grad_norm < self.tol:
                break

            cand_w = [wi - lr * gi for wi, gi in zip(w, grad_w)]
            cand_b = b - lr * grad_b
            cand_loss = _binary_log_loss(x_mat, y_bin, cand_w, cand_b, l2_reg)

            if cand_loss <= prev_loss:
                delta = prev_loss - cand_loss
                w, b, prev_loss = cand_w, cand_b, cand_loss
                lr = min(self.learning_rate * 5.0, lr * 1.05)
                if delta < self.tol * 1e-2:
                    break
            else:
                lr *= 0.5
                if lr < 1e-7:
                    break

        return w, b

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[Any]) -> LogisticRegression:
        x_raw, y_list = validate_xy(X, y)
        classes = tuple(sorted(set(y_list), key=lambda v: str(v)))
        if len(classes) < 2:
            raise ValueError(f"LogisticRegression requires at least 2 classes, got {len(classes)}")
        self.n_features_in_ = len(x_raw[0])
        self.classes_ = classes
        x_scaled = self._fit_scaler(x_raw)

        self.coef_ = []
        self.intercept_ = []
        if len(classes) == 2:
            pos_label = classes[1]
            y_bin = [1.0 if label == pos_label else 0.0 for label in y_list]
            w, b = self._fit_binary(x_scaled, y_bin)
            self.coef_.append(w)
            self.intercept_.append(b)
        else:
            for cls in classes:
                y_bin = [1.0 if label == cls else 0.0 for label in y_list]
                w, b = self._fit_binary(x_scaled, y_bin)
                self.coef_.append(w)
                self.intercept_.append(b)

        self.metadata_ = ModelMetadata(
            model_name="LogisticRegression",
            task="classification",
            n_samples=len(x_raw),
            n_features=self.n_features_in_,
            params=self.get_params(),
            classes=self.classes_,
        )
        self._fitted = True
        return self

    def decision_function(self, X: Sequence[Sequence[float]]) -> list[list[float]]:
        """Compute raw linear logits per row (single logit for binary, K logits for OvR)."""
        self._require_fitted()
        x_scaled = self._transform(validate_x(X, expected_features=self.n_features_in_))
        return [
            [
                b + math.fsum(wi * vi for wi, vi in zip(w, row))
                for w, b in zip(self.coef_, self.intercept_)
            ]
            for row in x_scaled
        ]

    def predict_proba(self, X: Sequence[Sequence[float]]) -> list[list[float]]:
        """Return normalized class probability distributions aligned to ``classes_``."""
        logits_all = self.decision_function(X)
        probs: list[list[float]] = []
        if len(self.classes_) == 2:
            for row_logits in logits_all:
                p_pos = _sigmoid(row_logits[0])
                probs.append([1.0 - p_pos, p_pos])
        else:
            for row_logits in logits_all:
                raw = [_sigmoid(z) for z in row_logits]
                total = math.fsum(raw)
                if total <= 1e-12:
                    probs.append([1.0 / len(raw)] * len(raw))
                else:
                    probs.append([p / total for p in raw])
        return probs

    def predict(self, X: Sequence[Sequence[float]]) -> list[Any]:
        probs = self.predict_proba(X)
        preds: list[Any] = []
        for row_p in probs:
            best_idx = max(range(len(row_p)), key=lambda i: row_p[i])
            preds.append(self.classes_[best_idx])
        return preds

    def score(self, X: Sequence[Sequence[float]], y: Sequence[Any]) -> float:
        return accuracy_score(y, self.predict(X))
