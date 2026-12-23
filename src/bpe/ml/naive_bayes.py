"""Gaussian and Multinomial Naive Bayes classifiers."""

from __future__ import annotations

import math
from typing import Any, Sequence

from bpe.ml.base import (
    BaseEstimator,
    ModelMetadata,
    accuracy_score,
    validate_x,
    validate_xy,
)


def _log_softmax(log_scores: Sequence[float]) -> list[float]:
    max_s = max(log_scores)
    exps = [math.exp(s - max_s) for s in log_scores]
    denom = math.fsum(exps)
    return [e / denom for e in exps]


class GaussianNB(BaseEstimator):
    """Gaussian Naive Bayes classifier with variance smoothing."""

    def __init__(self, var_smoothing: float = 1e-9) -> None:
        super().__init__()
        if var_smoothing < 0.0:
            raise ValueError(f"var_smoothing must be >= 0, got {var_smoothing}")
        self.var_smoothing = var_smoothing
        self.classes_: tuple[Any, ...] = ()
        self.class_priors_: list[float] = []
        self.class_log_priors_: list[float] = []
        self.theta_: list[list[float]] = []
        self.var_: list[list[float]] = []

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[Any]) -> GaussianNB:
        x_mat, y_list = validate_xy(X, y)
        n = len(x_mat)
        p = len(x_mat[0])
        classes = tuple(sorted(set(y_list), key=lambda v: str(v)))
        if len(classes) < 1:
            raise ValueError("y must contain at least one class")

        # Global max feature variance used to scale smoothing like scikit-learn.
        global_means = [math.fsum(row[j] for row in x_mat) / n for j in range(p)]
        global_vars = [
            math.fsum((row[j] - global_means[j]) ** 2 for row in x_mat) / n for j in range(p)
        ]
        eps = self.var_smoothing * max(global_vars) if max(global_vars) > 0.0 else self.var_smoothing
        eps = max(eps, 1e-12)

        self.classes_ = classes
        self.n_features_in_ = p
        self.class_priors_ = []
        self.class_log_priors_ = []
        self.theta_ = []
        self.var_ = []

        for cls in classes:
            rows = [row for row, label in zip(x_mat, y_list) if label == cls]
            nc = len(rows)
            prior = nc / n
            means = [math.fsum(row[j] for row in rows) / nc for j in range(p)]
            variances = [
                math.fsum((row[j] - means[j]) ** 2 for row in rows) / nc + eps
                for j in range(p)
            ]
            self.class_priors_.append(prior)
            self.class_log_priors_.append(math.log(max(prior, 1e-12)))
            self.theta_.append(means)
            self.var_.append(variances)

        self.metadata_ = ModelMetadata(
            model_name="GaussianNB",
            task="classification",
            n_samples=n,
            n_features=p,
            params=self.get_params(),
            classes=self.classes_,
        )
        self._fitted = True
        return self

    def predict_log_joint(self, X: Sequence[Sequence[float]]) -> list[list[float]]:
        """Compute unnormalized log posterior scores ``log P(c) + log P(x|c)``."""
        self._require_fitted()
        x_mat = validate_x(X, expected_features=self.n_features_in_)
        two_pi = 2.0 * math.pi
        joint: list[list[float]] = []

        for row in x_mat:
            scores: list[float] = []
            for c_idx in range(len(self.classes_)):
                means = self.theta_[c_idx]
                variances = self.var_[c_idx]
                log_lik = -0.5 * math.fsum(
                    math.log(two_pi * v) + ((x - m) ** 2) / v
                    for x, m, v in zip(row, means, variances)
                )
                scores.append(self.class_log_priors_[c_idx] + log_lik)
            joint.append(scores)
        return joint

    def predict_proba(self, X: Sequence[Sequence[float]]) -> list[list[float]]:
        return [_log_softmax(scores) for scores in self.predict_log_joint(X)]

    def predict(self, X: Sequence[Sequence[float]]) -> list[Any]:
        joint = self.predict_log_joint(X)
        return [self.classes_[max(range(len(s)), key=lambda i: s[i])] for s in joint]

    def score(self, X: Sequence[Sequence[float]], y: Sequence[Any]) -> float:
        return accuracy_score(y, self.predict(X))


class MultinomialNB(BaseEstimator):
    """Multinomial Naive Bayes classifier for non-negative count/frequency features."""

    def __init__(self, alpha: float = 1.0, fit_prior: bool = True) -> None:
        super().__init__()
        if alpha < 0.0:
            raise ValueError(f"alpha must be >= 0, got {alpha}")
        self.alpha = alpha
        self.fit_prior = fit_prior

        self.classes_: tuple[Any, ...] = ()
        self.class_log_priors_: list[float] = []
        self.feature_log_prob_: list[list[float]] = []

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[Any]) -> MultinomialNB:
        x_mat, y_list = validate_xy(X, y)
        for r_idx, row in enumerate(x_mat):
            if any(v < 0.0 for v in row):
                raise ValueError(f"MultinomialNB requires non-negative features (row {r_idx})")

        n = len(x_mat)
        p = len(x_mat[0])
        classes = tuple(sorted(set(y_list), key=lambda v: str(v)))
        k = len(classes)

        self.classes_ = classes
        self.n_features_in_ = p
        self.class_log_priors_ = []
        self.feature_log_prob_ = []

        for cls in classes:
            rows = [row for row, label in zip(x_mat, y_list) if label == cls]
            if self.fit_prior:
                self.class_log_priors_.append(math.log(max(len(rows) / n, 1e-12)))
            else:
                self.class_log_priors_.append(-math.log(k))

            counts = [math.fsum(row[j] for row in rows) + self.alpha for j in range(p)]
            total = math.fsum(counts)
            if total <= 0.0:
                self.feature_log_prob_.append([-math.log(p)] * p)
            else:
                self.feature_log_prob_.append([math.log(max(c, 1e-12) / total) for c in counts])

        self.metadata_ = ModelMetadata(
            model_name="MultinomialNB",
            task="classification",
            n_samples=n,
            n_features=p,
            params=self.get_params(),
            classes=self.classes_,
        )
        self._fitted = True
        return self

    def predict_log_joint(self, X: Sequence[Sequence[float]]) -> list[list[float]]:
        """Compute unnormalized log posterior scores for each sample."""
        self._require_fitted()
        x_mat = validate_x(X, expected_features=self.n_features_in_)
        joint: list[list[float]] = []
        for row in x_mat:
            scores = [
                self.class_log_priors_[c_idx]
                + math.fsum(x * lp for x, lp in zip(row, self.feature_log_prob_[c_idx]))
                for c_idx in range(len(self.classes_))
            ]
            joint.append(scores)
        return joint

    def predict_proba(self, X: Sequence[Sequence[float]]) -> list[list[float]]:
        return [_log_softmax(scores) for scores in self.predict_log_joint(X)]

    def predict(self, X: Sequence[Sequence[float]]) -> list[Any]:
        joint = self.predict_log_joint(X)
        return [self.classes_[max(range(len(s)), key=lambda i: s[i])] for s in joint]

    def score(self, X: Sequence[Sequence[float]], y: Sequence[Any]) -> float:
        return accuracy_score(y, self.predict(X))
