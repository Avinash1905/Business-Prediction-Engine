"""Gradient Boosted Decision Trees (GBDT) regressor and binary classifier."""

from __future__ import annotations

import math
import random
from typing import Any, Iterator, Literal, Sequence

from bpe.ml.base import (
    BaseEstimator,
    Matrix,
    ModelMetadata,
    accuracy_score,
    r2_score,
    validate_x,
    validate_xy,
)
from bpe.ml.decision_tree import DecisionTreeRegressor

RegressionLoss = Literal["squared_error", "huber"]


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-min(z, 60.0))
        return 1.0 / (1.0 + ez)
    ez = math.exp(max(z, -60.0))
    return ez / (1.0 + ez)


class GradientBoostingRegressor(BaseEstimator):
    """Additive gradient boosting over shallow CART regression trees."""

    def __init__(
        self,
        n_estimators: int = 40,
        learning_rate: float = 0.1,
        max_depth: int = 3,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        subsample: float = 1.0,
        loss: RegressionLoss = "squared_error",
        huber_delta: float = 1.0,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if n_estimators < 1:
            raise ValueError("n_estimators must be >= 1")
        if learning_rate <= 0.0:
            raise ValueError("learning_rate must be > 0")
        if not (0.1 <= subsample <= 1.0):
            raise ValueError("subsample must be in [0.1, 1.0]")
        if loss not in ("squared_error", "huber"):
            raise ValueError(f"Unsupported loss: {loss!r}")
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.loss: RegressionLoss = loss
        self.huber_delta = huber_delta
        self.seed = seed

        self.init_pred_: float = 0.0
        self.estimators_: list[DecisionTreeRegressor] = []
        self.feature_importances_: list[float] = []
        self.train_loss_: list[float] = []

    def _neg_gradient(self, y_vec: Sequence[float], preds: Sequence[float]) -> list[float]:
        if self.loss == "squared_error":
            return [y - p for y, p in zip(y_vec, preds)]
        delta = self.huber_delta
        grads: list[float] = []
        for y, p in zip(y_vec, preds):
            r = y - p
            if abs(r) <= delta:
                grads.append(r)
            else:
                grads.append(delta if r > 0.0 else -delta)
        return grads

    def _compute_loss(self, y_vec: Sequence[float], preds: Sequence[float]) -> float:
        n = len(y_vec)
        if self.loss == "squared_error":
            return math.fsum((y - p) ** 2 for y, p in zip(y_vec, preds)) / n
        delta = self.huber_delta
        total = 0.0
        for y, p in zip(y_vec, preds):
            ar = abs(y - p)
            if ar <= delta:
                total += 0.5 * ar * ar
            else:
                total += delta * (ar - 0.5 * delta)
        return total / n

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> GradientBoostingRegressor:
        x_mat, y_vec = validate_xy(X, y, numeric_target=True)
        n = len(x_mat)
        p = len(x_mat[0])
        self.n_features_in_ = p
        rng = random.Random(self.seed)

        self.init_pred_ = math.fsum(y_vec) / n
        preds = [self.init_pred_] * n
        self.estimators_ = []
        self.train_loss_ = []
        imp_acc = [0.0] * p
        sub_n = max(1, int(round(self.subsample * n)))

        for idx in range(self.n_estimators):
            residuals = self._neg_gradient(y_vec, preds)
            if self.subsample < 1.0:
                idxs = rng.sample(range(n), sub_n)
            else:
                idxs = list(range(n))

            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                seed=rng.randint(0, 10**9) + idx,
            )
            tree.fit([x_mat[i] for i in idxs], [residuals[i] for i in idxs])
            update = tree.predict(x_mat)
            for i in range(n):
                preds[i] += self.learning_rate * update[i]
            self.estimators_.append(tree)
            self.train_loss_.append(self._compute_loss(y_vec, preds))
            for j in range(p):
                imp_acc[j] += tree.feature_importances_[j]

        total_imp = math.fsum(imp_acc)
        self.feature_importances_ = (
            [v / total_imp for v in imp_acc] if total_imp > 1e-12 else [0.0] * p
        )
        self.metadata_ = ModelMetadata(
            model_name="GradientBoostingRegressor",
            task="regression",
            n_samples=n,
            n_features=p,
            params=self.get_params(),
        )
        self._fitted = True
        return self

    def staged_predict(self, X: Sequence[Sequence[float]]) -> Iterator[list[float]]:
        """Yield cumulative predictions after each boosting iteration."""
        self._require_fitted()
        x_mat = validate_x(X, expected_features=self.n_features_in_)
        preds = [self.init_pred_] * len(x_mat)
        for tree in self.estimators_:
            step = tree.predict(x_mat)
            preds = [p + self.learning_rate * s for p, s in zip(preds, step)]
            yield list(preds)

    def predict(self, X: Sequence[Sequence[float]]) -> list[float]:
        last: list[float] = []
        for stage in self.staged_predict(X):
            last = stage
        return last

    def score(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> float:
        return r2_score(y, self.predict(X))


class GradientBoostingClassifier(BaseEstimator):
    """Binary gradient boosting classifier optimizing logistic deviance loss."""

    def __init__(
        self,
        n_estimators: int = 40,
        learning_rate: float = 0.1,
        max_depth: int = 3,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        subsample: float = 1.0,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if n_estimators < 1:
            raise ValueError("n_estimators must be >= 1")
        if learning_rate <= 0.0:
            raise ValueError("learning_rate must be > 0")
        if not (0.1 <= subsample <= 1.0):
            raise ValueError("subsample must be in [0.1, 1.0]")
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.seed = seed

        self.classes_: tuple[Any, ...] = ()
        self.init_logit_: float = 0.0
        self.estimators_: list[DecisionTreeRegressor] = []
        self.feature_importances_: list[float] = []

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[Any]) -> GradientBoostingClassifier:
        x_mat, y_list = validate_xy(X, y)
        classes = tuple(sorted(set(y_list), key=lambda v: str(v)))
        if len(classes) != 2:
            raise ValueError(
                f"GradientBoostingClassifier currently supports binary targets, got {len(classes)}"
            )
        pos_label = classes[1]
        y_bin = [1.0 if label == pos_label else 0.0 for label in y_list]

        n = len(x_mat)
        p = len(x_mat[0])
        self.classes_ = classes
        self.n_features_in_ = p
        rng = random.Random(self.seed)

        pos_rate = max(1e-6, min(1.0 - 1e-6, math.fsum(y_bin) / n))
        self.init_logit_ = math.log(pos_rate / (1.0 - pos_rate))
        logits = [self.init_logit_] * n
        self.estimators_ = []
        imp_acc = [0.0] * p
        sub_n = max(1, int(round(self.subsample * n)))

        for idx in range(self.n_estimators):
            residuals = [yi - _sigmoid(z) for yi, z in zip(y_bin, logits)]
            if self.subsample < 1.0:
                idxs = rng.sample(range(n), sub_n)
            else:
                idxs = list(range(n))

            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                seed=rng.randint(0, 10**9) + idx,
            )
            tree.fit([x_mat[i] for i in idxs], [residuals[i] for i in idxs])
            update = tree.predict(x_mat)
            # Newton-style variance scaling improves probability calibration per step.
            for i in range(n):
                prob = _sigmoid(logits[i])
                denom = max(0.1, prob * (1.0 - prob))
                logits[i] += self.learning_rate * (update[i] / denom)
            self.estimators_.append(tree)
            for j in range(p):
                imp_acc[j] += tree.feature_importances_[j]

        total_imp = math.fsum(imp_acc)
        self.feature_importances_ = (
            [v / total_imp for v in imp_acc] if total_imp > 1e-12 else [0.0] * p
        )
        self.metadata_ = ModelMetadata(
            model_name="GradientBoostingClassifier",
            task="classification",
            n_samples=n,
            n_features=p,
            params=self.get_params(),
            classes=self.classes_,
        )
        self._fitted = True
        return self

    def predict_proba(self, X: Sequence[Sequence[float]]) -> list[list[float]]:
        self._require_fitted()
        x_mat = validate_x(X, expected_features=self.n_features_in_)
        logits = [self.init_logit_] * len(x_mat)
        for tree in self.estimators_:
            update = tree.predict(x_mat)
            for i in range(len(x_mat)):
                prob = _sigmoid(logits[i])
                denom = max(0.1, prob * (1.0 - prob))
                logits[i] += self.learning_rate * (update[i] / denom)
        return [[1.0 - _sigmoid(z), _sigmoid(z)] for z in logits]

    def predict(self, X: Sequence[Sequence[float]]) -> list[Any]:
        probs = self.predict_proba(X)
        return [self.classes_[1] if p[1] >= 0.5 else self.classes_[0] for p in probs]

    def score(self, X: Sequence[Sequence[float]], y: Sequence[Any]) -> float:
        return accuracy_score(y, self.predict(X))
