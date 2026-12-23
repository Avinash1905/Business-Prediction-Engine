"""Voting, blending, and K-fold stacking meta-ensembles."""

from __future__ import annotations

import copy
import math
import random
from collections import Counter
from typing import Any, Literal, Sequence

from bpe.ml.base import (
    BaseEstimator,
    Matrix,
    ModelMetadata,
    accuracy_score,
    r2_score,
    train_test_split,
    validate_x,
    validate_xy,
)
from bpe.ml.linear import RidgeRegression
from bpe.ml.logistic import LogisticRegression

VotingMode = Literal["hard", "soft"]


def _normalize_weights(n: int, weights: Sequence[float] | None) -> list[float]:
    if weights is None:
        return [1.0 / n] * n
    if len(weights) != n:
        raise ValueError(f"Expected {n} weights, got {len(weights)}")
    vals = [float(w) for w in weights]
    if any(w < 0.0 or not math.isfinite(w) for w in vals):
        raise ValueError("weights must be finite and non-negative")
    total = math.fsum(vals)
    if total <= 0.0:
        raise ValueError("sum of weights must be strictly positive")
    return [w / total for w in vals]


def _kfold_indices(n: int, n_folds: int, shuffle: bool, seed: int) -> list[tuple[list[int], list[int]]]:
    if n_folds < 2 or n_folds > n:
        raise ValueError(f"n_folds must be between 2 and {n}, got {n_folds}")
    idxs = list(range(n))
    if shuffle:
        random.Random(seed).shuffle(idxs)
    folds: list[list[int]] = [[] for _ in range(n_folds)]
    for pos, idx in enumerate(idxs):
        folds[pos % n_folds].append(idx)
    splits: list[tuple[list[int], list[int]]] = []
    for f in range(n_folds):
        val = folds[f]
        train = [idx for j in range(n_folds) if j != f for idx in folds[j]]
        splits.append((train, val))
    return splits


class VotingRegressor(BaseEstimator):
    """Weighted average ensemble over heterogeneous base regressors."""

    def __init__(
        self,
        estimators: Sequence[tuple[str, Any]],
        weights: Sequence[float] | None = None,
    ) -> None:
        super().__init__()
        if not estimators:
            raise ValueError("estimators must be non-empty")
        self.estimators = list(estimators)
        self.weights = list(weights) if weights is not None else None
        self.fitted_estimators_: list[tuple[str, Any]] = []
        self._norm_weights: list[float] = []

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> VotingRegressor:
        x_mat, y_vec = validate_xy(X, y, numeric_target=True)
        self._norm_weights = _normalize_weights(len(self.estimators), self.weights)
        self.n_features_in_ = len(x_mat[0])
        self.fitted_estimators_ = []
        for name, est in self.estimators:
            clone = copy.deepcopy(est)
            clone.fit(x_mat, y_vec)
            self.fitted_estimators_.append((name, clone))
        self.metadata_ = ModelMetadata(
            model_name="VotingRegressor",
            task="regression",
            n_samples=len(x_mat),
            n_features=self.n_features_in_,
            params={"estimator_names": [n for n, _ in self.estimators]},
        )
        self._fitted = True
        return self

    def predict(self, X: Sequence[Sequence[float]]) -> list[float]:
        self._require_fitted()
        x_mat = validate_x(X, expected_features=self.n_features_in_)
        totals = [0.0] * len(x_mat)
        for (_, est), w in zip(self.fitted_estimators_, self._norm_weights):
            preds = est.predict(x_mat)
            for i, p in enumerate(preds):
                totals[i] += w * p
        return totals

    def score(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> float:
        return r2_score(y, self.predict(X))


class VotingClassifier(BaseEstimator):
    """Hard or soft weighted voting ensemble over heterogeneous classifiers."""

    def __init__(
        self,
        estimators: Sequence[tuple[str, Any]],
        voting: VotingMode = "soft",
        weights: Sequence[float] | None = None,
    ) -> None:
        super().__init__()
        if not estimators:
            raise ValueError("estimators must be non-empty")
        if voting not in ("hard", "soft"):
            raise ValueError(f"voting must be 'hard' or 'soft', got {voting!r}")
        self.estimators = list(estimators)
        self.voting: VotingMode = voting
        self.weights = list(weights) if weights is not None else None
        self.classes_: tuple[Any, ...] = ()
        self.fitted_estimators_: list[tuple[str, Any]] = []
        self._norm_weights: list[float] = []

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[Any]) -> VotingClassifier:
        x_mat, y_list = validate_xy(X, y)
        self._norm_weights = _normalize_weights(len(self.estimators), self.weights)
        self.classes_ = tuple(sorted(set(y_list), key=lambda v: str(v)))
        self.n_features_in_ = len(x_mat[0])
        self.fitted_estimators_ = []
        for name, est in self.estimators:
            clone = copy.deepcopy(est)
            clone.fit(x_mat, y_list)
            self.fitted_estimators_.append((name, clone))
        self.metadata_ = ModelMetadata(
            model_name="VotingClassifier",
            task="classification",
            n_samples=len(x_mat),
            n_features=self.n_features_in_,
            params={"voting": self.voting, "estimator_names": [n for n, _ in self.estimators]},
            classes=self.classes_,
        )
        self._fitted = True
        return self

    def predict_proba(self, X: Sequence[Sequence[float]]) -> list[list[float]]:
        self._require_fitted()
        if self.voting != "soft":
            raise AttributeError("predict_proba is only available when voting='soft'")
        x_mat = validate_x(X, expected_features=self.n_features_in_)
        k = len(self.classes_)
        cls_to_idx = {c: i for i, c in enumerate(self.classes_)}
        totals = [[0.0] * k for _ in range(len(x_mat))]
        for (_, est), w in zip(self.fitted_estimators_, self._norm_weights):
            probs = est.predict_proba(x_mat)
            est_classes = getattr(est, "classes_", self.classes_)
            for row_i, row_p in enumerate(probs):
                for local_c, label in enumerate(est_classes):
                    totals[row_i][cls_to_idx[label]] += w * row_p[local_c]
        return totals

    def predict(self, X: Sequence[Sequence[float]]) -> list[Any]:
        self._require_fitted()
        if self.voting == "soft":
            probs = self.predict_proba(X)
            return [self.classes_[max(range(len(p)), key=lambda i: p[i])] for p in probs]
        x_mat = validate_x(X, expected_features=self.n_features_in_)
        all_preds = [est.predict(x_mat) for _, est in self.fitted_estimators_]
        results: list[Any] = []
        for i in range(len(x_mat)):
            ballot: Counter[Any] = Counter()
            for est_idx, preds in enumerate(all_preds):
                ballot[preds[i]] += self._norm_weights[est_idx]
            results.append(ballot.most_common(1)[0][0])
        return results

    def score(self, X: Sequence[Sequence[float]], y: Sequence[Any]) -> float:
        return accuracy_score(y, self.predict(X))


class BlendingRegressor(BaseEstimator):
    """Two-stage holdout blending ensemble for regression tasks."""

    def __init__(
        self,
        estimators: Sequence[tuple[str, Any]],
        meta_estimator: Any | None = None,
        holdout_size: float = 0.25,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if not estimators:
            raise ValueError("estimators must be non-empty")
        self.estimators = list(estimators)
        self.meta_estimator = meta_estimator
        self.holdout_size = holdout_size
        self.seed = seed
        self.fitted_estimators_: list[tuple[str, Any]] = []
        self.meta_estimator_: Any = None

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> BlendingRegressor:
        x_mat, y_vec = validate_xy(X, y, numeric_target=True)
        x_tr, x_val, y_tr, y_val = train_test_split(
            x_mat, y_vec, test_size=self.holdout_size, shuffle=True, seed=self.seed
        )
        self.n_features_in_ = len(x_mat[0])

        meta_x: Matrix = [[] for _ in range(len(x_val))]
        temp_models: list[tuple[str, Any]] = []
        for name, est in self.estimators:
            clone = copy.deepcopy(est)
            clone.fit(x_tr, y_tr)
            preds = clone.predict(x_val)
            for i, val in enumerate(preds):
                meta_x[i].append(val)
            temp_models.append((name, clone))

        meta = copy.deepcopy(self.meta_estimator) if self.meta_estimator is not None else RidgeRegression(alpha=1.0)
        meta.fit(meta_x, y_val)
        self.meta_estimator_ = meta

        # Refit base estimators on all training data for final inference.
        self.fitted_estimators_ = []
        for name, est in self.estimators:
            clone = copy.deepcopy(est)
            clone.fit(x_mat, y_vec)
            self.fitted_estimators_.append((name, clone))

        self.metadata_ = ModelMetadata(
            model_name="BlendingRegressor",
            task="regression",
            n_samples=len(x_mat),
            n_features=self.n_features_in_,
            params={"estimator_names": [n for n, _ in self.estimators], "holdout_size": self.holdout_size},
        )
        self._fitted = True
        return self

    def predict(self, X: Sequence[Sequence[float]]) -> list[float]:
        self._require_fitted()
        x_mat = validate_x(X, expected_features=self.n_features_in_)
        meta_x: Matrix = [[] for _ in range(len(x_mat))]
        for _, est in self.fitted_estimators_:
            preds = est.predict(x_mat)
            for i, val in enumerate(preds):
                meta_x[i].append(val)
        return self.meta_estimator_.predict(meta_x)

    def score(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> float:
        return r2_score(y, self.predict(X))


class StackingRegressor(BaseEstimator):
    """K-fold out-of-fold stacking ensemble for regression."""

    def __init__(
        self,
        estimators: Sequence[tuple[str, Any]],
        final_estimator: Any | None = None,
        n_folds: int = 5,
        passthrough: bool = False,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if not estimators:
            raise ValueError("estimators must be non-empty")
        self.estimators = list(estimators)
        self.final_estimator = final_estimator
        self.n_folds = n_folds
        self.passthrough = passthrough
        self.seed = seed
        self.fitted_estimators_: list[tuple[str, Any]] = []
        self.final_estimator_: Any = None

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> StackingRegressor:
        x_mat, y_vec = validate_xy(X, y, numeric_target=True)
        n = len(x_mat)
        m = len(self.estimators)
        self.n_features_in_ = len(x_mat[0])

        splits = _kfold_indices(n, self.n_folds, shuffle=True, seed=self.seed)
        oof_meta: Matrix = [[0.0] * m for _ in range(n)]

        for est_idx, (_, est) in enumerate(self.estimators):
            for tr_idx, val_idx in splits:
                clone = copy.deepcopy(est)
                clone.fit([x_mat[i] for i in tr_idx], [y_vec[i] for i in tr_idx])
                preds = clone.predict([x_mat[i] for i in val_idx])
                for row_i, val in zip(val_idx, preds):
                    oof_meta[row_i][est_idx] = val

        if self.passthrough:
            meta_x = [oof_meta[i] + x_mat[i] for i in range(n)]
        else:
            meta_x = oof_meta

        meta = copy.deepcopy(self.final_estimator) if self.final_estimator is not None else RidgeRegression(alpha=1.0)
        meta.fit(meta_x, y_vec)
        self.final_estimator_ = meta

        self.fitted_estimators_ = []
        for name, est in self.estimators:
            clone = copy.deepcopy(est)
            clone.fit(x_mat, y_vec)
            self.fitted_estimators_.append((name, clone))

        self.metadata_ = ModelMetadata(
            model_name="StackingRegressor",
            task="regression",
            n_samples=n,
            n_features=self.n_features_in_,
            params={"n_folds": self.n_folds, "passthrough": self.passthrough},
        )
        self._fitted = True
        return self

    def predict(self, X: Sequence[Sequence[float]]) -> list[float]:
        self._require_fitted()
        x_mat = validate_x(X, expected_features=self.n_features_in_)
        base_meta: Matrix = [[] for _ in range(len(x_mat))]
        for _, est in self.fitted_estimators_:
            preds = est.predict(x_mat)
            for i, val in enumerate(preds):
                base_meta[i].append(val)
        meta_x = (
            [base_meta[i] + x_mat[i] for i in range(len(x_mat))] if self.passthrough else base_meta
        )
        return self.final_estimator_.predict(meta_x)

    def score(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> float:
        return r2_score(y, self.predict(X))


class StackingClassifier(BaseEstimator):
    """K-fold out-of-fold probability stacking ensemble for classification."""

    def __init__(
        self,
        estimators: Sequence[tuple[str, Any]],
        final_estimator: Any | None = None,
        n_folds: int = 5,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if not estimators:
            raise ValueError("estimators must be non-empty")
        self.estimators = list(estimators)
        self.final_estimator = final_estimator
        self.n_folds = n_folds
        self.seed = seed
        self.classes_: tuple[Any, ...] = ()
        self.fitted_estimators_: list[tuple[str, Any]] = []
        self.final_estimator_: Any = None

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[Any]) -> StackingClassifier:
        x_mat, y_list = validate_xy(X, y)
        n = len(x_mat)
        self.classes_ = tuple(sorted(set(y_list), key=lambda v: str(v)))
        k = len(self.classes_)
        cls_to_idx = {c: i for i, c in enumerate(self.classes_)}
        self.n_features_in_ = len(x_mat[0])

        splits = _kfold_indices(n, self.n_folds, shuffle=True, seed=self.seed)
        m = len(self.estimators)
        oof_meta: Matrix = [[0.0] * (m * k) for _ in range(n)]

        for est_idx, (_, est) in enumerate(self.estimators):
            offset = est_idx * k
            for tr_idx, val_idx in splits:
                clone = copy.deepcopy(est)
                clone.fit([x_mat[i] for i in tr_idx], [y_list[i] for i in tr_idx])
                probs = clone.predict_proba([x_mat[i] for i in val_idx])
                est_classes = getattr(clone, "classes_", self.classes_)
                for row_i, row_p in zip(val_idx, probs):
                    for local_c, label in enumerate(est_classes):
                        oof_meta[row_i][offset + cls_to_idx[label]] = row_p[local_c]

        meta = (
            copy.deepcopy(self.final_estimator)
            if self.final_estimator is not None
            else LogisticRegression(c=1.0)
        )
        meta.fit(oof_meta, y_list)
        self.final_estimator_ = meta

        self.fitted_estimators_ = []
        for name, est in self.estimators:
            clone = copy.deepcopy(est)
            clone.fit(x_mat, y_list)
            self.fitted_estimators_.append((name, clone))

        self.metadata_ = ModelMetadata(
            model_name="StackingClassifier",
            task="classification",
            n_samples=n,
            n_features=self.n_features_in_,
            params={"n_folds": self.n_folds},
            classes=self.classes_,
        )
        self._fitted = True
        return self

    def _meta_features(self, x_mat: Matrix) -> Matrix:
        k = len(self.classes_)
        cls_to_idx = {c: i for i, c in enumerate(self.classes_)}
        meta_x: Matrix = [[] for _ in range(len(x_mat))]
        for _, est in self.fitted_estimators_:
            probs = est.predict_proba(x_mat)
            est_classes = getattr(est, "classes_", self.classes_)
            for row_i, row_p in enumerate(probs):
                aligned = [0.0] * k
                for local_c, label in enumerate(est_classes):
                    aligned[cls_to_idx[label]] = row_p[local_c]
                meta_x[row_i].extend(aligned)
        return meta_x

    def predict_proba(self, X: Sequence[Sequence[float]]) -> list[list[float]]:
        self._require_fitted()
        x_mat = validate_x(X, expected_features=self.n_features_in_)
        return self.final_estimator_.predict_proba(self._meta_features(x_mat))

    def predict(self, X: Sequence[Sequence[float]]) -> list[Any]:
        self._require_fitted()
        x_mat = validate_x(X, expected_features=self.n_features_in_)
        return self.final_estimator_.predict(self._meta_features(x_mat))

    def score(self, X: Sequence[Sequence[float]], y: Sequence[Any]) -> float:
        return accuracy_score(y, self.predict(X))
