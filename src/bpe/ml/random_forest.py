"""Random Forest bagging ensembles with out-of-bag (OOB) evaluation."""

from __future__ import annotations

import math
import random
from typing import Any, Sequence

from bpe.ml.base import (
    BaseEstimator,
    ModelMetadata,
    accuracy_score,
    r2_score,
    validate_x,
    validate_xy,
)
from bpe.ml.decision_tree import Criterion, DecisionTreeClassifier, DecisionTreeRegressor


class RandomForestRegressor(BaseEstimator):
    """Bootstrap-aggregated ensemble of CART regression trees."""

    def __init__(
        self,
        n_estimators: int = 25,
        max_depth: int | None = 8,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = "sqrt",
        bootstrap: bool = True,
        oob_score: bool = True,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if n_estimators < 1:
            raise ValueError(f"n_estimators must be >= 1, got {n_estimators}")
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.oob_score = oob_score
        self.seed = seed

        self.estimators_: list[DecisionTreeRegressor] = []
        self.feature_importances_: list[float] = []
        self.oob_score_: float | None = None

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> RandomForestRegressor:
        x_mat, y_vec = validate_xy(X, y, numeric_target=True)
        n = len(x_mat)
        p = len(x_mat[0])
        self.n_features_in_ = p
        rng = random.Random(self.seed)

        self.estimators_ = []
        imp_acc = [0.0] * p
        oob_sums = [0.0] * n
        oob_counts = [0] * n

        for idx in range(self.n_estimators):
            if self.bootstrap:
                sample_idxs = [rng.randint(0, n - 1) for _ in range(n)]
            else:
                sample_idxs = list(range(n))
            x_sub = [x_mat[i] for i in sample_idxs]
            y_sub = [y_vec[i] for i in sample_idxs]

            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                seed=rng.randint(0, 10**9) + idx,
            )
            tree.fit(x_sub, y_sub)
            self.estimators_.append(tree)

            for j in range(p):
                imp_acc[j] += tree.feature_importances_[j]

            if self.bootstrap and self.oob_score:
                in_bag = set(sample_idxs)
                oob_idxs = [i for i in range(n) if i not in in_bag]
                if oob_idxs:
                    preds = tree.predict([x_mat[i] for i in oob_idxs])
                    for i, pred in zip(oob_idxs, preds):
                        oob_sums[i] += pred
                        oob_counts[i] += 1

        self.feature_importances_ = [v / self.n_estimators for v in imp_acc]
        if self.bootstrap and self.oob_score:
            valid = [i for i in range(n) if oob_counts[i] > 0]
            if valid:
                self.oob_score_ = r2_score(
                    [y_vec[i] for i in valid],
                    [oob_sums[i] / oob_counts[i] for i in valid],
                )
            else:
                self.oob_score_ = None
        else:
            self.oob_score_ = None

        self.metadata_ = ModelMetadata(
            model_name="RandomForestRegressor",
            task="regression",
            n_samples=n,
            n_features=p,
            params=self.get_params(),
            extra={"oob_score": self.oob_score_},
        )
        self._fitted = True
        return self

    def predict(self, X: Sequence[Sequence[float]]) -> list[float]:
        self._require_fitted()
        x_mat = validate_x(X, expected_features=self.n_features_in_)
        totals = [0.0] * len(x_mat)
        for tree in self.estimators_:
            preds = tree.predict(x_mat)
            for i, val in enumerate(preds):
                totals[i] += val
        m = len(self.estimators_)
        return [t / m for t in totals]

    def score(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> float:
        return r2_score(y, self.predict(X))


class RandomForestClassifier(BaseEstimator):
    """Bootstrap-aggregated ensemble of CART classification trees."""

    def __init__(
        self,
        n_estimators: int = 25,
        criterion: Criterion = "gini",
        max_depth: int | None = 8,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = "sqrt",
        bootstrap: bool = True,
        oob_score: bool = True,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if n_estimators < 1:
            raise ValueError(f"n_estimators must be >= 1, got {n_estimators}")
        self.n_estimators = n_estimators
        self.criterion: Criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.oob_score = oob_score
        self.seed = seed

        self.classes_: tuple[Any, ...] = ()
        self.estimators_: list[DecisionTreeClassifier] = []
        self.feature_importances_: list[float] = []
        self.oob_score_: float | None = None

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[Any]) -> RandomForestClassifier:
        x_mat, y_list = validate_xy(X, y)
        n = len(x_mat)
        p = len(x_mat[0])
        classes = tuple(sorted(set(y_list), key=lambda v: str(v)))
        cls_to_idx = {c: i for i, c in enumerate(classes)}
        k = len(classes)

        self.classes_ = classes
        self.n_features_in_ = p
        rng = random.Random(self.seed)

        self.estimators_ = []
        imp_acc = [0.0] * p
        oob_votes = [[0.0] * k for _ in range(n)]
        oob_counts = [0] * n

        for idx in range(self.n_estimators):
            if self.bootstrap:
                sample_idxs = [rng.randint(0, n - 1) for _ in range(n)]
            else:
                sample_idxs = list(range(n))
            x_sub = [x_mat[i] for i in sample_idxs]
            y_sub = [y_list[i] for i in sample_idxs]

            tree = DecisionTreeClassifier(
                criterion=self.criterion,
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                seed=rng.randint(0, 10**9) + idx,
            )
            tree.fit(x_sub, y_sub)
            self.estimators_.append(tree)

            for j in range(p):
                imp_acc[j] += tree.feature_importances_[j]

            if self.bootstrap and self.oob_score:
                in_bag = set(sample_idxs)
                oob_idxs = [i for i in range(n) if i not in in_bag]
                if oob_idxs:
                    tree_probs = tree.predict_proba([x_mat[i] for i in oob_idxs])
                    for row_i, probs in zip(oob_idxs, tree_probs):
                        for local_c, label in enumerate(tree.classes_):
                            oob_votes[row_i][cls_to_idx[label]] += probs[local_c]
                        oob_counts[row_i] += 1

        self.feature_importances_ = [v / self.n_estimators for v in imp_acc]
        if self.bootstrap and self.oob_score:
            valid = [i for i in range(n) if oob_counts[i] > 0]
            if valid:
                oob_preds = [
                    self.classes_[max(range(k), key=lambda c: oob_votes[i][c])] for i in valid
                ]
                self.oob_score_ = accuracy_score([y_list[i] for i in valid], oob_preds)
            else:
                self.oob_score_ = None
        else:
            self.oob_score_ = None

        self.metadata_ = ModelMetadata(
            model_name="RandomForestClassifier",
            task="classification",
            n_samples=n,
            n_features=p,
            params=self.get_params(),
            classes=self.classes_,
            extra={"oob_score": self.oob_score_},
        )
        self._fitted = True
        return self

    def predict_proba(self, X: Sequence[Sequence[float]]) -> list[list[float]]:
        self._require_fitted()
        x_mat = validate_x(X, expected_features=self.n_features_in_)
        k = len(self.classes_)
        cls_to_idx = {c: i for i, c in enumerate(self.classes_)}
        totals = [[0.0] * k for _ in range(len(x_mat))]

        for tree in self.estimators_:
            tree_probs = tree.predict_proba(x_mat)
            for row_i, probs in enumerate(tree_probs):
                for local_c, label in enumerate(tree.classes_):
                    totals[row_i][cls_to_idx[label]] += probs[local_c]

        m = len(self.estimators_)
        return [[v / m for v in row] for row in totals]

    def predict(self, X: Sequence[Sequence[float]]) -> list[Any]:
        probs = self.predict_proba(X)
        return [self.classes_[max(range(len(p)), key=lambda i: p[i])] for p in probs]

    def score(self, X: Sequence[Sequence[float]], y: Sequence[Any]) -> float:
        return accuracy_score(y, self.predict(X))
