"""CART decision tree regressor and classifier."""

from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass
from typing import Any, Literal, Sequence

from bpe.ml.base import (
    BaseEstimator,
    Matrix,
    ModelMetadata,
    accuracy_score,
    r2_score,
    validate_x,
    validate_xy,
)

Criterion = Literal["gini", "entropy"]


@dataclass
class _TreeNode:
    feature_index: int | None = None
    threshold: float | None = None
    left: _TreeNode | None = None
    right: _TreeNode | None = None
    value: float | None = None
    proba: list[float] | None = None
    n_samples: int = 0

    @property
    def is_leaf(self) -> bool:
        return self.feature_index is None


def _mse(values: Sequence[float]) -> float:
    n = len(values)
    if n == 0:
        return 0.0
    mean = math.fsum(values) / n
    return math.fsum((v - mean) ** 2 for v in values) / n


def _impurity(counts: dict[int, int], total: int, criterion: Criterion) -> float:
    if total == 0:
        return 0.0
    if criterion == "gini":
        return 1.0 - math.fsum((c / total) ** 2 for c in counts.values())
    score = 0.0
    for c in counts.values():
        if c > 0:
            p = c / total
            score -= p * math.log2(p)
    return score


def _select_feature_indices(
    n_features: int, max_features: int | float | str | None, rng: random.Random
) -> list[int]:
    if max_features is None:
        return list(range(n_features))
    if isinstance(max_features, str):
        if max_features == "sqrt":
            k = max(1, int(math.sqrt(n_features)))
        elif max_features == "log2":
            k = max(1, int(math.log2(n_features)))
        else:
            raise ValueError(f"Unsupported max_features string: {max_features!r}")
    elif isinstance(max_features, float):
        k = max(1, min(n_features, int(math.ceil(max_features * n_features))))
    else:
        k = max(1, min(n_features, int(max_features)))
    if k >= n_features:
        return list(range(n_features))
    return rng.sample(range(n_features), k)


class DecisionTreeRegressor(BaseEstimator):
    """Binary CART regression tree minimizing mean squared error."""

    def __init__(
        self,
        max_depth: int | None = 6,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if max_depth is not None and max_depth < 0:
            raise ValueError(f"max_depth must be >= 0 or None, got {max_depth}")
        if min_samples_split < 2:
            raise ValueError("min_samples_split must be >= 2")
        if min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be >= 1")
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.seed = seed

        self.root_: _TreeNode | None = None
        self.feature_importances_: list[float] = []
        self._raw_importances: list[float] = []
        self._rng = random.Random(seed)

    def _best_split(
        self, x_mat: Matrix, y_vec: Sequence[float], indices: Sequence[int]
    ) -> tuple[int | None, float | None, float]:
        n = len(indices)
        parent_y = [y_vec[i] for i in indices]
        parent_sum = math.fsum(parent_y)
        parent_sq = math.fsum(v * v for v in parent_y)
        parent_sse = max(0.0, parent_sq - (parent_sum * parent_sum) / n)
        best_gain = 1e-12
        best_feat: int | None = None
        best_thr: float | None = None

        feat_idxs = _select_feature_indices(self.n_features_in_, self.max_features, self._rng)
        for feat in feat_idxs:
            pairs = sorted((x_mat[i][feat], y_vec[i]) for i in indices)
            left_sum = 0.0
            left_sq = 0.0
            for pos in range(self.min_samples_leaf, n - self.min_samples_leaf + 1):
                # Accumulate all items moved into the left partition up to pos-1.
                if pos == self.min_samples_leaf:
                    for k in range(pos):
                        yv = pairs[k][1]
                        left_sum += yv
                        left_sq += yv * yv
                else:
                    yv = pairs[pos - 1][1]
                    left_sum += yv
                    left_sq += yv * yv

                val_l, val_r = pairs[pos - 1][0], pairs[pos][0]
                if val_l == val_r:
                    continue
                n_left = pos
                n_right = n - pos
                right_sum = parent_sum - left_sum
                right_sq = parent_sq - left_sq
                left_sse = max(0.0, left_sq - (left_sum * left_sum) / n_left)
                right_sse = max(0.0, right_sq - (right_sum * right_sum) / n_right)
                gain = parent_sse - (left_sse + right_sse)
                if gain > best_gain:
                    best_gain = gain
                    best_feat = feat
                    best_thr = 0.5 * (val_l + val_r)

        return best_feat, best_thr, best_gain

    def _build(
        self, x_mat: Matrix, y_vec: Sequence[float], indices: list[int], depth: int
    ) -> _TreeNode:
        n = len(indices)
        mean_val = math.fsum(y_vec[i] for i in indices) / n
        if (
            (self.max_depth is not None and depth >= self.max_depth)
            or n < self.min_samples_split
            or n < 2 * self.min_samples_leaf
            or _mse([y_vec[i] for i in indices]) <= 1e-12
        ):
            return _TreeNode(value=mean_val, n_samples=n)

        feat, thr, gain = self._best_split(x_mat, y_vec, indices)
        if feat is None or thr is None:
            return _TreeNode(value=mean_val, n_samples=n)

        left_idx = [i for i in indices if x_mat[i][feat] <= thr]
        right_idx = [i for i in indices if x_mat[i][feat] > thr]
        if len(left_idx) < self.min_samples_leaf or len(right_idx) < self.min_samples_leaf:
            return _TreeNode(value=mean_val, n_samples=n)

        self._raw_importances[feat] += gain
        return _TreeNode(
            feature_index=feat,
            threshold=thr,
            left=self._build(x_mat, y_vec, left_idx, depth + 1),
            right=self._build(x_mat, y_vec, right_idx, depth + 1),
            n_samples=n,
        )

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> DecisionTreeRegressor:
        x_mat, y_vec = validate_xy(X, y, numeric_target=True)
        self.n_features_in_ = len(x_mat[0])
        self._rng = random.Random(self.seed)
        self._raw_importances = [0.0] * self.n_features_in_
        self.root_ = self._build(x_mat, y_vec, list(range(len(x_mat))), depth=0)

        total_imp = math.fsum(self._raw_importances)
        self.feature_importances_ = (
            [v / total_imp for v in self._raw_importances]
            if total_imp > 1e-12
            else [0.0] * self.n_features_in_
        )
        self.metadata_ = ModelMetadata(
            model_name="DecisionTreeRegressor",
            task="regression",
            n_samples=len(x_mat),
            n_features=self.n_features_in_,
            params=self.get_params(),
        )
        self._fitted = True
        return self

    def _predict_row(self, row: Sequence[float]) -> float:
        node = self.root_
        while node is not None and not node.is_leaf:
            assert node.feature_index is not None and node.threshold is not None
            node = node.left if row[node.feature_index] <= node.threshold else node.right
        assert node is not None and node.value is not None
        return node.value

    def predict(self, X: Sequence[Sequence[float]]) -> list[float]:
        self._require_fitted()
        x_mat = validate_x(X, expected_features=self.n_features_in_)
        return [self._predict_row(row) for row in x_mat]

    def score(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> float:
        return r2_score(y, self.predict(X))


class DecisionTreeClassifier(BaseEstimator):
    """Binary CART classification tree using Gini impurity or Shannon entropy."""

    def __init__(
        self,
        criterion: Criterion = "gini",
        max_depth: int | None = 6,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if criterion not in ("gini", "entropy"):
            raise ValueError(f"criterion must be 'gini' or 'entropy', got {criterion!r}")
        if max_depth is not None and max_depth < 0:
            raise ValueError(f"max_depth must be >= 0 or None, got {max_depth}")
        self.criterion: Criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = max(2, min_samples_split)
        self.min_samples_leaf = max(1, min_samples_leaf)
        self.max_features = max_features
        self.seed = seed

        self.classes_: tuple[Any, ...] = ()
        self.root_: _TreeNode | None = None
        self.feature_importances_: list[float] = []
        self._raw_importances: list[float] = []
        self._rng = random.Random(seed)

    def _leaf_proba(self, y_idx: Sequence[int]) -> list[float]:
        n = len(y_idx)
        counts = Counter(y_idx)
        return [counts.get(c, 0) / n for c in range(len(self.classes_))]

    def _best_split(
        self, x_mat: Matrix, y_idx: Sequence[int], indices: Sequence[int]
    ) -> tuple[int | None, float | None, float]:
        n = len(indices)
        parent_counts = dict(Counter(y_idx[i] for i in indices))
        parent_imp = _impurity(parent_counts, n, self.criterion)
        best_gain = 1e-12
        best_feat: int | None = None
        best_thr: float | None = None

        feat_idxs = _select_feature_indices(self.n_features_in_, self.max_features, self._rng)
        for feat in feat_idxs:
            pairs = sorted((x_mat[i][feat], y_idx[i]) for i in indices)
            left_counts: dict[int, int] = {}
            right_counts = dict(parent_counts)
            for pos in range(n - self.min_samples_leaf):
                val, cls = pairs[pos]
                left_counts[cls] = left_counts.get(cls, 0) + 1
                right_counts[cls] -= 1
                n_left = pos + 1
                if n_left < self.min_samples_leaf:
                    continue
                if val == pairs[pos + 1][0]:
                    continue
                n_right = n - n_left
                imp_l = _impurity(left_counts, n_left, self.criterion)
                imp_r = _impurity(right_counts, n_right, self.criterion)
                weighted = (n_left / n) * imp_l + (n_right / n) * imp_r
                gain = (parent_imp - weighted) * n
                if gain > best_gain:
                    best_gain = gain
                    best_feat = feat
                    best_thr = 0.5 * (val + pairs[pos + 1][0])

        return best_feat, best_thr, best_gain

    def _build(
        self, x_mat: Matrix, y_idx: Sequence[int], indices: list[int], depth: int
    ) -> _TreeNode:
        n = len(indices)
        labels = [y_idx[i] for i in indices]
        proba = self._leaf_proba(labels)
        if (
            len(set(labels)) == 1
            or (self.max_depth is not None and depth >= self.max_depth)
            or n < self.min_samples_split
            or n < 2 * self.min_samples_leaf
        ):
            return _TreeNode(proba=proba, n_samples=n)

        feat, thr, gain = self._best_split(x_mat, y_idx, indices)
        if feat is None or thr is None:
            return _TreeNode(proba=proba, n_samples=n)

        left_idx = [i for i in indices if x_mat[i][feat] <= thr]
        right_idx = [i for i in indices if x_mat[i][feat] > thr]
        if len(left_idx) < self.min_samples_leaf or len(right_idx) < self.min_samples_leaf:
            return _TreeNode(proba=proba, n_samples=n)

        self._raw_importances[feat] += gain
        return _TreeNode(
            feature_index=feat,
            threshold=thr,
            left=self._build(x_mat, y_idx, left_idx, depth + 1),
            right=self._build(x_mat, y_idx, right_idx, depth + 1),
            n_samples=n,
        )

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[Any]) -> DecisionTreeClassifier:
        x_mat, y_list = validate_xy(X, y)
        classes = tuple(sorted(set(y_list), key=lambda v: str(v)))
        cls_map = {c: i for i, c in enumerate(classes)}
        y_idx = [cls_map[label] for label in y_list]

        self.classes_ = classes
        self.n_features_in_ = len(x_mat[0])
        self._rng = random.Random(self.seed)
        self._raw_importances = [0.0] * self.n_features_in_
        self.root_ = self._build(x_mat, y_idx, list(range(len(x_mat))), depth=0)

        total_imp = math.fsum(self._raw_importances)
        self.feature_importances_ = (
            [v / total_imp for v in self._raw_importances]
            if total_imp > 1e-12
            else [0.0] * self.n_features_in_
        )
        self.metadata_ = ModelMetadata(
            model_name="DecisionTreeClassifier",
            task="classification",
            n_samples=len(x_mat),
            n_features=self.n_features_in_,
            params=self.get_params(),
            classes=self.classes_,
        )
        self._fitted = True
        return self

    def predict_proba(self, X: Sequence[Sequence[float]]) -> list[list[float]]:
        self._require_fitted()
        x_mat = validate_x(X, expected_features=self.n_features_in_)
        probs: list[list[float]] = []
        for row in x_mat:
            node = self.root_
            while node is not None and not node.is_leaf:
                assert node.feature_index is not None and node.threshold is not None
                node = node.left if row[node.feature_index] <= node.threshold else node.right
            assert node is not None and node.proba is not None
            probs.append(list(node.proba))
        return probs

    def predict(self, X: Sequence[Sequence[float]]) -> list[Any]:
        probs = self.predict_proba(X)
        return [self.classes_[max(range(len(p)), key=lambda i: p[i])] for p in probs]

    def score(self, X: Sequence[Sequence[float]], y: Sequence[Any]) -> float:
        return accuracy_score(y, self.predict(X))
