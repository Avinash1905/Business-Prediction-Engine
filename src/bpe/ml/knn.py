"""Distance-weighted K-Nearest Neighbors (KNN) classifier and regressor."""

from __future__ import annotations

import math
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

DistanceMetric = Literal["euclidean", "manhattan", "cosine"]
WeightMode = Literal["uniform", "distance"]


def _distance(a: Sequence[float], b: Sequence[float], metric: DistanceMetric) -> float:
    if metric == "euclidean":
        return math.sqrt(math.fsum((x - y) ** 2 for x, y in zip(a, b)))
    if metric == "manhattan":
        return math.fsum(abs(x - y) for x, y in zip(a, b))
    # Cosine distance: 1 - cos(a, b)
    dot = math.fsum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(math.fsum(x * x for x in a))
    norm_b = math.sqrt(math.fsum(y * y for y in b))
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 1.0
    cos_sim = max(-1.0, min(1.0, dot / (norm_a * norm_b)))
    return 1.0 - cos_sim


def _compute_weights(distances: Sequence[float], mode: WeightMode) -> list[float]:
    if mode == "uniform":
        return [1.0] * len(distances)
    for d in distances:
        if d <= 1e-12:
            # Exact match dominates vote/average.
            return [1.0 if dist <= 1e-12 else 0.0 for dist in distances]
    return [1.0 / d for d in distances]


class _KNNBase(BaseEstimator):
    """Shared neighbor indexing and scaling logic for KNN estimators."""

    def __init__(
        self,
        n_neighbors: int = 5,
        weights: WeightMode = "distance",
        metric: DistanceMetric = "euclidean",
        standardize: bool = False,
    ) -> None:
        super().__init__()
        if n_neighbors < 1:
            raise ValueError(f"n_neighbors must be >= 1, got {n_neighbors}")
        if weights not in ("uniform", "distance"):
            raise ValueError(f"weights must be 'uniform' or 'distance', got {weights!r}")
        if metric not in ("euclidean", "manhattan", "cosine"):
            raise ValueError(f"Unsupported metric: {metric!r}")
        self.n_neighbors = n_neighbors
        self.weights: WeightMode = weights
        self.metric: DistanceMetric = metric
        self.standardize = standardize
        self._x_train: Matrix = []
        self._means: list[float] = []
        self._stds: list[float] = []

    def _fit_transform_x(self, x_mat: Matrix) -> Matrix:
        n, p = len(x_mat), len(x_mat[0])
        if not self.standardize:
            self._means = [0.0] * p
            self._stds = [1.0] * p
            return [row[:] for row in x_mat]
        means = [math.fsum(row[j] for row in x_mat) / n for j in range(p)]
        stds: list[float] = []
        for j in range(p):
            var = math.fsum((row[j] - means[j]) ** 2 for row in x_mat) / n
            s = math.sqrt(var)
            stds.append(s if s > 1e-12 else 1.0)
        self._means = means
        self._stds = stds
        return [[(row[j] - means[j]) / stds[j] for j in range(p)] for row in x_mat]

    def _transform_x(self, x_mat: Matrix) -> Matrix:
        if not self.standardize:
            return x_mat
        return [
            [(row[j] - self._means[j]) / self._stds[j] for j in range(self.n_features_in_)]
            for row in x_mat
        ]

    def kneighbors(
        self, X: Sequence[Sequence[float]], n_neighbors: int | None = None
    ) -> tuple[list[list[float]], list[list[int]]]:
        """Return distances and training indices of nearest neighbors for each row."""
        self._require_fitted()
        x_query = self._transform_x(validate_x(X, expected_features=self.n_features_in_))
        k = n_neighbors if n_neighbors is not None else self.n_neighbors
        if k < 1 or k > len(self._x_train):
            raise ValueError(f"k must be between 1 and {len(self._x_train)}, got {k}")

        all_dists: list[list[float]] = []
        all_idxs: list[list[int]] = []
        for q_row in x_query:
            pairs = sorted(
                (_distance(q_row, t_row, self.metric), idx)
                for idx, t_row in enumerate(self._x_train)
            )
            top = pairs[:k]
            all_dists.append([d for d, _ in top])
            all_idxs.append([idx for _, idx in top])
        return all_dists, all_idxs


class KNNRegressor(_KNNBase):
    """K-Nearest Neighbors regressor supporting uniform and inverse-distance weights."""

    def __init__(
        self,
        n_neighbors: int = 5,
        weights: WeightMode = "distance",
        metric: DistanceMetric = "euclidean",
        standardize: bool = False,
    ) -> None:
        super().__init__(
            n_neighbors=n_neighbors,
            weights=weights,
            metric=metric,
            standardize=standardize,
        )
        self._y_train: list[float] = []

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> KNNRegressor:
        x_mat, y_vec = validate_xy(X, y, numeric_target=True)
        if self.n_neighbors > len(x_mat):
            raise ValueError(
                f"n_neighbors={self.n_neighbors} exceeds number of samples={len(x_mat)}"
            )
        self.n_features_in_ = len(x_mat[0])
        self._x_train = self._fit_transform_x(x_mat)
        self._y_train = y_vec
        self.metadata_ = ModelMetadata(
            model_name="KNNRegressor",
            task="regression",
            n_samples=len(x_mat),
            n_features=self.n_features_in_,
            params=self.get_params(),
        )
        self._fitted = True
        return self

    def predict(self, X: Sequence[Sequence[float]]) -> list[float]:
        dists_all, idxs_all = self.kneighbors(X)
        preds: list[float] = []
        for dists, idxs in zip(dists_all, idxs_all):
            w = _compute_weights(dists, self.weights)
            w_sum = math.fsum(w)
            val = math.fsum(wi * self._y_train[idx] for wi, idx in zip(w, idxs)) / w_sum
            preds.append(val)
        return preds

    def score(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> float:
        return r2_score(y, self.predict(X))


class KNNClassifier(_KNNBase):
    """K-Nearest Neighbors classifier with weighted probability estimates."""

    def __init__(
        self,
        n_neighbors: int = 5,
        weights: WeightMode = "distance",
        metric: DistanceMetric = "euclidean",
        standardize: bool = False,
    ) -> None:
        super().__init__(
            n_neighbors=n_neighbors,
            weights=weights,
            metric=metric,
            standardize=standardize,
        )
        self.classes_: tuple[Any, ...] = ()
        self._y_train: list[int] = []

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[Any]) -> KNNClassifier:
        x_mat, y_list = validate_xy(X, y)
        if self.n_neighbors > len(x_mat):
            raise ValueError(
                f"n_neighbors={self.n_neighbors} exceeds number of samples={len(x_mat)}"
            )
        classes = tuple(sorted(set(y_list), key=lambda v: str(v)))
        cls_map = {c: i for i, c in enumerate(classes)}
        self.classes_ = classes
        self.n_features_in_ = len(x_mat[0])
        self._x_train = self._fit_transform_x(x_mat)
        self._y_train = [cls_map[label] for label in y_list]
        self.metadata_ = ModelMetadata(
            model_name="KNNClassifier",
            task="classification",
            n_samples=len(x_mat),
            n_features=self.n_features_in_,
            params=self.get_params(),
            classes=self.classes_,
        )
        self._fitted = True
        return self

    def predict_proba(self, X: Sequence[Sequence[float]]) -> list[list[float]]:
        dists_all, idxs_all = self.kneighbors(X)
        k_cls = len(self.classes_)
        probs: list[list[float]] = []
        for dists, idxs in zip(dists_all, idxs_all):
            w = _compute_weights(dists, self.weights)
            w_sum = math.fsum(w)
            counts = [0.0] * k_cls
            for wi, idx in zip(w, idxs):
                counts[self._y_train[idx]] += wi
            probs.append([c / w_sum for c in counts])
        return probs

    def predict(self, X: Sequence[Sequence[float]]) -> list[Any]:
        probs = self.predict_proba(X)
        return [self.classes_[max(range(len(p)), key=lambda i: p[i])] for p in probs]

    def score(self, X: Sequence[Sequence[float]], y: Sequence[Any]) -> float:
        return accuracy_score(y, self.predict(X))
