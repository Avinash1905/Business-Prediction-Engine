"""K-Means++ clustering with elbow curve and silhouette evaluation metrics."""

from __future__ import annotations

import math
import random
from typing import Literal, Sequence

from bpe.ml.base import BaseEstimator, Matrix, ModelMetadata, validate_x

InitMethod = Literal["kmeans++", "random"]


def _sq_dist(a: Sequence[float], b: Sequence[float]) -> float:
    return math.fsum((x - y) ** 2 for x, y in zip(a, b))


def _dist(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(_sq_dist(a, b))


def _kmeans_plus_plus_init(x_mat: Matrix, k: int, rng: random.Random) -> Matrix:
    n = len(x_mat)
    centers: Matrix = [x_mat[rng.randrange(n)][:]]
    while len(centers) < k:
        sq_dists = [min(_sq_dist(row, c) for c in centers) for row in x_mat]
        total = math.fsum(sq_dists)
        if total <= 1e-12:
            centers.append(x_mat[rng.randrange(n)][:])
            continue
        threshold = rng.random() * total
        cumulative = 0.0
        chosen = n - 1
        for i, d2 in enumerate(sq_dists):
            cumulative += d2
            if cumulative >= threshold:
                chosen = i
                break
        centers.append(x_mat[chosen][:])
    return centers


class KMeans(BaseEstimator):
    """K-Means clustering estimator with K-Means++ initialization and restarts."""

    def __init__(
        self,
        n_clusters: int = 3,
        init: InitMethod = "kmeans++",
        n_init: int = 10,
        max_iter: int = 300,
        tol: float = 1e-5,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if n_clusters < 1:
            raise ValueError(f"n_clusters must be >= 1, got {n_clusters}")
        if init not in ("kmeans++", "random"):
            raise ValueError(f"init must be 'kmeans++' or 'random', got {init!r}")
        if n_init < 1:
            raise ValueError(f"n_init must be >= 1, got {n_init}")
        if max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {max_iter}")
        self.n_clusters = n_clusters
        self.init: InitMethod = init
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.seed = seed

        self.cluster_centers_: Matrix = []
        self.labels_: list[int] = []
        self.inertia_: float = math.inf
        self.n_iter_: int = 0

    def _run_once(self, x_mat: Matrix, rng: random.Random) -> tuple[Matrix, list[int], float, int]:
        n = len(x_mat)
        p = len(x_mat[0])
        k = self.n_clusters
        if self.init == "kmeans++":
            centers = _kmeans_plus_plus_init(x_mat, k, rng)
        else:
            centers = [x_mat[i][:] for i in rng.sample(range(n), k)]

        labels = [0] * n
        inertia = math.inf
        it = 0
        for it in range(1, self.max_iter + 1):
            new_labels = [
                min(range(k), key=lambda c: _sq_dist(row, centers[c])) for row in x_mat
            ]
            sums = [[0.0] * p for _ in range(k)]
            counts = [0] * k
            for row, lbl in zip(x_mat, new_labels):
                counts[lbl] += 1
                for j in range(p):
                    sums[lbl][j] += row[j]

            new_centers: Matrix = []
            max_shift = 0.0
            for c in range(k):
                if counts[c] == 0:
                    # Re-seed empty cluster to the sample farthest from its assigned center.
                    farthest = max(range(n), key=lambda i: _sq_dist(x_mat[i], centers[new_labels[i]]))
                    nc = x_mat[farthest][:]
                else:
                    nc = [sums[c][j] / counts[c] for j in range(p)]
                shift = _dist(nc, centers[c])
                max_shift = max(max_shift, shift)
                new_centers.append(nc)

            centers = new_centers
            labels = new_labels
            if max_shift <= self.tol:
                break

        inertia = math.fsum(_sq_dist(row, centers[lbl]) for row, lbl in zip(x_mat, labels))
        return centers, labels, inertia, it

    def fit(self, X: Sequence[Sequence[float]]) -> KMeans:
        x_mat = validate_x(X)
        if self.n_clusters > len(x_mat):
            raise ValueError(
                f"n_clusters={self.n_clusters} exceeds number of samples={len(x_mat)}"
            )
        self.n_features_in_ = len(x_mat[0])
        rng = random.Random(self.seed)

        best_inertia = math.inf
        best_centers: Matrix = []
        best_labels: list[int] = []
        best_iter = 0
        for _ in range(self.n_init):
            centers, labels, inertia, n_iter = self._run_once(x_mat, rng)
            if inertia < best_inertia:
                best_inertia = inertia
                best_centers = centers
                best_labels = labels
                best_iter = n_iter

        self.cluster_centers_ = best_centers
        self.labels_ = best_labels
        self.inertia_ = best_inertia
        self.n_iter_ = best_iter
        self.metadata_ = ModelMetadata(
            model_name="KMeans",
            task="clustering",
            n_samples=len(x_mat),
            n_features=self.n_features_in_,
            params=self.get_params(),
            extra={"inertia": best_inertia, "n_iter": best_iter},
        )
        self._fitted = True
        return self

    def predict(self, X: Sequence[Sequence[float]]) -> list[int]:
        self._require_fitted()
        x_mat = validate_x(X, expected_features=self.n_features_in_)
        return [
            min(range(self.n_clusters), key=lambda c: _sq_dist(row, self.cluster_centers_[c]))
            for row in x_mat
        ]

    def fit_predict(self, X: Sequence[Sequence[float]]) -> list[int]:
        self.fit(X)
        return list(self.labels_)

    def transform(self, X: Sequence[Sequence[float]]) -> Matrix:
        """Compute Euclidean distance from each row to every cluster centroid."""
        self._require_fitted()
        x_mat = validate_x(X, expected_features=self.n_features_in_)
        return [[_dist(row, center) for center in self.cluster_centers_] for row in x_mat]


def silhouette_samples(X: Sequence[Sequence[float]], labels: Sequence[int]) -> list[float]:
    """Compute per-sample silhouette coefficients in ``[-1, 1]``."""
    x_mat = validate_x(X)
    n = len(x_mat)
    if len(labels) != n:
        raise ValueError("X and labels must have the same length")
    unique_labels = sorted(set(labels))
    if len(unique_labels) < 2 or len(unique_labels) >= n:
        raise ValueError("Silhouette score requires between 2 and n_samples - 1 clusters")

    clusters: dict[int, list[int]] = {lbl: [] for lbl in unique_labels}
    for idx, lbl in enumerate(labels):
        clusters[lbl].append(idx)

    scores: list[float] = []
    for i in range(n):
        own = labels[i]
        own_members = clusters[own]
        if len(own_members) <= 1:
            scores.append(0.0)
            continue
        a_i = math.fsum(_dist(x_mat[i], x_mat[j]) for j in own_members if j != i) / (
            len(own_members) - 1
        )
        b_i = min(
            math.fsum(_dist(x_mat[i], x_mat[j]) for j in members) / len(members)
            for lbl, members in clusters.items()
            if lbl != own
        )
        denom = max(a_i, b_i)
        scores.append((b_i - a_i) / denom if denom > 1e-12 else 0.0)
    return scores


def silhouette_score(X: Sequence[Sequence[float]], labels: Sequence[int]) -> float:
    """Return the mean silhouette coefficient across all samples."""
    samples = silhouette_samples(X, labels)
    return math.fsum(samples) / len(samples)


def elbow_curve(
    X: Sequence[Sequence[float]],
    k_values: Sequence[int],
    n_init: int = 5,
    seed: int = 42,
) -> list[tuple[int, float]]:
    """Evaluate K-Means inertia across candidate cluster counts ``k``."""
    x_mat = validate_x(X)
    results: list[tuple[int, float]] = []
    for k in k_values:
        if k < 1 or k > len(x_mat):
            continue
        model = KMeans(n_clusters=k, n_init=n_init, seed=seed)
        model.fit(x_mat)
        results.append((k, model.inertia_))
    return results
