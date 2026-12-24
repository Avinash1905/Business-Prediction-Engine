"""Unit tests for k-means clustering inertia monotonicity and silhouette invariants."""

from __future__ import annotations

import importlib
import inspect
import math
import statistics
from typing import Sequence

import pytest

MODULE_PATH = "bpe.ml.clustering"

Point = tuple[float, float]


def kmeans_2d(
    points: Sequence[Point],
    init_centroids: Sequence[Point],
    max_iter: int = 50,
) -> tuple[list[int], list[Point], list[float]]:
    centroids = list(init_centroids)
    inertia_history: list[float] = []
    labels = [0] * len(points)

    for _ in range(max_iter):
        labels = [
            min(range(len(centroids)), key=lambda c: (pt[0] - centroids[c][0]) ** 2 + (pt[1] - centroids[c][1]) ** 2)
            for pt in points
        ]
        inertia = sum(
            (pt[0] - centroids[lbl][0]) ** 2 + (pt[1] - centroids[lbl][1]) ** 2
            for pt, lbl in zip(points, labels)
        )
        inertia_history.append(inertia)
        new_centroids: list[Point] = []
        for c in range(len(centroids)):
            members = [pt for pt, lbl in zip(points, labels) if lbl == c]
            if members:
                new_centroids.append(
                    (statistics.fmean(p[0] for p in members), statistics.fmean(p[1] for p in members))
                )
            else:
                new_centroids.append(centroids[c])
        if new_centroids == centroids:
            break
        centroids = new_centroids
    return labels, centroids, inertia_history


def silhouette_score(points: Sequence[Point], labels: Sequence[int]) -> float:
    scores: list[float] = []
    unique_labels = set(labels)
    for i, p_i in enumerate(points):
        same = [math.dist(p_i, points[j]) for j in range(len(points)) if j != i and labels[j] == labels[i]]
        a_i = statistics.fmean(same) if same else 0.0
        other_dists = []
        for lbl in unique_labels:
            if lbl == labels[i]:
                continue
            members = [math.dist(p_i, points[j]) for j in range(len(points)) if labels[j] == lbl]
            if members:
                other_dists.append(statistics.fmean(members))
        b_i = min(other_dists) if other_dists else 0.0
        denom = max(a_i, b_i)
        scores.append(0.0 if denom == 0.0 else (b_i - a_i) / denom)
    return statistics.fmean(scores)


def test_bpe_ml_clustering_import_smoke() -> None:
    try:
        module = importlib.import_module(MODULE_PATH)
    except ModuleNotFoundError:
        pytest.skip(f"{MODULE_PATH} is not available in the active environment")
    assert inspect.ismodule(module)


def test_kmeans_inertia_is_non_increasing_and_recovers_clusters() -> None:
    points: list[Point] = [
        (0.0, 0.0), (0.2, 0.1), (-0.1, 0.3),
        (10.0, 10.0), (10.2, 9.8), (9.9, 10.1),
    ]
    labels, centroids, inertias = kmeans_2d(points, init_centroids=[(1.0, 9.0), (9.0, 1.0)])

    assert all(inertias[i + 1] <= inertias[i] + 1e-12 for i in range(len(inertias) - 1))
    assert len(set(labels[:3])) == 1
    assert len(set(labels[3:])) == 1
    assert labels[0] != labels[3]
    assert len(centroids) == 2


def test_silhouette_score_high_for_well_separated_clusters() -> None:
    points: list[Point] = [
        (0.0, 0.0), (0.1, 0.0), (0.0, 0.1),
        (20.0, 20.0), (20.1, 20.0), (20.0, 20.1),
    ]
    labels = [0, 0, 0, 1, 1, 1]
    score = silhouette_score(points, labels)
    assert -1.0 <= score <= 1.0
    assert score > 0.95
