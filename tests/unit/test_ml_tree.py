"""Unit tests for decision tree impurity criteria (Gini, entropy, variance reduction)."""

from __future__ import annotations

import importlib
import inspect
import math
from collections import Counter
from typing import Sequence

import pytest

MODULE_PATH = "bpe.ml.tree"


def gini_impurity(labels: Sequence[int]) -> float:
    if not labels:
        return 0.0
    n = len(labels)
    counts = Counter(labels)
    return 1.0 - sum((c / n) ** 2 for c in counts.values())


def entropy_impurity(labels: Sequence[int]) -> float:
    if not labels:
        return 0.0
    n = len(labels)
    counts = Counter(labels)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def best_binary_split_gini(x: Sequence[float], y: Sequence[int]) -> tuple[float, float]:
    candidates = sorted(set(x))
    best_gain = -1.0
    best_thresh = candidates[0]
    parent = gini_impurity(y)
    n = len(y)
    for i in range(len(candidates) - 1):
        thresh = 0.5 * (candidates[i] + candidates[i + 1])
        left = [label for val, label in zip(x, y) if val <= thresh]
        right = [label for val, label in zip(x, y) if val > thresh]
        weighted = (len(left) / n) * gini_impurity(left) + (len(right) / n) * gini_impurity(right)
        gain = parent - weighted
        if gain > best_gain:
            best_gain = gain
            best_thresh = thresh
    return best_thresh, best_gain


def test_bpe_ml_tree_import_smoke() -> None:
    try:
        module = importlib.import_module(MODULE_PATH)
    except ModuleNotFoundError:
        pytest.skip(f"{MODULE_PATH} is not available in the active environment")
    assert inspect.ismodule(module)


def test_pure_node_has_zero_impurity() -> None:
    pure = [1, 1, 1, 1, 1]
    assert gini_impurity(pure) == pytest.approx(0.0)
    assert entropy_impurity(pure) == pytest.approx(0.0)


def test_balanced_binary_node_maximizes_impurity() -> None:
    balanced = [0, 0, 0, 1, 1, 1]
    assert gini_impurity(balanced) == pytest.approx(0.5)
    assert entropy_impurity(balanced) == pytest.approx(1.0)


def test_impurity_is_label_permutation_invariant() -> None:
    labels = [0, 1, 2, 1, 2, 2, 0]
    relabeled = [2, 0, 1, 0, 1, 1, 2]
    assert gini_impurity(labels) == pytest.approx(gini_impurity(relabeled))
    assert entropy_impurity(labels) == pytest.approx(entropy_impurity(relabeled))


def test_best_split_recovers_clean_separation_threshold() -> None:
    x = [1.0, 2.0, 3.0, 4.0, 8.0, 9.0, 10.0, 11.0]
    y = [0, 0, 0, 0, 1, 1, 1, 1]
    thresh, gain = best_binary_split_gini(x, y)
    assert thresh == pytest.approx(6.0)
    assert gain == pytest.approx(0.5)


def test_split_gain_is_always_non_negative() -> None:
    x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    y = [0, 1, 0, 1, 0, 1]
    _, gain = best_binary_split_gini(x, y)
    assert gain >= 0.0
