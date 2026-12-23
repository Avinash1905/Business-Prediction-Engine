"""Base protocols, metadata containers, and validation helpers for ML estimators."""

from __future__ import annotations

import math
import random
from abc import ABC
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, Sequence, TypeVar, runtime_checkable

TaskType = Literal["regression", "classification", "clustering"]
Matrix = list[list[float]]
T = TypeVar("T")


@dataclass(frozen=True)
class ModelMetadata:
    """Audit-friendly metadata attached to fitted ML estimators."""

    model_name: str
    task: TaskType
    n_samples: int
    n_features: int
    params: dict[str, Any] = field(default_factory=dict)
    classes: tuple[Any, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class Regressor(Protocol):
    """Protocol for supervised regression estimators."""

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> Regressor:
        ...

    def predict(self, X: Sequence[Sequence[float]]) -> list[float]:
        ...


@runtime_checkable
class Classifier(Protocol):
    """Protocol for supervised classification estimators."""

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[Any]) -> Classifier:
        ...

    def predict(self, X: Sequence[Sequence[float]]) -> list[Any]:
        ...


@runtime_checkable
class Clusterer(Protocol):
    """Protocol for unsupervised clustering estimators."""

    def fit(self, X: Sequence[Sequence[float]]) -> Clusterer:
        ...

    def predict(self, X: Sequence[Sequence[float]]) -> list[int]:
        ...


def validate_x(X: Sequence[Sequence[float]], expected_features: int | None = None) -> Matrix:
    """Convert feature matrix ``X`` into validated finite float rows."""
    if not X:
        raise ValueError("Feature matrix X must contain at least one row")
    rows: Matrix = []
    n_features = expected_features
    for r_idx, raw_row in enumerate(X):
        row = [float(v) for v in raw_row]
        if not row:
            raise ValueError(f"Row {r_idx} in X is empty")
        if n_features is None:
            n_features = len(row)
        elif len(row) != n_features:
            raise ValueError(
                f"Inconsistent feature count at row {r_idx}: expected {n_features}, got {len(row)}"
            )
        for c_idx, val in enumerate(row):
            if not math.isfinite(val):
                raise ValueError(f"Non-finite value at X[{r_idx}][{c_idx}]: {val}")
        rows.append(row)
    return rows


def validate_xy(
    X: Sequence[Sequence[float]],
    y: Sequence[Any],
    numeric_target: bool = False,
) -> tuple[Matrix, list[Any]]:
    """Validate aligned feature matrix ``X`` and target sequence ``y``."""
    x_mat = validate_x(X)
    if len(y) != len(x_mat):
        raise ValueError(f"Length mismatch: len(X)={len(x_mat)} != len(y)={len(y)}")
    if numeric_target:
        y_list: list[Any] = []
        for idx, val in enumerate(y):
            fv = float(val)
            if not math.isfinite(fv):
                raise ValueError(f"Non-finite target value at y[{idx}]: {val}")
            y_list.append(fv)
        return x_mat, y_list
    return x_mat, list(y)


def r2_score(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Coefficient of determination (R^2) for regression predictions."""
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true and y_pred must be non-empty and equal length")
    mean_y = math.fsum(y_true) / len(y_true)
    ss_tot = math.fsum((yt - mean_y) ** 2 for yt in y_true)
    ss_res = math.fsum((yt - yp) ** 2 for yt, yp in zip(y_true, y_pred))
    if ss_tot <= 1e-12:
        return 1.0 if ss_res <= 1e-12 else 0.0
    return 1.0 - ss_res / ss_tot


def accuracy_score(y_true: Sequence[Any], y_pred: Sequence[Any]) -> float:
    """Fraction of exact class label matches."""
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true and y_pred must be non-empty and equal length")
    return sum(1 for a, b in zip(y_true, y_pred) if a == b) / len(y_true)


def train_test_split(
    X: Sequence[Sequence[float]],
    y: Sequence[T],
    test_size: float = 0.2,
    shuffle: bool = True,
    seed: int = 42,
) -> tuple[Matrix, Matrix, list[T], list[T]]:
    """Split aligned features and targets into training and holdout sets."""
    if not (0.0 < test_size < 1.0):
        raise ValueError(f"test_size must be in (0, 1), got {test_size}")
    x_mat = validate_x(X)
    if len(x_mat) != len(y):
        raise ValueError("X and y must have identical lengths")
    idxs = list(range(len(x_mat)))
    if shuffle:
        random.Random(seed).shuffle(idxs)
    n_test = max(1, int(round(len(x_mat) * test_size)))
    test_idxs = idxs[:n_test]
    train_idxs = idxs[n_test:]
    if not train_idxs:
        raise ValueError("Dataset too small for requested test_size")
    return (
        [x_mat[i] for i in train_idxs],
        [x_mat[i] for i in test_idxs],
        [y[i] for i in train_idxs],
        [y[i] for i in test_idxs],
    )


class BaseEstimator(ABC):
    """Shared base class storing fitted state and ``ModelMetadata``."""

    def __init__(self) -> None:
        self._fitted: bool = False
        self.metadata_: ModelMetadata | None = None
        self.n_features_in_: int = 0

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    def _require_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError(f"{self.__class__.__name__} must be fitted before prediction")

    def get_params(self) -> dict[str, Any]:
        """Return public hyperparameters configured on this estimator."""
        return {
            key: value
            for key, value in self.__dict__.items()
            if not key.startswith("_") and not key.endswith("_")
        }
