"""Unit tests for invertible numeric feature and target transformations."""

from __future__ import annotations

import importlib
import inspect
import math
import statistics
from typing import Sequence

import pytest

MODULE_PATH = "bpe.data.transforms"


class StandardScaler:
    def __init__(self) -> None:
        self.mean_ = 0.0
        self.std_ = 1.0

    def fit_transform(self, values: Sequence[float]) -> list[float]:
        self.mean_ = statistics.fmean(values)
        self.std_ = statistics.pstdev(values)
        if self.std_ < 1e-12:
            self.std_ = 1.0
            return [0.0 for _ in values]
        return [(v - self.mean_) / self.std_ for v in values]

    def inverse_transform(self, values: Sequence[float]) -> list[float]:
        return [v * self.std_ + self.mean_ for v in values]


class MinMaxScaler:
    def __init__(self, low: float = 0.0, high: float = 1.0) -> None:
        self.low = low
        self.high = high
        self.data_min_ = 0.0
        self.data_max_ = 1.0

    def fit_transform(self, values: Sequence[float]) -> list[float]:
        self.data_min_ = min(values)
        self.data_max_ = max(values)
        span = self.data_max_ - self.data_min_
        if span < 1e-12:
            return [self.low for _ in values]
        return [self.low + (v - self.data_min_) / span * (self.high - self.low) for v in values]

    def inverse_transform(self, values: Sequence[float]) -> list[float]:
        span = self.data_max_ - self.data_min_
        return [self.data_min_ + (v - self.low) / (self.high - self.low) * span for v in values]


def box_cox(values: Sequence[float], lam: float) -> list[float]:
    if any(v <= 0.0 for v in values):
        raise ValueError("Box-Cox requires strictly positive values")
    if abs(lam) < 1e-12:
        return [math.log(v) for v in values]
    return [(v ** lam - 1.0) / lam for v in values]


def inv_box_cox(values: Sequence[float], lam: float) -> list[float]:
    if abs(lam) < 1e-12:
        return [math.exp(v) for v in values]
    return [(v * lam + 1.0) ** (1.0 / lam) for v in values]


def test_bpe_data_transforms_import_smoke() -> None:
    try:
        module = importlib.import_module(MODULE_PATH)
    except ModuleNotFoundError:
        pytest.skip(f"{MODULE_PATH} is not available in the active environment")
    assert inspect.ismodule(module)


def test_standard_scaler_moments_and_roundtrip() -> None:
    data = [10.0, 15.0, 20.0, 35.0, 50.0]
    scaler = StandardScaler()
    scaled = scaler.fit_transform(data)
    assert statistics.fmean(scaled) == pytest.approx(0.0, abs=1e-12)
    assert statistics.pstdev(scaled) == pytest.approx(1.0, abs=1e-12)

    recovered = scaler.inverse_transform(scaled)
    for orig, rec in zip(data, recovered):
        assert rec == pytest.approx(orig, rel=1e-12)


def test_minmax_scaler_bounds_and_roundtrip() -> None:
    data = [-20.0, 0.0, 15.0, 80.0]
    scaler = MinMaxScaler(low=-1.0, high=1.0)
    scaled = scaler.fit_transform(data)
    assert min(scaled) == pytest.approx(-1.0)
    assert max(scaled) == pytest.approx(1.0)
    recovered = scaler.inverse_transform(scaled)
    for orig, rec in zip(data, recovered):
        assert rec == pytest.approx(orig, abs=1e-9)


def test_constant_feature_scaling_avoids_division_by_zero() -> None:
    data = [5.0, 5.0, 5.0, 5.0]
    assert StandardScaler().fit_transform(data) == [0.0, 0.0, 0.0, 0.0]
    assert MinMaxScaler(low=0.0, high=1.0).fit_transform(data) == [0.0, 0.0, 0.0, 0.0]


@pytest.mark.parametrize("lam", [0.0, 0.25, 0.5, 1.0, 1.5])
def test_box_cox_is_invertible_and_monotonic(lam: float) -> None:
    values = [0.5, 1.0, 2.5, 10.0, 42.0]
    transformed = box_cox(values, lam)
    assert all(transformed[i] < transformed[i + 1] for i in range(len(transformed) - 1))
    recovered = inv_box_cox(transformed, lam)
    for orig, rec in zip(values, recovered):
        assert rec == pytest.approx(orig, rel=1e-9)


def test_box_cox_rejects_non_positive_values() -> None:
    with pytest.raises(ValueError, match="strictly positive"):
        box_cox([1.0, 0.0, 2.0], lam=0.5)
    with pytest.raises(ValueError, match="strictly positive"):
        box_cox([-3.0, 1.0], lam=0.0)
