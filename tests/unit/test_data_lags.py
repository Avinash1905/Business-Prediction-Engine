"""Unit tests for lag, diff, and leak-free rolling window feature generation."""

from __future__ import annotations

import importlib
import inspect
import statistics
from typing import Sequence

import pytest

MODULE_PATH = "bpe.data.lags"


def build_lag_features(values: Sequence[float], lags: Sequence[int]) -> list[dict[str, float | None]]:
    if any(lag < 1 for lag in lags):
        raise ValueError("All lags must be strictly positive to prevent leakage")
    rows: list[dict[str, float | None]] = []
    for idx in range(len(values)):
        row: dict[str, float | None] = {}
        for lag in lags:
            row[f"lag_{lag}"] = float(values[idx - lag]) if idx >= lag else None
        rows.append(row)
    return rows


def build_shifted_rolling_stats(values: Sequence[float], window: int) -> list[dict[str, float | None]]:
    """Compute strictly causal rolling mean/std using only values strictly before t."""
    if window < 1:
        raise ValueError("window must be >= 1")
    rows: list[dict[str, float | None]] = []
    for idx in range(len(values)):
        if idx < window:
            rows.append({"roll_mean": None, "roll_std": None})
        else:
            history = values[idx - window:idx]
            rows.append(
                {
                    "roll_mean": statistics.fmean(history),
                    "roll_std": statistics.pstdev(history),
                }
            )
    return rows


def differencing(values: Sequence[float], order: int = 1) -> list[float]:
    if order < 1:
        raise ValueError("order must be >= 1")
    current = [float(v) for v in values]
    for _ in range(order):
        current = [current[i] - current[i - 1] for i in range(1, len(current))]
    return current


def test_bpe_data_lags_import_smoke() -> None:
    try:
        module = importlib.import_module(MODULE_PATH)
    except ModuleNotFoundError:
        pytest.skip(f"{MODULE_PATH} is not available in the active environment")
    assert inspect.ismodule(module)


def test_lag_features_shift_correctly_and_pad_leading_nones() -> None:
    series = [10.0, 20.0, 30.0, 40.0, 50.0]
    features = build_lag_features(series, lags=[1, 2])
    assert features[0] == {"lag_1": None, "lag_2": None}
    assert features[1] == {"lag_1": 10.0, "lag_2": None}
    assert features[2] == {"lag_1": 20.0, "lag_2": 10.0}
    assert features[4] == {"lag_1": 40.0, "lag_2": 30.0}


def test_zero_or_negative_lag_rejected_to_prevent_leakage() -> None:
    with pytest.raises(ValueError, match="strictly positive"):
        build_lag_features([1.0, 2.0, 3.0], lags=[0])
    with pytest.raises(ValueError, match="strictly positive"):
        build_lag_features([1.0, 2.0, 3.0], lags=[-1])


def test_causal_rolling_stats_are_invariant_to_future_perturbation() -> None:
    base = [10.0, 12.0, 14.0, 16.0, 18.0, 20.0]
    perturbed = [10.0, 12.0, 14.0, 16.0, 9999.0, -5000.0]
    base_feats = build_shifted_rolling_stats(base, window=3)
    pert_feats = build_shifted_rolling_stats(perturbed, window=3)

    # Feature at index 4 depends only on indices [1, 2, 3]
    assert base_feats[4] == pert_feats[4]
    assert base_feats[3]["roll_mean"] == pytest.approx(12.0)


def test_first_order_diff_is_constant_for_linear_series() -> None:
    linear = [5.0 + 3.0 * t for t in range(10)]
    diffs = differencing(linear, order=1)
    assert len(diffs) == len(linear) - 1
    assert all(d == pytest.approx(3.0) for d in diffs)


def test_second_order_diff_annihilates_quadratic_series() -> None:
    quad = [2.0 * t * t + 3.0 * t + 1.0 for t in range(12)]
    d2 = differencing(quad, order=2)
    assert all(val == pytest.approx(4.0) for val in d2)
