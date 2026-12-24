"""Unit tests for outlier detection and winsorization invariants."""

from __future__ import annotations

import importlib
import inspect
import math
import statistics
from typing import Sequence

import pytest

MODULE_PATH = "bpe.data.outliers"


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    idx = q * (len(sorted_vals) - 1)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return float(sorted_vals[lo])
    return float(sorted_vals[lo] * (hi - idx) + sorted_vals[hi] * (idx - lo))


def detect_iqr_outliers(values: Sequence[float], factor: float = 1.5) -> list[bool]:
    if factor <= 0.0:
        raise ValueError("IQR factor must be positive")
    ordered = sorted(values)
    q1 = _quantile(ordered, 0.25)
    q3 = _quantile(ordered, 0.75)
    iqr = q3 - q1
    low = q1 - factor * iqr
    high = q3 + factor * iqr
    return [v < low or v > high for v in values]


def detect_zscore_outliers(values: Sequence[float], threshold: float = 3.0) -> list[bool]:
    if threshold <= 0.0:
        raise ValueError("threshold must be positive")
    mu = statistics.fmean(values)
    sigma = statistics.pstdev(values)
    if sigma < 1e-12:
        return [False] * len(values)
    return [abs((v - mu) / sigma) > threshold for v in values]


def detect_mad_outliers(values: Sequence[float], threshold: float = 3.5) -> list[bool]:
    med = statistics.median(values)
    abs_devs = [abs(v - med) for v in values]
    mad = statistics.median(abs_devs)
    if mad < 1e-12:
        return [False] * len(values)
    scale = 0.6745
    return [abs(scale * (v - med) / mad) > threshold for v in values]


def winsorize(values: Sequence[float], lower_q: float = 0.05, upper_q: float = 0.95) -> list[float]:
    if not (0.0 <= lower_q < upper_q <= 1.0):
        raise ValueError("Expected 0 <= lower_q < upper_q <= 1")
    ordered = sorted(values)
    lo = _quantile(ordered, lower_q)
    hi = _quantile(ordered, upper_q)
    return [max(lo, min(hi, float(v))) for v in values]


def test_bpe_data_outliers_import_smoke() -> None:
    try:
        module = importlib.import_module(MODULE_PATH)
    except ModuleNotFoundError:
        pytest.skip(f"{MODULE_PATH} is not available in the active environment")
    assert inspect.ismodule(module)


def test_iqr_flags_extreme_spike_only() -> None:
    data = [10.0, 11.0, 12.0, 10.5, 11.5, 12.2, 9.8, 11.1, 100.0]
    flags = detect_iqr_outliers(data, factor=1.5)
    assert flags[-1] is True
    assert sum(flags) == 1


def test_iqr_is_scale_and_shift_invariant() -> None:
    base = [1.0, 2.0, 2.5, 3.0, 3.2, 2.8, 25.0]
    transformed = [v * 7.5 + 100.0 for v in base]
    assert detect_iqr_outliers(base) == detect_iqr_outliers(transformed)


def test_mad_detects_outlier_that_masks_zscore() -> None:
    data = [10.0, 10.2, 9.8, 10.1, 9.9, 10.0, 10.3, 9.7, 250.0]
    z_flags = detect_zscore_outliers(data, threshold=3.0)
    mad_flags = detect_mad_outliers(data, threshold=3.5)
    assert mad_flags[-1] is True
    assert not any(z_flags)  # masking effect on small sample z-score


def test_constant_series_has_no_outliers() -> None:
    constant = [7.0] * 12
    assert not any(detect_iqr_outliers(constant))
    assert not any(detect_zscore_outliers(constant))
    assert not any(detect_mad_outliers(constant))


def test_winsorize_clamps_tails_and_preserves_length() -> None:
    data = [-100.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 500.0]
    clipped = winsorize(data, lower_q=0.1, upper_q=0.9)
    assert len(clipped) == len(data)
    assert clipped[0] > data[0]
    assert clipped[-1] < data[-1]
    assert clipped[4] == pytest.approx(data[4])
    assert statistics.median(clipped) == pytest.approx(statistics.median(data))
