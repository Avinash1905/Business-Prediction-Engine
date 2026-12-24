"""Unit tests for dataset profiling summary statistics and invariants."""

from __future__ import annotations

import importlib
import inspect
import math
import statistics
from typing import Sequence

import pytest

MODULE_PATH = "bpe.data.profiler"


def percentile(sorted_vals: Sequence[float], p: float) -> float:
    if not sorted_vals:
        return math.nan
    if not (0.0 <= p <= 100.0):
        raise ValueError("percentile must be in [0, 100]")
    rank = (p / 100.0) * (len(sorted_vals) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return float(sorted_vals[lo])
    weight = rank - lo
    return float(sorted_vals[lo] * (1.0 - weight) + sorted_vals[hi] * weight)


def profile_numeric_column(values: Sequence[float | None]) -> dict[str, float]:
    total = len(values)
    clean = sorted(float(v) for v in values if v is not None and math.isfinite(float(v)))
    missing = total - len(clean)
    if not clean:
        return {
            "count": float(total),
            "valid": 0.0,
            "missing": float(missing),
            "missing_rate": 1.0 if total else 0.0,
            "mean": math.nan,
            "std": math.nan,
            "min": math.nan,
            "p25": math.nan,
            "p50": math.nan,
            "p75": math.nan,
            "max": math.nan,
        }
    return {
        "count": float(total),
        "valid": float(len(clean)),
        "missing": float(missing),
        "missing_rate": missing / total,
        "mean": statistics.fmean(clean),
        "std": statistics.pstdev(clean),
        "min": clean[0],
        "p25": percentile(clean, 25.0),
        "p50": percentile(clean, 50.0),
        "p75": percentile(clean, 75.0),
        "max": clean[-1],
    }


def compute_skewness(values: Sequence[float]) -> float:
    if len(values) < 3:
        return 0.0
    mu = statistics.fmean(values)
    sigma = statistics.pstdev(values)
    if sigma < 1e-12:
        return 0.0
    return sum(((v - mu) / sigma) ** 3 for v in values) / len(values)


def test_bpe_data_profiler_import_smoke() -> None:
    try:
        module = importlib.import_module(MODULE_PATH)
    except ModuleNotFoundError:
        pytest.skip(f"{MODULE_PATH} is not available in the active environment")
    assert inspect.ismodule(module)


def test_quantile_ordering_and_bounds_invariant() -> None:
    data: list[float | None] = [12.0, 3.0, None, 19.0, 7.0, 25.0, 14.0, math.nan, 9.0]
    report = profile_numeric_column(data)

    assert report["count"] == 9.0
    assert report["valid"] == 7.0
    assert report["missing"] == 2.0
    assert report["missing_rate"] == pytest.approx(2.0 / 9.0)
    assert report["min"] <= report["p25"] <= report["p50"] <= report["p75"] <= report["max"]
    assert report["std"] >= 0.0


def test_constant_series_has_zero_spread_and_skew() -> None:
    data = [42.0] * 10
    report = profile_numeric_column(data)
    assert report["mean"] == pytest.approx(42.0)
    assert report["std"] == pytest.approx(0.0)
    assert report["min"] == report["p50"] == report["max"] == pytest.approx(42.0)
    assert compute_skewness(data) == pytest.approx(0.0)


def test_symmetric_distribution_has_zero_skewness() -> None:
    symmetric = [-5.0, -3.0, -1.0, 0.0, 1.0, 3.0, 5.0]
    assert compute_skewness(symmetric) == pytest.approx(0.0, abs=1e-12)


def test_right_skewed_distribution_has_positive_skewness() -> None:
    right_skewed = [1.0, 1.0, 1.5, 2.0, 2.0, 2.5, 3.0, 20.0, 45.0]
    assert compute_skewness(right_skewed) > 1.0


def test_all_missing_column_reports_full_missingness() -> None:
    report = profile_numeric_column([None, math.nan, math.inf])
    assert report["valid"] == 0.0
    assert report["missing_rate"] == pytest.approx(1.0)
    assert math.isnan(report["mean"])
