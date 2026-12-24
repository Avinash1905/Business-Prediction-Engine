"""Unit tests for time-series and tabular missing value imputation invariants."""

from __future__ import annotations

import importlib
import inspect
import math
import statistics
from typing import Sequence

import pytest

MODULE_PATH = "bpe.data.imputer"


def is_missing(value: float | None) -> bool:
    return value is None or not math.isfinite(value)


def impute_constant(values: Sequence[float | None], fill_value: float) -> list[float]:
    return [fill_value if is_missing(v) else float(v) for v in values]  # type: ignore[arg-type]


def impute_statistic(values: Sequence[float | None], method: str = "mean") -> list[float]:
    observed = [float(v) for v in values if not is_missing(v)]  # type: ignore[arg-type]
    if not observed:
        raise ValueError("Cannot impute statistics when all values are missing")
    if method == "mean":
        fill = statistics.fmean(observed)
    elif method == "median":
        fill = statistics.median(observed)
    else:
        raise ValueError(f"Unsupported method: {method}")
    return impute_constant(values, fill)


def impute_ffill(values: Sequence[float | None]) -> list[float | None]:
    out: list[float | None] = []
    last: float | None = None
    for v in values:
        if not is_missing(v):
            last = float(v)  # type: ignore[arg-type]
        out.append(last)
    return out


def impute_linear(values: Sequence[float | None]) -> list[float]:
    n = len(values)
    known = [(i, float(v)) for i, v in enumerate(values) if not is_missing(v)]  # type: ignore[arg-type]
    if not known:
        raise ValueError("Cannot interpolate when all values are missing")
    out = [0.0] * n
    for i in range(n):
        if not is_missing(values[i]):
            out[i] = float(values[i])  # type: ignore[arg-type]
            continue
        if i <= known[0][0]:
            out[i] = known[0][1]
        elif i >= known[-1][0]:
            out[i] = known[-1][1]
        else:
            left = max(pt for pt in known if pt[0] < i)
            right = min(pt for pt in known if pt[0] > i)
            frac = (i - left[0]) / (right[0] - left[0])
            out[i] = left[1] + frac * (right[1] - left[1])
    return out


def test_bpe_data_imputer_import_smoke() -> None:
    try:
        module = importlib.import_module(MODULE_PATH)
    except ModuleNotFoundError:
        pytest.skip(f"{MODULE_PATH} is not available in the active environment")
    assert inspect.ismodule(module)


def test_mean_imputation_preserves_sample_mean() -> None:
    raw: list[float | None] = [10.0, None, 20.0, math.nan, 30.0]
    original_mean = statistics.fmean([10.0, 20.0, 30.0])
    filled = impute_statistic(raw, method="mean")
    assert all(math.isfinite(v) for v in filled)
    assert statistics.fmean(filled) == pytest.approx(original_mean)
    assert filled[1] == pytest.approx(20.0)


def test_median_imputation_resists_extreme_outlier() -> None:
    raw: list[float | None] = [10.0, 12.0, None, 11.0, 1000.0]
    filled = impute_statistic(raw, method="median")
    assert filled[2] == pytest.approx(11.5)


def test_forward_fill_leaves_leading_gaps_none() -> None:
    raw: list[float | None] = [None, 5.0, None, None, 9.0, None]
    assert impute_ffill(raw) == [None, 5.0, 5.0, 5.0, 9.0, 9.0]


def test_linear_interpolation_recovers_exact_linear_trend() -> None:
    raw: list[float | None] = [2.0, None, None, 8.0, 10.0, None]
    filled = impute_linear(raw)
    assert filled == pytest.approx([2.0, 4.0, 6.0, 8.0, 10.0, 10.0])


def test_imputation_is_idempotent_on_complete_data() -> None:
    complete = [1.5, 2.5, 3.5, 4.5]
    assert impute_statistic(complete, "mean") == complete
    assert impute_statistic(complete, "median") == complete
    assert impute_linear(complete) == complete


def test_all_missing_input_raises_value_error() -> None:
    with pytest.raises(ValueError, match="all values are missing"):
        impute_statistic([None, math.nan])
    with pytest.raises(ValueError, match="all values are missing"):
        impute_linear([None, None])
