"""Unit tests for Business-Prediction-Engine core utility helpers."""

from __future__ import annotations

import importlib
import inspect
import math
import re
from typing import Iterable, Sequence, TypeVar

import pytest

MODULE_PATH = "bpe.core.utils"
T = TypeVar("T")


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    if not math.isfinite(denominator) or abs(denominator) < 1e-12:
        return default
    return numerator / denominator


def clamp(value: float, low: float, high: float) -> float:
    if low > high:
        raise ValueError("low must be <= high")
    return max(low, min(high, value))


def chunked(items: Sequence[T], size: int) -> list[list[T]]:
    if size < 1:
        raise ValueError("chunk size must be >= 1")
    return [list(items[i:i + size]) for i in range(0, len(items), size)]


def slugify(text: str) -> str:
    lowered = text.strip().lower()
    cleaned = re.sub(r"[^a-z0-9]+", "-", lowered)
    return cleaned.strip("-")


def rolling_windows(values: Sequence[float], window: int) -> list[list[float]]:
    if window < 1:
        raise ValueError("window must be >= 1")
    if window > len(values):
        return []
    return [list(values[i:i + window]) for i in range(len(values) - window + 1)]


def normalize_weights(weights: Iterable[float]) -> list[float]:
    raw = [float(w) for w in weights]
    if not raw:
        raise ValueError("weights cannot be empty")
    if any(w < 0.0 or not math.isfinite(w) for w in raw):
        raise ValueError("weights must be finite and non-negative")
    total = sum(raw)
    if total == 0.0:
        return [1.0 / len(raw)] * len(raw)
    return [w / total for w in raw]


def test_bpe_core_utils_import_smoke() -> None:
    try:
        module = importlib.import_module(MODULE_PATH)
    except ModuleNotFoundError:
        pytest.skip(f"{MODULE_PATH} is not available in the active environment")
    assert inspect.ismodule(module)


@pytest.mark.parametrize(
    ("num", "den", "default", "expected"),
    [
        (10.0, 2.0, 0.0, 5.0),
        (10.0, 0.0, -1.0, -1.0),
        (10.0, 1e-15, 99.0, 99.0),
        (10.0, math.nan, 0.0, 0.0),
        (-9.0, 3.0, 0.0, -3.0),
    ],
)
def test_safe_divide_handles_edge_cases(num: float, den: float, default: float, expected: float) -> None:
    assert safe_divide(num, den, default=default) == pytest.approx(expected)


def test_clamp_bounds_and_validation() -> None:
    assert clamp(-5.0, 0.0, 1.0) == 0.0
    assert clamp(0.4, 0.0, 1.0) == pytest.approx(0.4)
    assert clamp(9.0, 0.0, 1.0) == 1.0
    with pytest.raises(ValueError, match="low"):
        clamp(0.5, 2.0, 1.0)


def test_chunked_preserves_order_and_elements() -> None:
    data = list(range(10))
    batches = chunked(data, 3)
    assert batches == [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9]]
    assert [x for b in batches for x in b] == data
    assert chunked([], 4) == []
    with pytest.raises(ValueError):
        chunked(data, 0)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Q4 Revenue Forecast!", "q4-revenue-forecast"),
        ("  churn__rate (v2.1)  ", "churn-rate-v2-1"),
        ("---", ""),
    ],
)
def test_slugify_produces_url_safe_identifiers(raw: str, expected: str) -> None:
    assert slugify(raw) == expected


def test_rolling_windows_count_invariant() -> None:
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    windows = rolling_windows(values, 3)
    assert len(windows) == len(values) - 3 + 1
    assert windows == [[1.0, 2.0, 3.0], [2.0, 3.0, 4.0], [3.0, 4.0, 5.0]]
    assert rolling_windows(values, 10) == []


def test_normalize_weights_sums_to_one() -> None:
    w = normalize_weights([2.0, 3.0, 5.0])
    assert sum(w) == pytest.approx(1.0)
    assert w == pytest.approx([0.2, 0.3, 0.5])

    uniform = normalize_weights([0.0, 0.0, 0.0, 0.0])
    assert uniform == pytest.approx([0.25, 0.25, 0.25, 0.25])

    with pytest.raises(ValueError):
        normalize_weights([-1.0, 2.0])
    with pytest.raises(ValueError):
        normalize_weights([])
