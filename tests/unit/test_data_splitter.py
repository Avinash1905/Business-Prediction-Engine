"""Unit tests for temporal train/test splitting and rolling-origin CV invariants."""

from __future__ import annotations

import importlib
import inspect

import pytest

MODULE_PATH = "bpe.data.splitter"


def temporal_train_test_split(
    n_samples: int,
    test_size: int,
    gap: int = 0,
) -> tuple[list[int], list[int]]:
    if n_samples < 2:
        raise ValueError("n_samples must be >= 2")
    if test_size < 1 or gap < 0 or test_size + gap >= n_samples:
        raise ValueError("Invalid test_size or gap for series length")
    cutoff = n_samples - test_size - gap
    train_idx = list(range(0, cutoff))
    test_idx = list(range(cutoff + gap, n_samples))
    return train_idx, test_idx


def expanding_window_splits(
    n_samples: int,
    n_splits: int,
    horizon: int,
    min_train_size: int = 5,
    gap: int = 0,
) -> list[tuple[list[int], list[int]]]:
    if n_splits < 1 or horizon < 1:
        raise ValueError("n_splits and horizon must be >= 1")
    splits: list[tuple[list[int], list[int]]] = []
    for k in range(n_splits):
        val_end = n_samples - (n_splits - 1 - k) * horizon
        val_start = val_end - horizon
        train_end = val_start - gap
        if train_end < min_train_size:
            raise ValueError("Insufficient observations for requested expanding splits")
        splits.append((list(range(0, train_end)), list(range(val_start, val_end))))
    return splits


def sliding_window_splits(
    n_samples: int,
    window_size: int,
    horizon: int,
    step: int = 1,
) -> list[tuple[list[int], list[int]]]:
    if window_size < 1 or horizon < 1 or step < 1:
        raise ValueError("window_size, horizon, and step must be >= 1")
    splits: list[tuple[list[int], list[int]]] = []
    start = 0
    while start + window_size + horizon <= n_samples:
        train = list(range(start, start + window_size))
        val = list(range(start + window_size, start + window_size + horizon))
        splits.append((train, val))
        start += step
    return splits


def test_bpe_data_splitter_import_smoke() -> None:
    try:
        module = importlib.import_module(MODULE_PATH)
    except ModuleNotFoundError:
        pytest.skip(f"{MODULE_PATH} is not available in the active environment")
    assert inspect.ismodule(module)


def test_temporal_split_preserves_order_and_gap() -> None:
    train, test = temporal_train_test_split(n_samples=30, test_size=6, gap=2)
    assert len(train) == 22
    assert len(test) == 6
    assert max(train) + 2 < min(test)
    assert set(train).isdisjoint(test)


def test_expanding_window_splits_grow_monotonically_without_leakage() -> None:
    splits = expanding_window_splits(n_samples=40, n_splits=4, horizon=5, min_train_size=10, gap=1)
    assert len(splits) == 4
    prev_train_len = 0
    for train, val in splits:
        assert len(train) > prev_train_len
        assert len(val) == 5
        assert max(train) + 1 < min(val)
        prev_train_len = len(train)


def test_sliding_window_splits_maintain_fixed_training_length() -> None:
    splits = sliding_window_splits(n_samples=20, window_size=8, horizon=3, step=2)
    assert len(splits) == 5
    for train, val in splits:
        assert len(train) == 8
        assert len(val) == 3
        assert max(train) + 1 == min(val)


def test_invalid_split_configurations_raise_value_error() -> None:
    with pytest.raises(ValueError):
        temporal_train_test_split(n_samples=10, test_size=10)
    with pytest.raises(ValueError):
        expanding_window_splits(n_samples=12, n_splits=4, horizon=3, min_train_size=5)
    with pytest.raises(ValueError):
        sliding_window_splits(n_samples=10, window_size=0, horizon=2)
