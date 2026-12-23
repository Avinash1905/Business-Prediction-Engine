"""Time-series, rolling-origin, blocked, random, and stratified dataset splitters."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterator, Sequence

from bpe.core.models import Dataset, TimeSeries


@dataclass(frozen=True, slots=True)
class SplitIndices:
    """Integer index pair describing a single train/validation fold."""

    fold: int
    train_indices: tuple[int, ...]
    test_indices: tuple[int, ...]


@dataclass(slots=True)
class DatasetSplit:
    """Materialized train and test ``Dataset`` partition."""

    train: Dataset
    test: Dataset
    fold: int = 0


def slice_dataset(dataset: Dataset, indices: Sequence[int], *, suffix: str = "") -> Dataset:
    """Return a new ``Dataset`` containing rows selected by ``indices``."""
    return Dataset(
        columns=list(dataset.columns),
        rows=[dict(dataset.rows[i]) for i in indices],
        name=f"{dataset.name}{suffix}",
        metadata=dict(dataset.metadata),
    )


def split_time_series(
    series: TimeSeries,
    *,
    test_size: int | float = 0.2,
    gap: int = 0,
) -> tuple[TimeSeries, TimeSeries]:
    """Chronologically split a ``TimeSeries`` into train and test portions."""
    n = len(series)
    if n < 2:
        raise ValueError("TimeSeries must contain at least 2 points to split")
    holdout = int(round(n * test_size)) if isinstance(test_size, float) else int(test_size)
    if not 1 <= holdout < n:
        raise ValueError(f"Invalid test_size {test_size!r} for series of length {n}")
    train_end = n - holdout - max(0, gap)
    if train_end < 1:
        raise ValueError(f"Gap {gap} leaves no training observations")
    train_ts = TimeSeries(
        name=f"{series.name}_train",
        points=list(series.points[:train_end]),
        frequency=series.frequency,
        unit=series.unit,
        tags=dict(series.tags),
    )
    test_ts = TimeSeries(
        name=f"{series.name}_test",
        points=list(series.points[n - holdout :]),
        frequency=series.frequency,
        unit=series.unit,
        tags=dict(series.tags),
    )
    return train_ts, test_ts


class TemporalHoldoutSplitter:
    """Single chronological train/test split with optional embargo ``gap``."""

    def __init__(self, *, test_size: int | float = 0.2, gap: int = 0) -> None:
        self.test_size = test_size
        self.gap = max(0, gap)

    def split_indices(self, n_samples: int) -> SplitIndices:
        if n_samples < 2:
            raise ValueError(f"Need at least 2 samples, got {n_samples}")
        holdout = (
            int(round(n_samples * self.test_size))
            if isinstance(self.test_size, float)
            else int(self.test_size)
        )
        if not 1 <= holdout < n_samples:
            raise ValueError(f"Invalid test_size={self.test_size!r} for {n_samples} samples")
        train_end = n_samples - holdout - self.gap
        if train_end < 1:
            raise ValueError(f"gap={self.gap} leaves no training rows")
        return SplitIndices(
            fold=0,
            train_indices=tuple(range(0, train_end)),
            test_indices=tuple(range(n_samples - holdout, n_samples)),
        )

    def split(self, dataset: Dataset) -> DatasetSplit:
        idx = self.split_indices(len(dataset))
        return DatasetSplit(
            train=slice_dataset(dataset, idx.train_indices, suffix="_train"),
            test=slice_dataset(dataset, idx.test_indices, suffix="_test"),
            fold=0,
        )


class ExpandingWindowSplitter:
    """Rolling-origin cross-validation with an expanding training window."""

    def __init__(
        self,
        *,
        initial_train_size: int,
        horizon: int,
        step: int | None = None,
        gap: int = 0,
        max_folds: int | None = None,
    ) -> None:
        if initial_train_size < 1:
            raise ValueError("initial_train_size must be >= 1")
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        self.initial_train_size = initial_train_size
        self.horizon = horizon
        self.step = step if step is not None else horizon
        self.gap = max(0, gap)
        self.max_folds = max_folds

    def split_indices(self, n_samples: int) -> Iterator[SplitIndices]:
        fold = 0
        train_end = self.initial_train_size
        while train_end + self.gap + self.horizon <= n_samples:
            test_start = train_end + self.gap
            test_end = test_start + self.horizon
            yield SplitIndices(
                fold=fold,
                train_indices=tuple(range(0, train_end)),
                test_indices=tuple(range(test_start, test_end)),
            )
            fold += 1
            if self.max_folds is not None and fold >= self.max_folds:
                break
            train_end += self.step

    def split(self, dataset: Dataset) -> Iterator[DatasetSplit]:
        for idx in self.split_indices(len(dataset)):
            yield DatasetSplit(
                train=slice_dataset(dataset, idx.train_indices, suffix=f"_fold{idx.fold}_train"),
                test=slice_dataset(dataset, idx.test_indices, suffix=f"_fold{idx.fold}_test"),
                fold=idx.fold,
            )


class SlidingWindowSplitter:
    """Rolling-origin cross-validation with a fixed-length training window."""

    def __init__(
        self,
        *,
        train_size: int,
        horizon: int,
        step: int | None = None,
        gap: int = 0,
        max_folds: int | None = None,
    ) -> None:
        if train_size < 1:
            raise ValueError("train_size must be >= 1")
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        self.train_size = train_size
        self.horizon = horizon
        self.step = step if step is not None else horizon
        self.gap = max(0, gap)
        self.max_folds = max_folds

    def split_indices(self, n_samples: int) -> Iterator[SplitIndices]:
        fold = 0
        train_start = 0
        while train_start + self.train_size + self.gap + self.horizon <= n_samples:
            train_end = train_start + self.train_size
            test_start = train_end + self.gap
            test_end = test_start + self.horizon
            yield SplitIndices(
                fold=fold,
                train_indices=tuple(range(train_start, train_end)),
                test_indices=tuple(range(test_start, test_end)),
            )
            fold += 1
            if self.max_folds is not None and fold >= self.max_folds:
                break
            train_start += self.step

    def split(self, dataset: Dataset) -> Iterator[DatasetSplit]:
        for idx in self.split_indices(len(dataset)):
            yield DatasetSplit(
                train=slice_dataset(dataset, idx.train_indices, suffix=f"_fold{idx.fold}_train"),
                test=slice_dataset(dataset, idx.test_indices, suffix=f"_fold{idx.fold}_test"),
                fold=idx.fold,
            )


class BlockedKFoldSplitter:
    """Contiguous non-shuffled K-fold splitter preserving local temporal order."""

    def __init__(self, n_splits: int = 5, *, gap: int = 0) -> None:
        if n_splits < 2:
            raise ValueError(f"n_splits must be >= 2, got {n_splits}")
        self.n_splits = n_splits
        self.gap = max(0, gap)

    def split_indices(self, n_samples: int) -> Iterator[SplitIndices]:
        if n_samples < self.n_splits:
            raise ValueError(f"Cannot split {n_samples} samples into {self.n_splits} folds")
        fold_sizes = [n_samples // self.n_splits] * self.n_splits
        for i in range(n_samples % self.n_splits):
            fold_sizes[i] += 1
        cursor = 0
        for fold, size in enumerate(fold_sizes):
            start, stop = cursor, cursor + size
            cursor = stop
            lo_guard = max(0, start - self.gap)
            hi_guard = min(n_samples, stop + self.gap)
            train = tuple(i for i in range(n_samples) if i < lo_guard or i >= hi_guard)
            test = tuple(range(start, stop))
            yield SplitIndices(fold=fold, train_indices=train, test_indices=test)


class RandomSplitter:
    """Deterministic pseudo-random train/test splitter for non-temporal tables."""

    def __init__(self, *, test_ratio: float = 0.2, seed: int = 42) -> None:
        if not 0.0 < test_ratio < 1.0:
            raise ValueError(f"test_ratio must be in (0, 1), got {test_ratio}")
        self.test_ratio = test_ratio
        self.seed = seed

    def split(self, dataset: Dataset) -> DatasetSplit:
        n = len(dataset)
        indices = list(range(n))
        rng = random.Random(self.seed)
        rng.shuffle(indices)
        test_count = max(1, int(round(n * self.test_ratio)))
        test_idx = indices[:test_count]
        train_idx = indices[test_count:]
        return DatasetSplit(
            train=slice_dataset(dataset, train_idx, suffix="_train"),
            test=slice_dataset(dataset, test_idx, suffix="_test"),
        )


class StratifiedSplitter:
    """Stratified train/test splitter preserving class proportions."""

    def __init__(self, label_column: str, *, test_ratio: float = 0.2, seed: int = 42) -> None:
        if not 0.0 < test_ratio < 1.0:
            raise ValueError(f"test_ratio must be in (0, 1), got {test_ratio}")
        self.label_column = label_column
        self.test_ratio = test_ratio
        self.seed = seed

    def split(self, dataset: Dataset) -> DatasetSplit:
        if self.label_column not in dataset.columns:
            raise KeyError(f"Label column {self.label_column!r} not found in dataset")
        rng = random.Random(self.seed)
        buckets: dict[str, list[int]] = {}
        for idx, row in enumerate(dataset.rows):
            label = str(row.get(self.label_column))
            buckets.setdefault(label, []).append(idx)
        train_idx: list[int] = []
        test_idx: list[int] = []
        for group in buckets.values():
            shuffled = list(group)
            rng.shuffle(shuffled)
            if len(shuffled) == 1:
                train_idx.extend(shuffled)
                continue
            cut = max(1, min(len(shuffled) - 1, int(round(len(shuffled) * self.test_ratio))))
            test_idx.extend(shuffled[:cut])
            train_idx.extend(shuffled[cut:])
        return DatasetSplit(
            train=slice_dataset(dataset, sorted(train_idx), suffix="_train"),
            test=slice_dataset(dataset, sorted(test_idx), suffix="_test"),
        )


__all__ = [
    "BlockedKFoldSplitter",
    "DatasetSplit",
    "ExpandingWindowSplitter",
    "RandomSplitter",
    "SlidingWindowSplitter",
    "SplitIndices",
    "StratifiedSplitter",
    "TemporalHoldoutSplitter",
    "slice_dataset",
    "split_time_series",
]
