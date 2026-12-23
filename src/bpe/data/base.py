"""Abstract data connector, transformer contracts, and dataset pipeline utilities."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from bpe.core.exceptions import NotFittedError, TransformError
from bpe.core.models import Dataset


@dataclass(frozen=True, slots=True)
class DataSourceConfig:
    """Generic descriptor specifying where and how to ingest a dataset."""

    source_type: str
    uri: str
    name: str = "dataset"
    encoding: str = "utf-8"
    options: Mapping[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class IngestionResult:
    """Outcome wrapper returned by connector ``ingest`` calls."""

    dataset: Dataset
    source: str
    row_count: int
    column_count: int
    elapsed_ms: float
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dataset(
        cls,
        dataset: Dataset,
        *,
        source: str,
        elapsed_ms: float,
        warnings: list[str] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> IngestionResult:
        return cls(
            dataset=dataset,
            source=source,
            row_count=len(dataset),
            column_count=len(dataset.columns),
            elapsed_ms=round(elapsed_ms, 3),
            warnings=list(warnings) if warnings else [],
            metadata=dict(metadata) if metadata else {},
        )


class DataConnector(ABC):
    """Abstract base class implemented by all ``bpe`` data source connectors."""

    source_type: str = "base"

    @abstractmethod
    def load(self) -> Dataset:
        """Read and return a ``Dataset`` from the configured source."""

    def health_check(self) -> bool:
        """Return True if the backing source appears reachable and readable."""
        return True

    def ingest(self) -> IngestionResult:
        """Load data while recording elapsed duration and shape diagnostics."""
        start = time.perf_counter()
        dataset = self.load()
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        warnings: list[str] = []
        if len(dataset) == 0:
            warnings.append("Loaded dataset contains 0 rows")
        return IngestionResult.from_dataset(
            dataset,
            source=self.source_type,
            elapsed_ms=elapsed_ms,
            warnings=warnings,
        )


class InMemoryConnector(DataConnector):
    """Connector wrapping an existing ``Dataset`` or list of records for tests."""

    source_type = "memory"

    def __init__(self, data: Dataset | Sequence[Mapping[str, Any]], *, name: str = "memory") -> None:
        if isinstance(data, Dataset):
            self._dataset = data
        else:
            self._dataset = Dataset.from_records(data, name=name)

    def load(self) -> Dataset:
        return Dataset(
            columns=list(self._dataset.columns),
            rows=[dict(row) for row in self._dataset.rows],
            name=self._dataset.name,
            metadata=dict(self._dataset.metadata),
        )


class BaseTransformer(ABC):
    """Stateful ``fit``/``transform`` contract for dataset preprocessing steps."""

    def __init__(self, name: str | None = None) -> None:
        self.name = name or type(self).__name__
        self._is_fitted = False

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    def _require_fitted(self) -> None:
        if not self._is_fitted:
            raise NotFittedError(f"Transformer {self.name!r} must be fitted before transform()")

    @abstractmethod
    def fit(self, dataset: Dataset) -> BaseTransformer:
        """Learn transformation parameters from ``dataset``."""

    @abstractmethod
    def transform(self, dataset: Dataset) -> Dataset:
        """Apply learned transformation parameters to ``dataset``."""

    def fit_transform(self, dataset: Dataset) -> Dataset:
        """Fit on ``dataset`` and immediately return the transformed copy."""
        return self.fit(dataset).transform(dataset)


class FunctionTransformer(BaseTransformer):
    """Stateless transformer wrapping a pure ``Dataset -> Dataset`` callable."""

    def __init__(self, func: Callable[[Dataset], Dataset], *, name: str | None = None) -> None:
        super().__init__(name=name or getattr(func, "__name__", "FunctionTransformer"))
        self._func = func
        self._is_fitted = True

    def fit(self, dataset: Dataset) -> FunctionTransformer:
        self._is_fitted = True
        return self

    def transform(self, dataset: Dataset) -> Dataset:
        return self._func(dataset)


class DataPipeline(BaseTransformer):
    """Sequential composition of named ``BaseTransformer`` steps."""

    def __init__(self, steps: Sequence[tuple[str, BaseTransformer]], *, name: str = "pipeline") -> None:
        super().__init__(name=name)
        self.steps: list[tuple[str, BaseTransformer]] = list(steps)

    def fit(self, dataset: Dataset) -> DataPipeline:
        current = dataset
        for step_name, step in self.steps:
            try:
                step.fit(current)
                current = step.transform(current)
            except Exception as exc:
                raise TransformError(
                    f"Pipeline step {step_name!r} failed during fit: {exc}",
                    context={"step": step_name},
                    cause=exc,
                ) from exc
        self._is_fitted = True
        return self

    def transform(self, dataset: Dataset) -> Dataset:
        self._require_fitted()
        current = dataset
        for step_name, step in self.steps:
            try:
                current = step.transform(current)
            except Exception as exc:
                raise TransformError(
                    f"Pipeline step {step_name!r} failed during transform: {exc}",
                    context={"step": step_name},
                    cause=exc,
                ) from exc
        return current

    def get_step(self, step_name: str) -> BaseTransformer:
        for name, step in self.steps:
            if name == step_name:
                return step
        raise KeyError(f"Unknown pipeline step: {step_name!r}")


def select_columns(dataset: Dataset, columns: Sequence[str]) -> Dataset:
    """Return a dataset keeping only ``columns`` in the specified order."""
    return dataset.select(columns)


def rename_columns(dataset: Dataset, mapping: Mapping[str, str]) -> Dataset:
    """Return a dataset with column names remapped according to ``mapping``."""
    new_columns = [mapping.get(col, col) for col in dataset.columns]
    new_rows = [{mapping.get(k, k): v for k, v in row.items()} for row in dataset.rows]
    return Dataset(
        columns=new_columns,
        rows=new_rows,
        name=dataset.name,
        metadata=dict(dataset.metadata),
    )


def filter_dataset(dataset: Dataset, predicate: Callable[[dict[str, Any]], bool]) -> Dataset:
    """Return a dataset retaining only rows satisfying ``predicate``."""
    return dataset.filter_rows(predicate)


def sort_dataset(dataset: Dataset, by: str, *, reverse: bool = False) -> Dataset:
    """Return a dataset sorted by column ``by``, placing ``None`` values last."""
    if by not in dataset.columns:
        raise KeyError(f"Unknown sort column: {by!r}")
    non_null = [dict(row) for row in dataset.rows if row.get(by) is not None]
    nulls = [dict(row) for row in dataset.rows if row.get(by) is None]
    non_null.sort(key=lambda r: r[by], reverse=reverse)
    return Dataset(
        columns=list(dataset.columns),
        rows=non_null + nulls,
        name=dataset.name,
        metadata=dict(dataset.metadata),
    )


__all__ = [
    "BaseTransformer",
    "DataConnector",
    "DataPipeline",
    "DataSourceConfig",
    "FunctionTransformer",
    "InMemoryConnector",
    "IngestionResult",
    "filter_dataset",
    "rename_columns",
    "select_columns",
    "sort_dataset",
]
