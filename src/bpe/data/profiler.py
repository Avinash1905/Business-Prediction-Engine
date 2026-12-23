"""Automatic schema inference and statistical profiling for ``bpe`` datasets."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from enum import Enum
from typing import Any, Sequence

from bpe.core.linalg import correlation, kurtosis, mean, quantile, skewness, std
from bpe.core.models import Dataset


class ColumnType(str, Enum):
    """Inferred logical semantic type of a dataset column."""

    NUMERIC = "numeric"
    BOOLEAN = "boolean"
    DATETIME = "datetime"
    CATEGORICAL = "categorical"
    TEXT = "text"
    EMPTY = "empty"


@dataclass(slots=True)
class ColumnProfile:
    """Comprehensive statistical summary for a single column."""

    name: str
    inferred_type: ColumnType
    count: int
    null_count: int
    null_ratio: float
    unique_count: int
    mean: float | None = None
    std: float | None = None
    min: Any = None
    q25: float | None = None
    median: float | None = None
    q75: float | None = None
    max: Any = None
    skewness: float | None = None
    kurtosis: float | None = None
    zero_count: int = 0
    top_values: list[tuple[str, int]] = field(default_factory=list)

    @property
    def is_constant(self) -> bool:
        return self.unique_count <= 1

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["inferred_type"] = self.inferred_type.value
        return payload


@dataclass(slots=True)
class DatasetProfile:
    """Dataset-level profiling report combining column stats and health metrics."""

    name: str
    row_count: int
    column_count: int
    duplicate_rows: int
    columns: dict[str, ColumnProfile]
    correlation_matrix: dict[str, dict[str, float]] = field(default_factory=dict)

    @property
    def numeric_columns(self) -> list[str]:
        return [name for name, prof in self.columns.items() if prof.inferred_type is ColumnType.NUMERIC]

    @property
    def categorical_columns(self) -> list[str]:
        return [
            name for name, prof in self.columns.items() if prof.inferred_type is ColumnType.CATEGORICAL
        ]

    @property
    def datetime_columns(self) -> list[str]:
        return [
            name for name, prof in self.columns.items() if prof.inferred_type is ColumnType.DATETIME
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "row_count": self.row_count,
            "column_count": self.column_count,
            "duplicate_rows": self.duplicate_rows,
            "columns": {name: prof.to_dict() for name, prof in self.columns.items()},
            "correlation_matrix": self.correlation_matrix,
        }


def _looks_like_datetime(value: Any) -> bool:
    if isinstance(value, (datetime, date)):
        return True
    if not isinstance(value, str):
        return False
    text = value.strip()
    if len(text) < 10 or text[4] != "-" or text[7] != "-":
        return False
    try:
        datetime.fromisoformat(text.replace("Z", "+00:00"))
        return True
    except ValueError:
        return False


def infer_column_type(values: Sequence[Any], *, categorical_threshold: float = 0.5) -> ColumnType:
    """Infer the semantic ``ColumnType`` of a column from its non-null values."""
    non_null = [v for v in values if v is not None]
    if not non_null:
        return ColumnType.EMPTY
    if all(isinstance(v, bool) for v in non_null):
        return ColumnType.BOOLEAN
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in non_null):
        return ColumnType.NUMERIC
    if all(_looks_like_datetime(v) for v in non_null):
        return ColumnType.DATETIME
    unique_count = len({str(v) for v in non_null})
    if unique_count <= 20 or (unique_count / len(non_null)) <= categorical_threshold:
        return ColumnType.CATEGORICAL
    return ColumnType.TEXT


def profile_column(name: str, values: Sequence[Any], *, top_k: int = 5) -> ColumnProfile:
    """Compute descriptive statistics for a single named column."""
    total = len(values)
    non_null = [v for v in values if v is not None]
    null_count = total - len(non_null)
    null_ratio = (null_count / total) if total else 0.0
    col_type = infer_column_type(values)
    unique_count = len({repr(v) for v in non_null})

    profile = ColumnProfile(
        name=name,
        inferred_type=col_type,
        count=total,
        null_count=null_count,
        null_ratio=round(null_ratio, 6),
        unique_count=unique_count,
    )

    if not non_null:
        return profile

    if col_type is ColumnType.NUMERIC:
        nums = [float(v) for v in non_null]
        profile.mean = mean(nums)
        profile.std = std(nums, ddof=1) if len(nums) > 1 else 0.0
        profile.min = min(nums)
        profile.q25 = quantile(nums, 0.25)
        profile.median = quantile(nums, 0.50)
        profile.q75 = quantile(nums, 0.75)
        profile.max = max(nums)
        profile.skewness = skewness(nums)
        profile.kurtosis = kurtosis(nums)
        profile.zero_count = sum(1 for x in nums if x == 0.0)
    elif col_type is ColumnType.DATETIME:
        str_dates = sorted(str(v) for v in non_null)
        profile.min = str_dates[0]
        profile.max = str_dates[-1]
    else:
        counts = Counter(str(v) for v in non_null)
        profile.top_values = counts.most_common(top_k)

    return profile


def compute_correlation_matrix(
    dataset: Dataset,
    columns: Sequence[str] | None = None,
) -> dict[str, dict[str, float]]:
    """Compute pairwise Pearson correlations over complete-case pairs."""
    target_cols = list(columns) if columns is not None else [
        c for c in dataset.columns if infer_column_type(dataset.column(c)) is ColumnType.NUMERIC
    ]
    matrix: dict[str, dict[str, float]] = {c: {} for c in target_cols}
    for i, col_a in enumerate(target_cols):
        vals_a = dataset.column(col_a)
        matrix[col_a][col_a] = 1.0
        for col_b in target_cols[i + 1 :]:
            vals_b = dataset.column(col_b)
            paired_a: list[float] = []
            paired_b: list[float] = []
            for a, b in zip(vals_a, vals_b):
                if a is not None and b is not None:
                    paired_a.append(float(a))
                    paired_b.append(float(b))
            corr = correlation(paired_a, paired_b) if len(paired_a) >= 2 else 0.0
            rounded = round(corr, 6)
            matrix[col_a][col_b] = rounded
            matrix[col_b][col_a] = rounded
    return matrix


def profile_dataset(
    dataset: Dataset,
    *,
    include_correlations: bool = True,
    top_k: int = 5,
) -> DatasetProfile:
    """Profile every column and dataset-level quality characteristics."""
    profiles = {
        col: profile_column(col, dataset.column(col), top_k=top_k) for col in dataset.columns
    }
    seen_rows: set[tuple[Any, ...]] = set()
    duplicates = 0
    for row in dataset.rows:
        signature = tuple(repr(row.get(col)) for col in dataset.columns)
        if signature in seen_rows:
            duplicates += 1
        else:
            seen_rows.add(signature)

    num_cols = [c for c, p in profiles.items() if p.inferred_type is ColumnType.NUMERIC]
    corr_matrix = compute_correlation_matrix(dataset, num_cols) if include_correlations else {}

    return DatasetProfile(
        name=dataset.name,
        row_count=len(dataset),
        column_count=len(dataset.columns),
        duplicate_rows=duplicates,
        columns=profiles,
        correlation_matrix=corr_matrix,
    )


def detect_constant_columns(profile: DatasetProfile) -> list[str]:
    """Return column names containing at most one distinct non-null value."""
    return [name for name, col in profile.columns.items() if col.is_constant]


def detect_high_cardinality(profile: DatasetProfile, *, ratio_threshold: float = 0.9) -> list[str]:
    """Identify categorical or text columns with near-unique cardinality."""
    flagged: list[str] = []
    for name, col in profile.columns.items():
        if col.inferred_type in {ColumnType.CATEGORICAL, ColumnType.TEXT}:
            non_null = col.count - col.null_count
            if non_null > 0 and (col.unique_count / non_null) >= ratio_threshold:
                flagged.append(name)
    return flagged


def format_profile_summary(profile: DatasetProfile) -> str:
    """Render a compact multi-line human-readable dataset profiling table."""
    lines = [
        f"Dataset: {profile.name} ({profile.row_count} rows x {profile.column_count} cols, "
        f"duplicates={profile.duplicate_rows})",
        "-" * 72,
    ]
    for name, col in profile.columns.items():
        missing_pct = f"{col.null_ratio * 100:.1f}%"
        if col.inferred_type is ColumnType.NUMERIC and col.mean is not None and col.std is not None:
            detail = f"mean={col.mean:.3f} std={col.std:.3f} min={col.min:.3f} max={col.max:.3f}"
        else:
            detail = f"unique={col.unique_count}"
        lines.append(f"  {name:<20} {col.inferred_type.value:<12} null={missing_pct:<6} {detail}")
    return "\n".join(lines)


__all__ = [
    "ColumnProfile",
    "ColumnType",
    "DatasetProfile",
    "compute_correlation_matrix",
    "detect_constant_columns",
    "detect_high_cardinality",
    "format_profile_summary",
    "infer_column_type",
    "profile_column",
    "profile_dataset",
]
