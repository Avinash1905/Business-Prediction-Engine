"""Feature schema contract validator for training and serving datasets."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple


@dataclass(frozen=True)
class FeatureSpec:
    """Contract definition for a single feature column."""

    name: str
    dtype: str  # "float", "int", "str", "bool"
    nullable: bool = False
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    allowed_values: Optional[Tuple[str, ...]] = None
    max_null_ratio: float = 0.05


@dataclass(frozen=True)
class ContractViolation:
    """Single violation found against a feature contract."""

    feature: str
    code: str
    severity: str
    message: str


@dataclass
class ContractValidationResult:
    """Result summarizing contract adherence across a batch of rows."""

    ok: bool
    rows_checked: int
    violations: List[ContractViolation] = field(default_factory=list)


def _matches_dtype(value: object, expected: str) -> bool:
    """Return True if value matches expected contract dtype string."""
    if expected == "bool":
        return isinstance(value, bool)
    if expected == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "float":
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))
    if expected == "str":
        return isinstance(value, str)
    raise ValueError(f"Unsupported dtype: {expected}")


def validate_feature_contract(
    rows: Sequence[Mapping[str, object]],
    contract: Sequence[FeatureSpec],
    allow_extra_columns: bool = True,
) -> ContractValidationResult:
    """Validate tabular feature rows against a declared FeatureSpec contract."""
    violations: List[ContractViolation] = []
    if not rows:
        violations.append(ContractViolation("*", "EMPTY_BATCH", "error", "Input batch contains zero rows"))
        return ContractValidationResult(ok=False, rows_checked=0, violations=violations)

    expected_names = {spec.name for spec in contract}
    if not allow_extra_columns:
        seen_cols: set[str] = set()
        for row in rows:
            seen_cols.update(row.keys())
        for extra in sorted(seen_cols - expected_names):
            violations.append(ContractViolation(extra, "UNEXPECTED_COLUMN", "warning", f"Unexpected feature '{extra}'"))

    total_rows = float(len(rows))
    for spec in contract:
        null_count = 0
        type_errors = 0
        range_errors = 0
        domain_errors = 0

        for row in rows:
            if spec.name not in row:
                null_count += 1
                continue
            val = row[spec.name]
            if val is None:
                null_count += 1
                continue
            if not _matches_dtype(val, spec.dtype):
                type_errors += 1
                continue
            if spec.dtype in ("int", "float"):
                num = float(val)  # type: ignore[arg-type]
                if spec.min_value is not None and num < spec.min_value:
                    range_errors += 1
                if spec.max_value is not None and num > spec.max_value:
                    range_errors += 1
            if spec.dtype == "str" and spec.allowed_values is not None and val not in spec.allowed_values:
                domain_errors += 1

        null_ratio = null_count / total_rows
        if not spec.nullable and null_count > 0:
            violations.append(ContractViolation(spec.name, "NULL_NOT_ALLOWED", "error", f"{null_count} null/missing rows"))
        elif spec.nullable and null_ratio > spec.max_null_ratio:
            violations.append(
                ContractViolation(
                    spec.name,
                    "EXCESS_NULLS",
                    "error",
                    f"Null ratio {null_ratio:.2%} exceeds {spec.max_null_ratio:.2%}",
                )
            )
        if type_errors > 0:
            violations.append(
                ContractViolation(spec.name, "DTYPE_MISMATCH", "error", f"{type_errors} values failed dtype '{spec.dtype}'")
            )
        if range_errors > 0:
            violations.append(
                ContractViolation(spec.name, "OUT_OF_RANGE", "error", f"{range_errors} values violated min/max bounds")
            )
        if domain_errors > 0:
            violations.append(
                ContractViolation(spec.name, "INVALID_CATEGORY", "error", f"{domain_errors} values outside allowed domain")
            )

    has_error = any(v.severity == "error" for v in violations)
    return ContractValidationResult(ok=not has_error, rows_checked=len(rows), violations=violations)
