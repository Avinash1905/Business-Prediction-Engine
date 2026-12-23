"""Declarative schema contracts and data quality gate validator for ``bpe``."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Mapping, Sequence

from bpe.core.exceptions import DataQualityError
from bpe.core.models import Dataset
from bpe.core.utils import parse_timestamp
from bpe.data.profiler import ColumnType, infer_column_type


class Severity(str, Enum):
    """Severity level assigned to individual validation rule outcomes."""

    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class RuleResult:
    """Outcome of a single schema or data quality check."""

    rule: str
    passed: bool
    severity: Severity
    message: str
    column: str | None = None
    observed: Any = None
    expected: Any = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule": self.rule,
            "passed": self.passed,
            "severity": self.severity.value,
            "message": self.message,
            "column": self.column,
            "observed": self.observed,
            "expected": self.expected,
        }


@dataclass(slots=True)
class ValidationReport:
    """Aggregated validation results produced by ``DataQualityGate``."""

    dataset_name: str
    results: list[RuleResult] = field(default_factory=list)

    @property
    def errors(self) -> list[RuleResult]:
        return [r for r in self.results if not r.passed and r.severity is Severity.ERROR]

    @property
    def warnings(self) -> list[RuleResult]:
        return [r for r in self.results if not r.passed and r.severity is Severity.WARNING]

    @property
    def passed(self) -> bool:
        return len(self.errors) == 0

    def raise_on_failure(self) -> ValidationReport:
        """Raise ``DataQualityError`` if any ERROR-level rule failed."""
        if not self.passed:
            summary = "; ".join(f"{e.rule}: {e.message}" for e in self.errors[:5])
            raise DataQualityError(
                f"Data quality gate failed for {self.dataset_name!r}: {summary}",
                context={
                    "dataset": self.dataset_name,
                    "error_count": len(self.errors),
                    "warning_count": len(self.warnings),
                    "errors": [e.to_dict() for e in self.errors],
                },
            )
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "passed": self.passed,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "results": [r.to_dict() for r in self.results],
        }


@dataclass(frozen=True, slots=True)
class ColumnContract:
    """Declarative expectations for a single column in a ``SchemaContract``."""

    name: str
    expected_type: ColumnType | None = None
    required: bool = True
    max_null_ratio: float = 0.25
    min_value: float | None = None
    max_value: float | None = None
    unique: bool = False
    allowed_values: frozenset[Any] | None = None


@dataclass(slots=True)
class SchemaContract:
    """Dataset-level schema and temporal integrity contract."""

    columns: list[ColumnContract]
    min_rows: int = 1
    max_rows: int | None = None
    allow_extra_columns: bool = True
    date_column: str | None = None
    require_monotonic_dates: bool = False
    max_duplicate_ratio: float | None = None


CustomRule = Callable[[Dataset], RuleResult]


class DataQualityGate:
    """Execute schema, null, bound, uniqueness, and temporal checks on a ``Dataset``."""

    def __init__(
        self,
        contract: SchemaContract,
        *,
        custom_rules: Sequence[CustomRule] = (),
    ) -> None:
        self.contract = contract
        self.custom_rules = list(custom_rules)

    def validate(self, dataset: Dataset) -> ValidationReport:
        report = ValidationReport(dataset_name=dataset.name)
        c = self.contract
        n_rows = len(dataset)

        # Row-count bounds
        if n_rows < c.min_rows:
            report.results.append(
                RuleResult(
                    "min_rows",
                    False,
                    Severity.ERROR,
                    f"Dataset has {n_rows} rows, fewer than required {c.min_rows}",
                    observed=n_rows,
                    expected=c.min_rows,
                )
            )
        if c.max_rows is not None and n_rows > c.max_rows:
            report.results.append(
                RuleResult(
                    "max_rows",
                    False,
                    Severity.ERROR,
                    f"Dataset has {n_rows} rows, exceeding limit {c.max_rows}",
                    observed=n_rows,
                    expected=c.max_rows,
                )
            )

        expected_names = {col.name for col in c.columns}
        if not c.allow_extra_columns:
            extras = [name for name in dataset.columns if name not in expected_names]
            if extras:
                report.results.append(
                    RuleResult(
                        "unexpected_columns",
                        False,
                        Severity.ERROR,
                        f"Unexpected columns present: {extras}",
                        observed=extras,
                        expected=sorted(expected_names),
                    )
                )

        # Column-level contract checks
        for col_contract in c.columns:
            if col_contract.name not in dataset.columns:
                if col_contract.required:
                    report.results.append(
                        RuleResult(
                            "required_column",
                            False,
                            Severity.ERROR,
                            f"Missing required column {col_contract.name!r}",
                            column=col_contract.name,
                        )
                    )
                continue

            values = dataset.column(col_contract.name)
            non_null = [v for v in values if v is not None]
            null_ratio = ((len(values) - len(non_null)) / len(values)) if values else 0.0

            if null_ratio > col_contract.max_null_ratio:
                report.results.append(
                    RuleResult(
                        "max_null_ratio",
                        False,
                        Severity.ERROR,
                        f"Column {col_contract.name!r} null ratio {null_ratio:.3f} exceeds "
                        f"{col_contract.max_null_ratio:.3f}",
                        column=col_contract.name,
                        observed=round(null_ratio, 4),
                        expected=col_contract.max_null_ratio,
                    )
                )

            if col_contract.expected_type is not None and non_null:
                inferred = infer_column_type(non_null)
                if inferred is not col_contract.expected_type:
                    report.results.append(
                        RuleResult(
                            "column_type",
                            False,
                            Severity.ERROR,
                            f"Column {col_contract.name!r} inferred as {inferred.value}, "
                            f"expected {col_contract.expected_type.value}",
                            column=col_contract.name,
                            observed=inferred.value,
                            expected=col_contract.expected_type.value,
                        )
                    )

            if col_contract.unique and len(non_null) != len({repr(v) for v in non_null}):
                report.results.append(
                    RuleResult(
                        "unique",
                        False,
                        Severity.ERROR,
                        f"Column {col_contract.name!r} contains duplicate values",
                        column=col_contract.name,
                    )
                )

            if col_contract.allowed_values is not None:
                invalid = sorted({str(v) for v in non_null if v not in col_contract.allowed_values})
                if invalid:
                    report.results.append(
                        RuleResult(
                            "allowed_values",
                            False,
                            Severity.ERROR,
                            f"Column {col_contract.name!r} has disallowed values: {invalid[:5]}",
                            column=col_contract.name,
                            observed=invalid[:10],
                        )
                    )

            if col_contract.min_value is not None or col_contract.max_value is not None:
                numeric_vals = [
                    float(v) for v in non_null if isinstance(v, (int, float)) and not isinstance(v, bool)
                ]
                if numeric_vals:
                    if col_contract.min_value is not None and min(numeric_vals) < col_contract.min_value:
                        report.results.append(
                            RuleResult(
                                "min_value",
                                False,
                                Severity.ERROR,
                                f"Column {col_contract.name!r} min {min(numeric_vals)} < {col_contract.min_value}",
                                column=col_contract.name,
                                observed=min(numeric_vals),
                                expected=col_contract.min_value,
                            )
                        )
                    if col_contract.max_value is not None and max(numeric_vals) > col_contract.max_value:
                        report.results.append(
                            RuleResult(
                                "max_value",
                                False,
                                Severity.ERROR,
                                f"Column {col_contract.name!r} max {max(numeric_vals)} > {col_contract.max_value}",
                                column=col_contract.name,
                                observed=max(numeric_vals),
                                expected=col_contract.max_value,
                            )
                        )

        # Duplicate row ratio
        if c.max_duplicate_ratio is not None and n_rows > 0:
            seen: set[tuple[str, ...]] = set()
            dups = 0
            for row in dataset.rows:
                sig = tuple(repr(row.get(col)) for col in dataset.columns)
                if sig in seen:
                    dups += 1
                else:
                    seen.add(sig)
            dup_ratio = dups / n_rows
            if dup_ratio > c.max_duplicate_ratio:
                report.results.append(
                    RuleResult(
                        "max_duplicate_ratio",
                        False,
                        Severity.WARNING,
                        f"Duplicate row ratio {dup_ratio:.3f} exceeds {c.max_duplicate_ratio:.3f}",
                        observed=round(dup_ratio, 4),
                        expected=c.max_duplicate_ratio,
                    )
                )

        # Monotonic timestamp ordering
        if c.date_column and c.require_monotonic_dates and c.date_column in dataset.columns:
            parsed_dates = []
            parse_failed = False
            for raw in dataset.column(c.date_column):
                if raw is None:
                    continue
                try:
                    parsed_dates.append(parse_timestamp(raw))
                except (TypeError, ValueError):
                    parse_failed = True
                    break
            if parse_failed:
                report.results.append(
                    RuleResult(
                        "date_parse",
                        False,
                        Severity.ERROR,
                        f"Failed to parse timestamps in column {c.date_column!r}",
                        column=c.date_column,
                    )
                )
            elif any(parsed_dates[i] < parsed_dates[i - 1] for i in range(1, len(parsed_dates))):
                report.results.append(
                    RuleResult(
                        "monotonic_dates",
                        False,
                        Severity.ERROR,
                        f"Timestamps in {c.date_column!r} are not monotonically increasing",
                        column=c.date_column,
                    )
                )

        # Custom predicates
        for rule in self.custom_rules:
            report.results.append(rule(dataset))

        return report

    def assert_valid(self, dataset: Dataset) -> ValidationReport:
        """Validate ``dataset`` and raise ``DataQualityError`` on any ERROR violation."""
        return self.validate(dataset).raise_on_failure()


def validate_time_series_dataset(
    dataset: Dataset,
    *,
    date_column: str = "date",
    target_column: str = "value",
    max_missing_ratio: float = 0.25,
    extra_rules: Mapping[str, ColumnContract] | None = None,
) -> ValidationReport:
    """Quick validation helper for standard forecasting datasets."""
    contracts = [
        ColumnContract(name=date_column, expected_type=ColumnType.DATETIME, required=True, max_null_ratio=0.0),
        ColumnContract(
            name=target_column,
            expected_type=ColumnType.NUMERIC,
            required=True,
            max_null_ratio=max_missing_ratio,
        ),
    ]
    if extra_rules:
        contracts.extend(extra_rules.values())
    schema = SchemaContract(
        columns=contracts,
        min_rows=2,
        date_column=date_column,
        require_monotonic_dates=True,
    )
    return DataQualityGate(schema).validate(dataset)


__all__ = [
    "ColumnContract",
    "DataQualityGate",
    "RuleResult",
    "SchemaContract",
    "Severity",
    "ValidationReport",
    "validate_time_series_dataset",
]
