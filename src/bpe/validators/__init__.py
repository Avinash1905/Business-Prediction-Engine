"""Shared validation issue types and validator catalog for bpe."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class ValidationIssue:
    """Structured violation emitted by any validator."""

    code: str
    severity: str
    message: str
    field: str = ""


@dataclass
class ValidationReport:
    """Aggregated validation outcome across one or more checks."""

    validator: str
    issues: List[ValidationIssue] = field(default_factory=list)

    @property
    def has_errors(self) -> bool:
        """Return True if any issue has severity 'error'."""
        return any(issue.severity == "error" for issue in self.issues)

    @property
    def has_warnings(self) -> bool:
        """Return True if any issue has severity 'warning'."""
        return any(issue.severity == "warning" for issue in self.issues)

    @property
    def ok(self) -> bool:
        """Return True when no blocking errors were recorded."""
        return not self.has_errors

    def add_error(self, code: str, message: str, field_name: str = "") -> None:
        """Append a blocking error issue to the report."""
        self.issues.append(ValidationIssue(code=code, severity="error", message=message, field=field_name))

    def add_warning(self, code: str, message: str, field_name: str = "") -> None:
        """Append a non-blocking warning issue to the report."""
        self.issues.append(ValidationIssue(code=code, severity="warning", message=message, field=field_name))

    def to_dict(self) -> Dict[str, object]:
        """Serialize report summary and issues to a JSON-friendly dictionary."""
        return {
            "validator": self.validator,
            "ok": self.ok,
            "error_count": sum(1 for i in self.issues if i.severity == "error"),
            "warning_count": sum(1 for i in self.issues if i.severity == "warning"),
            "issues": [
                {
                    "code": i.code,
                    "severity": i.severity,
                    "field": i.field,
                    "message": i.message,
                }
                for i in self.issues
            ],
        }


VALIDATOR_REGISTRY: Dict[str, Tuple[str, str]] = {
    "timeseries": ("bpe.validators.timeseries_validator", "validate_timeseries"),
    "feature_contract": ("bpe.validators.feature_contract", "validate_feature_contract"),
    "target_leakage": ("bpe.validators.target_leakage", "validate_target_leakage"),
    "forecast_bounds": ("bpe.validators.forecast_bounds", "validate_forecast_bounds"),
    "metric_thresholds": ("bpe.validators.metric_thresholds", "validate_metric_thresholds"),
    "experiment_schema": ("bpe.validators.experiment_schema", "validate_experiment_schema"),
    "model_card_schema": ("bpe.validators.model_card_schema", "validate_model_card_schema"),
    "config": ("bpe.validators.config_validator", "validate_config"),
}


def merge_reports(name: str, reports: List[ValidationReport]) -> ValidationReport:
    """Combine multiple ValidationReport instances into one aggregate report."""
    merged = ValidationReport(validator=name)
    for report in reports:
        merged.issues.extend(report.issues)
    return merged


def list_validators() -> List[str]:
    """Return sorted validator identifiers available in this package."""
    return sorted(VALIDATOR_REGISTRY)


__all__ = [
    "VALIDATOR_REGISTRY",
    "ValidationIssue",
    "ValidationReport",
    "list_validators",
    "merge_reports",
]
