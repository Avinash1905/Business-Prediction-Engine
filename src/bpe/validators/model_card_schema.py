"""Governance validator ensuring model cards meet documentation requirements."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Mapping, Sequence


_SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+(?:-[A-Za-z0-9.-]+)?$")

_REQUIRED_STR_FIELDS = (
    "model_name",
    "version",
    "owner",
    "intended_use",
    "training_data_summary",
    "out_of_scope_use",
)

_RECOMMENDED_SECTIONS = (
    "limitations",
    "ethical_considerations",
    "monitoring_plan",
    "rollback_procedure",
)


@dataclass(frozen=True)
class ModelCardIssue:
    """Single missing or malformed model card attribute."""

    field: str
    code: str
    severity: str
    message: str


@dataclass
class ModelCardValidationResult:
    """Outcome of validating a model card payload."""

    ok: bool
    completeness_score: float
    issues: List[ModelCardIssue] = field(default_factory=list)


def _is_non_empty_str(value: object) -> bool:
    """Return True if value is a string with non-whitespace characters."""
    return isinstance(value, str) and bool(value.strip())


def validate_model_card_schema(
    card: Mapping[str, object],
    required_metrics: Sequence[str] = (),
) -> ModelCardValidationResult:
    """Validate mandatory governance fields, version format, and evaluation metrics."""
    issues: List[ModelCardIssue] = []
    checks_total = len(_REQUIRED_STR_FIELDS) + len(_RECOMMENDED_SECTIONS) + 1
    checks_passed = 0

    for key in _REQUIRED_STR_FIELDS:
        if _is_non_empty_str(card.get(key)):
            checks_passed += 1
        else:
            issues.append(ModelCardIssue(key, "MISSING_REQUIRED", "error", f"Required field '{key}' is missing or empty"))

    version = card.get("version")
    if isinstance(version, str) and not _SEMVER_RE.match(version):
        issues.append(ModelCardIssue("version", "INVALID_SEMVER", "error", f"Version '{version}' must follow SemVer"))

    metrics = card.get("evaluation_metrics")
    if isinstance(metrics, dict) and metrics:
        checks_passed += 1
        for m_name in required_metrics:
            if m_name not in metrics:
                issues.append(
                    ModelCardIssue(
                        f"evaluation_metrics.{m_name}",
                        "MISSING_METRIC",
                        "error",
                        f"Required metric '{m_name}' absent from evaluation_metrics",
                    )
                )
    else:
        issues.append(
            ModelCardIssue("evaluation_metrics", "MISSING_METRICS", "error", "evaluation_metrics must be a non-empty object")
        )

    for key in _RECOMMENDED_SECTIONS:
        val = card.get(key)
        if _is_non_empty_str(val) or (isinstance(val, list) and len(val) > 0):
            checks_passed += 1
        else:
            issues.append(
                ModelCardIssue(key, "MISSING_RECOMMENDED", "warning", f"Recommended section '{key}' is not documented")
            )

    summary = card.get("intended_use")
    if isinstance(summary, str) and 0 < len(summary.strip()) < 20:
        issues.append(
            ModelCardIssue("intended_use", "TOO_BRIEF", "warning", "intended_use should be descriptive (>= 20 chars)")
        )

    score = round(checks_passed / max(checks_total, 1), 4)
    has_error = any(item.severity == "error" for item in issues)
    return ModelCardValidationResult(ok=not has_error, completeness_score=score, issues=issues)
