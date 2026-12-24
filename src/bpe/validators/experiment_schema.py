"""Validator for online experiment specification schemas."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Sequence


@dataclass(frozen=True)
class SchemaIssue:
    """Single experiment specification validation error or warning."""

    field: str
    code: str
    severity: str
    message: str


@dataclass
class ExperimentSchemaResult:
    """Validation outcome for an experiment definition payload."""

    ok: bool
    experiment_id: str
    issues: List[SchemaIssue] = field(default_factory=list)


def _validate_variants(variants: object) -> List[SchemaIssue]:
    """Validate variant names, uniqueness, control flag, and traffic weights."""
    issues: List[SchemaIssue] = []
    if not isinstance(variants, list) or len(variants) < 2:
        issues.append(SchemaIssue("variants", "MIN_VARIANTS", "error", "At least 2 variants are required"))
        return issues

    seen_names: set[str] = set()
    weight_sum = 0.0
    control_count = 0

    for idx, item in enumerate(variants):
        prefix = f"variants[{idx}]"
        if not isinstance(item, dict):
            issues.append(SchemaIssue(prefix, "INVALID_TYPE", "error", "Variant must be an object"))
            continue
        name = item.get("name")
        weight = item.get("weight")
        is_control = item.get("is_control", False)

        if not isinstance(name, str) or not name.strip():
            issues.append(SchemaIssue(f"{prefix}.name", "INVALID_NAME", "error", "Variant name must be non-empty string"))
        elif name in seen_names:
            issues.append(SchemaIssue(f"{prefix}.name", "DUPLICATE_NAME", "error", f"Duplicate variant '{name}'"))
        else:
            seen_names.add(name)

        if not isinstance(weight, (int, float)) or isinstance(weight, bool) or not (0.0 < float(weight) <= 1.0):
            issues.append(SchemaIssue(f"{prefix}.weight", "INVALID_WEIGHT", "error", "Weight must be in (0, 1]"))
        else:
            weight_sum += float(weight)

        if is_control:
            control_count += 1

    if control_count != 1:
        issues.append(SchemaIssue("variants", "CONTROL_COUNT", "error", f"Expected exactly 1 control, found {control_count}"))
    if weight_sum > 0 and not math.isclose(weight_sum, 1.0, abs_tol=1e-4):
        issues.append(SchemaIssue("variants", "WEIGHT_SUM", "error", f"Variant weights sum to {weight_sum:.4f}, expected 1.0"))
    return issues


def validate_experiment_schema(payload: Mapping[str, object]) -> ExperimentSchemaResult:
    """Validate an experiment JSON-like dictionary before launch."""
    issues: List[SchemaIssue] = []
    exp_id = str(payload.get("experiment_id", ""))

    for req in ("experiment_id", "owner", "primary_metric", "variants", "alpha", "power"):
        if req not in payload:
            issues.append(SchemaIssue(req, "MISSING_FIELD", "error", f"Missing required field '{req}'"))

    if not exp_id.strip():
        issues.append(SchemaIssue("experiment_id", "EMPTY_ID", "error", "experiment_id must be non-empty"))

    alpha = payload.get("alpha")
    if isinstance(alpha, (int, float)) and not isinstance(alpha, bool):
        if not (0.001 <= float(alpha) <= 0.2):
            issues.append(SchemaIssue("alpha", "INVALID_ALPHA", "error", "alpha must be in [0.001, 0.2]"))
    elif "alpha" in payload:
        issues.append(SchemaIssue("alpha", "INVALID_TYPE", "error", "alpha must be numeric"))

    power = payload.get("power")
    if isinstance(power, (int, float)) and not isinstance(power, bool):
        if not (0.5 <= float(power) < 1.0):
            issues.append(SchemaIssue("power", "INVALID_POWER", "error", "power must be in [0.5, 1.0)"))
    elif "power" in payload:
        issues.append(SchemaIssue("power", "INVALID_TYPE", "error", "power must be numeric"))

    if "variants" in payload:
        issues.extend(_validate_variants(payload["variants"]))

    guardrails: Sequence[object] = payload.get("guardrail_metrics", [])  # type: ignore[assignment]
    if isinstance(guardrails, list) and not guardrails:
        issues.append(SchemaIssue("guardrail_metrics", "NO_GUARDRAILS", "warning", "Consider declaring guardrail metrics"))

    min_days = payload.get("min_duration_days")
    if min_days is not None and (not isinstance(min_days, int) or min_days < 7):
        issues.append(
            SchemaIssue("min_duration_days", "SHORT_DURATION", "warning", "Experiments shorter than 7 days risk novelty bias")
        )

    has_error = any(i.severity == "error" for i in issues)
    return ExperimentSchemaResult(ok=not has_error, experiment_id=exp_id, issues=issues)
