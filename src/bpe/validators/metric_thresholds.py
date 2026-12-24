"""Validator for model evaluation metrics against release SLA thresholds."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Sequence


@dataclass(frozen=True)
class MetricRule:
    """Single threshold rule for a named metric."""

    metric: str
    operator: str  # ">=", ">", "<=", "<"
    threshold: float
    severity: str = "error"
    description: str = ""


@dataclass(frozen=True)
class MetricCheckOutcome:
    """Evaluation result of one metric rule."""

    metric: str
    observed: float | None
    operator: str
    threshold: float
    passed: bool
    severity: str
    message: str


@dataclass
class MetricThresholdReport:
    """Aggregate SLA check outcome across all configured metric rules."""

    ok: bool
    passed_count: int
    failed_count: int
    outcomes: List[MetricCheckOutcome] = field(default_factory=list)


def _compare(observed: float, operator: str, threshold: float) -> bool:
    """Evaluate numeric comparison according to operator string."""
    if operator == ">=":
        return observed >= threshold
    if operator == ">":
        return observed > threshold
    if operator == "<=":
        return observed <= threshold
    if operator == "<":
        return observed < threshold
    raise ValueError(f"Unsupported operator: {operator}")


def default_regression_rules(max_rmse: float, min_r2: float = 0.65) -> List[MetricRule]:
    """Return standard SLA rules for forecasting/regression models."""
    return [
        MetricRule("rmse", "<=", max_rmse, "error", "RMSE must remain within SLA ceiling"),
        MetricRule("r_squared", ">=", min_r2, "error", "Explained variance floor"),
        MetricRule("mape_pct", "<=", 25.0, "warning", "MAPE advisory guardrail"),
    ]


def default_classification_rules() -> List[MetricRule]:
    """Return standard SLA rules for binary classification models."""
    return [
        MetricRule("roc_auc", ">=", 0.72, "error", "Discrimination floor"),
        MetricRule("f1", ">=", 0.55, "error", "Harmonic precision/recall floor"),
        MetricRule("ece", "<=", 0.08, "warning", "Expected calibration error guardrail"),
    ]


def validate_metric_thresholds(
    metrics: Mapping[str, float],
    rules: Sequence[MetricRule],
) -> MetricThresholdReport:
    """Evaluate observed metrics dict against a list of MetricRule objects."""
    outcomes: List[MetricCheckOutcome] = []
    passed_count = 0
    failed_count = 0

    for rule in rules:
        if rule.metric not in metrics:
            outcomes.append(
                MetricCheckOutcome(
                    metric=rule.metric,
                    observed=None,
                    operator=rule.operator,
                    threshold=rule.threshold,
                    passed=False,
                    severity=rule.severity,
                    message=f"Metric '{rule.metric}' missing from evaluation output",
                )
            )
            failed_count += 1
            continue

        val = float(metrics[rule.metric])
        if not math.isfinite(val):
            outcomes.append(
                MetricCheckOutcome(
                    metric=rule.metric,
                    observed=val,
                    operator=rule.operator,
                    threshold=rule.threshold,
                    passed=False,
                    severity=rule.severity,
                    message=f"Metric '{rule.metric}' is non-finite",
                )
            )
            failed_count += 1
            continue

        ok = _compare(val, rule.operator, rule.threshold)
        if ok:
            passed_count += 1
            msg = f"{rule.metric}={val:.4f} satisfies {rule.operator} {rule.threshold:.4f}"
        else:
            failed_count += 1
            msg = f"{rule.metric}={val:.4f} violates {rule.operator} {rule.threshold:.4f}"

        outcomes.append(
            MetricCheckOutcome(
                metric=rule.metric,
                observed=round(val, 6),
                operator=rule.operator,
                threshold=rule.threshold,
                passed=ok,
                severity=rule.severity,
                message=msg,
            )
        )

    blocking_fail = any((not o.passed) and o.severity == "error" for o in outcomes)
    return MetricThresholdReport(
        ok=not blocking_fail,
        passed_count=passed_count,
        failed_count=failed_count,
        outcomes=outcomes,
    )
