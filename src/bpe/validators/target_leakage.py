"""Detector for potential target leakage in engineered feature matrices."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Sequence


_SUSPICIOUS_TOKENS = (
    "target",
    "label",
    "outcome",
    "actual",
    "future",
    "next_",
    "post_",
    "refunded_at",
    "churned_at",
)


@dataclass(frozen=True)
class LeakageFinding:
    """Single feature flagged as a potential target leakage risk."""

    feature: str
    reason: str
    severity: str
    correlation: float


@dataclass
class LeakageAuditResult:
    """Audit result listing flagged features and correlation scores."""

    ok: bool
    findings: List[LeakageFinding] = field(default_factory=list)
    correlations: Dict[str, float] = field(default_factory=dict)


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Compute Pearson correlation coefficient safely."""
    n = len(xs)
    if n < 3:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = sum((x - mx) ** 2 for x in xs)
    dy = sum((y - my) ** 2 for y in ys)
    denom = math.sqrt(dx * dy)
    if denom < 1e-12:
        return 0.0
    return max(-1.0, min(1.0, num / denom))


def _check_name_heuristics(feature_name: str, target_name: str) -> bool:
    """Return True if a feature name suggests post-outcome or target cloning."""
    low = feature_name.lower()
    tgt = target_name.lower()
    if low == tgt:
        return True
    if tgt and tgt in low and any(tag in low for tag in ("_raw", "_copy", "_future", "_next")):
        return True
    return any(token in low for token in _SUSPICIOUS_TOKENS)


def validate_target_leakage(
    features: Mapping[str, Sequence[float]],
    target: Sequence[float],
    target_name: str = "target",
    corr_error_threshold: float = 0.96,
    corr_warn_threshold: float = 0.85,
) -> LeakageAuditResult:
    """Inspect numeric features for exact copies, name leaks, and extreme correlation."""
    findings: List[LeakageFinding] = []
    correlations: Dict[str, float] = {}

    if not target:
        return LeakageAuditResult(ok=False, findings=[LeakageFinding("*", "Empty target vector", "error", 0.0)])

    for name in sorted(features):
        col = features[name]
        if len(col) != len(target):
            findings.append(LeakageFinding(name, "Length mismatch with target", "error", 0.0))
            continue

        corr = round(_pearson(col, target), 4)
        correlations[name] = corr
        abs_corr = abs(corr)

        if _check_name_heuristics(name, target_name):
            findings.append(
                LeakageFinding(
                    name,
                    f"Suspicious feature name indicating potential leakage (r={corr:.3f})",
                    "warning" if abs_corr < corr_error_threshold else "error",
                    corr,
                )
            )

        exact_matches = sum(1 for a, b in zip(col, target) if math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9))
        if exact_matches == len(target):
            findings.append(LeakageFinding(name, "Feature is identical to target", "error", corr))
        elif abs_corr >= corr_error_threshold:
            findings.append(
                LeakageFinding(
                    name,
                    f"Extreme target correlation |r|={abs_corr:.3f} >= {corr_error_threshold:.2f}",
                    "error",
                    corr,
                )
            )
        elif abs_corr >= corr_warn_threshold:
            findings.append(
                LeakageFinding(
                    name,
                    f"High target correlation |r|={abs_corr:.3f} >= {corr_warn_threshold:.2f}",
                    "warning",
                    corr,
                )
            )

    has_error = any(f.severity == "error" for f in findings)
    return LeakageAuditResult(ok=not has_error, findings=findings, correlations=correlations)
