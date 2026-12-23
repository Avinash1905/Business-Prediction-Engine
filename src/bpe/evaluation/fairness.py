"""Subgroup fairness auditing and generic slice-level performance evaluation."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .classification_metrics import confusion_matrix


@dataclass(frozen=True)
class GroupFairnessMetrics:
    """Binary classification metrics computed for a single protected subgroup."""

    group: str
    count: int
    base_rate: float
    positive_prediction_rate: float
    true_positive_rate: float
    false_positive_rate: float
    precision: float
    accuracy: float
    mean_score: float
    calibration_gap: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class FairnessAuditReport:
    """Cross-group fairness disparity metrics and compliance flags."""

    threshold: float
    groups: Dict[str, GroupFairnessMetrics]
    demographic_parity_diff: float
    demographic_parity_ratio: float
    equal_opportunity_diff: float
    equalized_odds_diff: float
    predictive_parity_diff: float
    disparate_impact_pass: bool
    warnings: List[str]

    def to_dict(self) -> Dict[str, object]:
        return {
            "threshold": self.threshold,
            "groups": {k: v.to_dict() for k, v in self.groups.items()},
            "demographic_parity_diff": self.demographic_parity_diff,
            "demographic_parity_ratio": self.demographic_parity_ratio,
            "equal_opportunity_diff": self.equal_opportunity_diff,
            "equalized_odds_diff": self.equalized_odds_diff,
            "predictive_parity_diff": self.predictive_parity_diff,
            "disparate_impact_pass": self.disparate_impact_pass,
            "warnings": list(self.warnings),
        }


def _group_indices(groups: Sequence[str]) -> Dict[str, List[int]]:
    buckets: Dict[str, List[int]] = defaultdict(list)
    for idx, g in enumerate(groups):
        buckets[str(g)].append(idx)
    return dict(buckets)


def audit_binary_fairness(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    sensitive_attr: Sequence[str],
    threshold: float = 0.5,
    disparate_impact_floor: float = 0.8,
    min_group_size: int = 10,
) -> FairnessAuditReport:
    """Audit binary predictions for parity, equal opportunity, and equalized odds."""
    n = len(y_true)
    if n == 0 or len(y_prob) != n or len(sensitive_attr) != n:
        raise ValueError("y_true, y_prob, and sensitive_attr must be non-empty and equal length.")

    buckets = _group_indices(sensitive_attr)
    if len(buckets) < 2:
        raise ValueError("Fairness audit requires at least two distinct subgroups.")

    group_metrics: Dict[str, GroupFairnessMetrics] = {}
    warnings: List[str] = []

    for group_name, idxs in sorted(buckets.items()):
        gt = [int(y_true[i]) for i in idxs]
        gp = [float(y_prob[i]) for i in idxs]
        if len(idxs) < min_group_size:
            warnings.append(
                f"Subgroup {group_name!r} has small sample size ({len(idxs)} < {min_group_size})."
            )
        cm = confusion_matrix(gt, gp, threshold=threshold)
        base_rate = sum(gt) / len(gt)
        ppr = (cm.tp + cm.fp) / cm.total if cm.total else 0.0
        mean_score = sum(gp) / len(gp)
        group_metrics[group_name] = GroupFairnessMetrics(
            group=group_name,
            count=len(idxs),
            base_rate=base_rate,
            positive_prediction_rate=ppr,
            true_positive_rate=cm.recall,
            false_positive_rate=cm.false_positive_rate,
            precision=cm.precision,
            accuracy=cm.accuracy,
            mean_score=mean_score,
            calibration_gap=mean_score - base_rate,
        )

    pprs = [m.positive_prediction_rate for m in group_metrics.values()]
    tprs = [m.true_positive_rate for m in group_metrics.values()]
    fprs = [m.false_positive_rate for m in group_metrics.values()]
    precs = [m.precision for m in group_metrics.values()]

    dp_diff = max(pprs) - min(pprs)
    dp_ratio = (min(pprs) / max(pprs)) if max(pprs) > 0.0 else 1.0
    eo_diff = max(tprs) - min(tprs)
    fpr_diff = max(fprs) - min(fprs)
    eq_odds_diff = max(eo_diff, fpr_diff)
    pp_diff = max(precs) - min(precs)
    di_pass = dp_ratio >= disparate_impact_floor

    if not di_pass:
        warnings.append(
            f"Disparate impact ratio {dp_ratio:.3f} is below threshold {disparate_impact_floor:.2f}."
        )
    if eq_odds_diff > 0.15:
        warnings.append(
            f"Equalized odds gap {eq_odds_diff:.3f} exceeds 0.15 guideline."
        )

    return FairnessAuditReport(
        threshold=threshold,
        groups=group_metrics,
        demographic_parity_diff=dp_diff,
        demographic_parity_ratio=dp_ratio,
        equal_opportunity_diff=eo_diff,
        equalized_odds_diff=eq_odds_diff,
        predictive_parity_diff=pp_diff,
        disparate_impact_pass=di_pass,
        warnings=warnings,
    )


MetricFn = Callable[[Sequence[float], Sequence[float]], float]


@dataclass(frozen=True)
class SliceResult:
    """Performance metrics evaluated on a single data slice."""

    slice_name: str
    count: int
    share: float
    metrics: Dict[str, float]


@dataclass(frozen=True)
class SliceReport:
    """Slice performance audit with overall baseline and worst-slice summary."""

    overall: Dict[str, float]
    slices: Dict[str, SliceResult]
    worst_slices: Dict[str, Tuple[str, float]]

    def to_dict(self) -> Dict[str, object]:
        return {
            "overall": dict(self.overall),
            "slices": {k: asdict(v) for k, v in self.slices.items()},
            "worst_slices": dict(self.worst_slices),
        }


def slice_performance(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    slice_labels: Sequence[str],
    metrics: Mapping[str, MetricFn],
    higher_is_better: Optional[Mapping[str, bool]] = None,
) -> SliceReport:
    """Evaluate arbitrary metrics overall and across categorical slices."""
    n = len(y_true)
    if n == 0 or len(y_pred) != n or len(slice_labels) != n:
        raise ValueError("y_true, y_pred, and slice_labels must be non-empty and equal length.")
    if not metrics:
        raise ValueError("At least one metric function must be provided.")

    hib = dict(higher_is_better or {})
    overall = {name: float(fn(y_true, y_pred)) for name, fn in metrics.items()}
    buckets = _group_indices(slice_labels)
    slice_results: Dict[str, SliceResult] = {}

    for label, idxs in sorted(buckets.items()):
        yt_s = [y_true[i] for i in idxs]
        yp_s = [y_pred[i] for i in idxs]
        vals = {name: float(fn(yt_s, yp_s)) for name, fn in metrics.items()}
        slice_results[label] = SliceResult(
            slice_name=label,
            count=len(idxs),
            share=len(idxs) / n,
            metrics=vals,
        )

    worst: Dict[str, Tuple[str, float]] = {}
    for metric_name in metrics:
        is_higher = hib.get(metric_name, True)
        selector = min if is_higher else max
        chosen = selector(
            slice_results.values(),
            key=lambda sr: sr.metrics[metric_name],
        )
        worst[metric_name] = (chosen.slice_name, chosen.metrics[metric_name])

    return SliceReport(
        overall=overall,
        slices=slice_results,
        worst_slices=worst,
    )
