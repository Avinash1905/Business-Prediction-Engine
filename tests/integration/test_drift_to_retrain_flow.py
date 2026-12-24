"""Integration test for the drift detection to retraining workflow."""

from __future__ import annotations

import math
import unittest
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class DriftSignal:
    """Summary of distribution shift for a single feature."""

    feature: str
    psi: float
    ks_stat: float
    reference_mean: float
    current_mean: float
    drifted: bool


@dataclass(frozen=True)
class RetrainJob:
    """Represents a triggered retraining job and its evaluation metrics."""

    job_id: str
    model_name: str
    trigger_features: Tuple[str, ...]
    candidate_version: str
    baseline_rmse: float
    candidate_rmse: float
    promoted: bool


@dataclass
class RegistryState:
    """In-memory model registry tracking active versions and audit logs."""

    active_version: str
    active_rmse: float
    history: List[RetrainJob] = field(default_factory=list)


def compute_psi(
    reference: Sequence[float],
    current: Sequence[float],
    bins: int = 10,
) -> float:
    """Compute Population Stability Index (PSI) between two numeric samples."""
    if not reference or not current:
        raise ValueError("reference and current samples must be non-empty")
    low = min(min(reference), min(current))
    high = max(max(reference), max(current))
    if math.isclose(low, high):
        return 0.0
    width = (high - low) / bins
    eps = 1e-6

    def _hist(values: Sequence[float]) -> List[float]:
        counts = [0] * bins
        for val in values:
            idx = int((val - low) / width)
            if idx >= bins:
                idx = bins - 1
            counts[idx] += 1
        total = float(len(values))
        return [max(c / total, eps) for c in counts]

    ref_p = _hist(reference)
    cur_p = _hist(current)
    return sum((c - r) * math.log(c / r) for r, c in zip(ref_p, cur_p))


def compute_ks(reference: Sequence[float], current: Sequence[float]) -> float:
    """Compute the two-sample Kolmogorov-Smirnov statistic."""
    r_sorted = sorted(reference)
    c_sorted = sorted(current)
    points = sorted(set(r_sorted) | set(c_sorted))
    r_idx = 0
    c_idx = 0
    r_len = float(len(r_sorted))
    c_len = float(len(c_sorted))
    max_diff = 0.0
    for pt in points:
        while r_idx < len(r_sorted) and r_sorted[r_idx] <= pt:
            r_idx += 1
        while c_idx < len(c_sorted) and c_sorted[c_idx] <= pt:
            c_idx += 1
        diff = abs((r_idx / r_len) - (c_idx / c_len))
        if diff > max_diff:
            max_diff = diff
    return max_diff


def evaluate_drift(
    reference_batch: Dict[str, Sequence[float]],
    current_batch: Dict[str, Sequence[float]],
    psi_threshold: float = 0.2,
    ks_threshold: float = 0.25,
) -> List[DriftSignal]:
    """Evaluate drift signals across shared features."""
    signals: List[DriftSignal] = []
    for name in sorted(reference_batch):
        if name not in current_batch:
            continue
        ref = reference_batch[name]
        cur = current_batch[name]
        psi = compute_psi(ref, cur)
        ks_stat = compute_ks(ref, cur)
        drifted = psi >= psi_threshold or ks_stat >= ks_threshold
        signals.append(
            DriftSignal(
                feature=name,
                psi=round(psi, 6),
                ks_stat=round(ks_stat, 6),
                reference_mean=sum(ref) / len(ref),
                current_mean=sum(cur) / len(cur),
                drifted=drifted,
            )
        )
    return signals


def run_drift_to_retrain(
    model_name: str,
    registry: RegistryState,
    reference_batch: Dict[str, Sequence[float]],
    current_batch: Dict[str, Sequence[float]],
    candidate_rmse: float,
    candidate_version: str,
    min_improvement_pct: float = 0.02,
) -> RetrainJob | None:
    """Trigger retraining and promote candidate if drift occurred and RMSE improves."""
    drifted = [s.feature for s in evaluate_drift(reference_batch, current_batch) if s.drifted]
    if not drifted:
        return None
    required_rmse = registry.active_rmse * (1.0 - min_improvement_pct)
    promoted = candidate_rmse <= required_rmse
    job = RetrainJob(
        job_id=f"retrain-{len(registry.history) + 1:03d}",
        model_name=model_name,
        trigger_features=tuple(drifted),
        candidate_version=candidate_version,
        baseline_rmse=registry.active_rmse,
        candidate_rmse=candidate_rmse,
        promoted=promoted,
    )
    registry.history.append(job)
    if promoted:
        registry.active_version = candidate_version
        registry.active_rmse = candidate_rmse
    return job


class TestDriftToRetrainFlow(unittest.TestCase):
    """End-to-end integration tests for drift-driven retraining."""

    def test_no_drift_skips_retraining(self) -> None:
        ref = {"price": [10.0 + i * 0.2 for i in range(40)], "visits": [100.0 + i for i in range(40)]}
        cur = {"price": [10.1 + i * 0.2 for i in range(40)], "visits": [100.5 + i for i in range(40)]}
        registry = RegistryState(active_version="v1.0.0", active_rmse=12.0)
        job = run_drift_to_retrain("demand", registry, ref, cur, candidate_rmse=11.0, candidate_version="v1.1.0")
        self.assertIsNone(job)
        self.assertEqual(registry.active_version, "v1.0.0")
        self.assertEqual(len(registry.history), 0)

    def test_drift_triggers_retrain_and_promotes_better_candidate(self) -> None:
        ref = {"price": [10.0 + i * 0.1 for i in range(50)], "promo": [0.0] * 40 + [1.0] * 10}
        cur = {"price": [18.0 + i * 0.1 for i in range(50)], "promo": [0.0] * 10 + [1.0] * 40}
        registry = RegistryState(active_version="v1.0.0", active_rmse=10.0)
        job = run_drift_to_retrain("demand", registry, ref, cur, candidate_rmse=9.2, candidate_version="v1.1.0")
        self.assertIsNotNone(job)
        assert job is not None
        self.assertTrue(job.promoted)
        self.assertIn("price", job.trigger_features)
        self.assertEqual(registry.active_version, "v1.1.0")
        self.assertAlmostEqual(registry.active_rmse, 9.2)

    def test_drift_triggers_retrain_but_blocks_regressing_candidate(self) -> None:
        ref = {"price": [5.0 + i * 0.1 for i in range(40)]}
        cur = {"price": [25.0 + i * 0.1 for i in range(40)]}
        registry = RegistryState(active_version="v2.0.0", active_rmse=8.5)
        job = run_drift_to_retrain("demand", registry, ref, cur, candidate_rmse=8.45, candidate_version="v2.1.0")
        self.assertIsNotNone(job)
        assert job is not None
        self.assertFalse(job.promoted)
        self.assertEqual(registry.active_version, "v2.0.0")
        self.assertEqual(len(registry.history), 1)


if __name__ == "__main__":
    unittest.main()
