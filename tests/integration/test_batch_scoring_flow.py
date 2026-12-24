"""Integration test for the batch scoring pipeline with dead-letter handling."""

from __future__ import annotations

import math
import unittest
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Sequence, Tuple


@dataclass(frozen=True)
class ScoringRecord:
    """Input entity record queued for batch inference."""

    entity_id: str
    features: Dict[str, float]


@dataclass(frozen=True)
class ScoredOutput:
    """Output score emitted for a successfully scored entity."""

    entity_id: str
    score: float
    risk_band: str
    batch_index: int


@dataclass(frozen=True)
class DeadLetterEntry:
    """Record routed to the dead-letter queue after validation or scoring failure."""

    entity_id: str
    reason: str
    batch_index: int


@dataclass
class BatchRunSummary:
    """Aggregate report returned by the batch scoring job."""

    total_input: int
    scored: List[ScoredOutput] = field(default_factory=list)
    dead_letters: List[DeadLetterEntry] = field(default_factory=list)
    batches_processed: int = 0


def assign_risk_band(score: float) -> str:
    """Map probability score in [0, 1] into a business risk band."""
    if score >= 0.75:
        return "high"
    if score >= 0.40:
        return "medium"
    return "low"


def logistic_scorer(weights: Mapping[str, float], bias: float = 0.0) -> Callable[[Dict[str, float]], float]:
    """Build a deterministic logistic scoring function."""

    def _score(features: Dict[str, float]) -> float:
        logit = bias + sum(w * features.get(k, 0.0) for k, w in weights.items())
        logit = max(-30.0, min(30.0, logit))
        return round(1.0 / (1.0 + math.exp(-logit)), 6)

    return _score


def validate_features(
    features: Mapping[str, float],
    required_keys: Sequence[str],
) -> Tuple[bool, str]:
    """Validate that required features exist and are finite numbers."""
    for key in required_keys:
        if key not in features:
            return False, f"missing:{key}"
        val = features[key]
        if not isinstance(val, (int, float)) or math.isnan(val) or math.isinf(val):
            return False, f"non_finite:{key}"
    return True, ""


def run_batch_scoring(
    records: Sequence[ScoringRecord],
    required_features: Sequence[str],
    scorer: Callable[[Dict[str, float]], float],
    batch_size: int = 3,
) -> BatchRunSummary:
    """Score records in mini-batches, isolating invalid rows in dead letters."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    summary = BatchRunSummary(total_input=len(records))
    seen_ids: set[str] = set()

    for batch_idx, start in enumerate(range(0, len(records), batch_size)):
        chunk = records[start : start + batch_size]
        summary.batches_processed += 1
        for rec in chunk:
            if rec.entity_id in seen_ids:
                summary.dead_letters.append(
                    DeadLetterEntry(rec.entity_id, "duplicate_entity_id", batch_idx)
                )
                continue
            seen_ids.add(rec.entity_id)

            ok, reason = validate_features(rec.features, required_features)
            if not ok:
                summary.dead_letters.append(DeadLetterEntry(rec.entity_id, reason, batch_idx))
                continue

            try:
                raw_score = scorer(rec.features)
            except Exception as exc:  # noqa: BLE001 - isolate bad rows in batch flow
                summary.dead_letters.append(DeadLetterEntry(rec.entity_id, f"scorer_error:{exc}", batch_idx))
                continue

            clamped = max(0.0, min(1.0, raw_score))
            summary.scored.append(
                ScoredOutput(
                    entity_id=rec.entity_id,
                    score=clamped,
                    risk_band=assign_risk_band(clamped),
                    batch_index=batch_idx,
                )
            )
    return summary


class TestBatchScoringFlow(unittest.TestCase):
    """Integration tests for batching, validation, deduplication, and DLQ."""

    def test_batch_scoring_routes_bad_and_duplicate_rows_to_dlq(self) -> None:
        records = [
            ScoringRecord("u1", {"tenure": 2.0, "tickets": 6.0}),
            ScoringRecord("u2", {"tenure": 36.0, "tickets": 0.0}),
            ScoringRecord("u3", {"tenure": 12.0}),
            ScoringRecord("u4", {"tenure": float("nan"), "tickets": 1.0}),
            ScoringRecord("u1", {"tenure": 5.0, "tickets": 2.0}),
        ]
        scorer = logistic_scorer({"tenure": -0.08, "tickets": 0.55}, bias=-0.5)
        summary = run_batch_scoring(records, ["tenure", "tickets"], scorer, batch_size=2)

        self.assertEqual(summary.total_input, 5)
        self.assertEqual(summary.batches_processed, 3)
        self.assertEqual([s.entity_id for s in summary.scored], ["u1", "u2"])
        self.assertEqual(summary.scored[0].risk_band, "high")
        self.assertEqual(summary.scored[1].risk_band, "low")
        reasons = {d.entity_id: d.reason for d in summary.dead_letters}
        self.assertEqual(reasons["u3"], "missing:tickets")
        self.assertEqual(reasons["u4"], "non_finite:tenure")
        self.assertEqual(reasons["u1"], "duplicate_entity_id")

    def test_invalid_batch_size_raises(self) -> None:
        scorer = logistic_scorer({"x": 1.0})
        with self.assertRaises(ValueError):
            run_batch_scoring([], ["x"], scorer, batch_size=0)


if __name__ == "__main__":
    unittest.main()
