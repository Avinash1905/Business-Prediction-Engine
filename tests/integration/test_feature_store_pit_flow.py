"""Integration test for point-in-time (PIT) feature store joins."""

from __future__ import annotations

import unittest
from bisect import bisect_right
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Mapping, Optional, Sequence, Tuple


@dataclass(frozen=True)
class FeatureRecord:
    """Single versioned feature record stored for an entity."""

    entity_id: str
    feature_name: str
    event_time: datetime
    value: float


@dataclass(frozen=True)
class LabelRow:
    """Training observation requiring leakage-free feature lookup."""

    entity_id: str
    label_time: datetime
    label: int


@dataclass(frozen=True)
class JoinedRow:
    """Training row enriched with point-in-time features."""

    entity_id: str
    label_time: datetime
    label: int
    features: Dict[str, Optional[float]]
    stale_features: Tuple[str, ...]


class PointInTimeFeatureStore:
    """In-memory feature store supporting leakage-free as-of joins."""

    def __init__(self) -> None:
        self._index: Dict[Tuple[str, str], List[Tuple[datetime, float]]] = {}

    def ingest(self, records: Sequence[FeatureRecord]) -> int:
        """Ingest feature records and maintain sorted timestamp order."""
        grouped: Dict[Tuple[str, str], List[Tuple[datetime, float]]] = {}
        for rec in records:
            if rec.event_time.tzinfo is None:
                raise ValueError("event_time must be timezone-aware")
            key = (rec.entity_id, rec.feature_name)
            grouped.setdefault(key, []).append((rec.event_time, rec.value))

        count = 0
        for key, items in grouped.items():
            bucket = self._index.setdefault(key, [])
            bucket.extend(items)
            bucket.sort(key=lambda pair: pair[0])
            count += len(items)
        return count

    def lookup_as_of(
        self,
        entity_id: str,
        feature_name: str,
        as_of: datetime,
        max_staleness: Optional[timedelta] = None,
    ) -> Tuple[Optional[float], bool]:
        """Return (value, is_stale) for the latest event_time <= as_of."""
        if as_of.tzinfo is None:
            raise ValueError("as_of must be timezone-aware")
        bucket = self._index.get((entity_id, feature_name))
        if not bucket:
            return None, False
        timestamps = [pair[0] for pair in bucket]
        pos = bisect_right(timestamps, as_of) - 1
        if pos < 0:
            return None, False
        event_ts, value = bucket[pos]
        is_stale = False
        if max_staleness is not None and (as_of - event_ts) > max_staleness:
            is_stale = True
        return value, is_stale

    def join_labels(
        self,
        labels: Sequence[LabelRow],
        feature_names: Sequence[str],
        ttl_by_feature: Optional[Mapping[str, timedelta]] = None,
    ) -> List[JoinedRow]:
        """Perform point-in-time join across a batch of training labels."""
        results: List[JoinedRow] = []
        ttls = ttl_by_feature or {}
        for row in labels:
            values: Dict[str, Optional[float]] = {}
            stale: List[str] = []
            for fname in feature_names:
                val, is_stale = self.lookup_as_of(
                    entity_id=row.entity_id,
                    feature_name=fname,
                    as_of=row.label_time,
                    max_staleness=ttls.get(fname),
                )
                values[fname] = val
                if is_stale:
                    stale.append(fname)
            results.append(
                JoinedRow(
                    entity_id=row.entity_id,
                    label_time=row.label_time,
                    label=row.label,
                    features=values,
                    stale_features=tuple(stale),
                )
            )
        return results


class TestFeatureStorePitFlow(unittest.TestCase):
    """Verify leakage-free joins, staleness flags, and missing history."""

    def setUp(self) -> None:
        self.base = datetime(2026, 1, 10, 12, 0, tzinfo=timezone.utc)
        self.store = PointInTimeFeatureStore()
        self.store.ingest(
            [
                FeatureRecord("cust_1", "spend_30d", self.base - timedelta(days=5), 120.0),
                FeatureRecord("cust_1", "spend_30d", self.base - timedelta(days=1), 240.0),
                FeatureRecord("cust_1", "spend_30d", self.base + timedelta(hours=2), 999.0),
                FeatureRecord("cust_1", "tickets_7d", self.base - timedelta(days=10), 3.0),
                FeatureRecord("cust_2", "spend_30d", self.base + timedelta(days=1), 50.0),
            ]
        )

    def test_future_feature_values_are_excluded(self) -> None:
        labels = [LabelRow("cust_1", self.base, 1)]
        joined = self.store.join_labels(labels, ["spend_30d", "tickets_7d"])
        self.assertEqual(joined[0].features["spend_30d"], 240.0)
        self.assertEqual(joined[0].features["tickets_7d"], 3.0)

    def test_staleness_flag_is_raised_when_ttl_exceeded(self) -> None:
        labels = [LabelRow("cust_1", self.base, 0)]
        ttls = {"spend_30d": timedelta(days=3), "tickets_7d": timedelta(days=7)}
        joined = self.store.join_labels(labels, ["spend_30d", "tickets_7d"], ttl_by_feature=ttls)
        self.assertEqual(joined[0].stale_features, ("tickets_7d",))

    def test_missing_past_records_return_none(self) -> None:
        labels = [LabelRow("cust_2", self.base, 0)]
        joined = self.store.join_labels(labels, ["spend_30d", "tickets_7d"])
        self.assertIsNone(joined[0].features["spend_30d"])
        self.assertIsNone(joined[0].features["tickets_7d"])

    def test_naive_timestamps_are_rejected(self) -> None:
        naive = datetime(2026, 1, 10, 12, 0)
        with self.assertRaises(ValueError):
            self.store.ingest([FeatureRecord("cust_3", "x", naive, 1.0)])
        with self.assertRaises(ValueError):
            self.store.lookup_as_of("cust_1", "spend_30d", naive)


if __name__ == "__main__":
    unittest.main()
