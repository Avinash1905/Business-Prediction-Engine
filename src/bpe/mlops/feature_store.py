"""Offline/online feature store with leak-free point-in-time (as-of) joins."""

from __future__ import annotations

import bisect
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


def _ensure_utc(ts: datetime) -> datetime:
    if ts.tzinfo is None:
        return ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc)


@dataclass(frozen=True)
class FeatureSchema:
    """Expected feature name and Python type definition."""

    name: str
    dtype: type
    default: Any = None
    nullable: bool = True

    def validate(self, value: Any) -> Any:
        if value is None:
            if not self.nullable:
                raise ValueError(f"Feature {self.name!r} does not allow None.")
            return self.default
        if self.dtype is float and isinstance(value, int) and not isinstance(value, bool):
            return float(value)
        if not isinstance(value, self.dtype):
            raise TypeError(
                f"Feature {self.name!r} expected {self.dtype.__name__}, "
                f"got {type(value).__name__}."
            )
        return value


@dataclass(frozen=True)
class FeatureView:
    """Logical group of features sharing an entity key and freshness TTL."""

    name: str
    entity_key: str
    schemas: Tuple[FeatureSchema, ...]
    ttl: Optional[timedelta] = None

    @property
    def feature_names(self) -> List[str]:
        return [s.name for s in self.schemas]

    def validate_values(self, values: Mapping[str, Any]) -> Dict[str, Any]:
        validated: Dict[str, Any] = {}
        for schema in self.schemas:
            raw = values.get(schema.name, schema.default)
            validated[schema.name] = schema.validate(raw)
        return validated


@dataclass(frozen=True)
class FeatureRecord:
    """Single timestamped entity feature snapshot."""

    entity_id: str
    event_time: datetime
    values: Dict[str, Any]
    ingested_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class FeatureStore:
    """Dual offline/online feature store preventing temporal data leakage."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._views: Dict[str, FeatureView] = {}
        # view_name -> entity_id -> sorted list of (event_time, FeatureRecord)
        self._offline: Dict[str, Dict[str, List[Tuple[datetime, FeatureRecord]]]] = {}
        # view_name -> entity_id -> latest FeatureRecord
        self._online: Dict[str, Dict[str, FeatureRecord]] = {}

    def register_view(self, view: FeatureView) -> None:
        with self._lock:
            self._views[view.name] = view
            self._offline.setdefault(view.name, {})
            self._online.setdefault(view.name, {})

    def get_view(self, view_name: str) -> FeatureView:
        with self._lock:
            if view_name not in self._views:
                raise KeyError(f"Feature view {view_name!r} is not registered.")
            return self._views[view_name]

    def ingest(
        self,
        view_name: str,
        records: Sequence[Mapping[str, Any]],
        event_time_col: str = "event_time",
        materialize: bool = True,
    ) -> int:
        """Ingest validated rows into the offline store and optionally online cache."""
        with self._lock:
            view = self.get_view(view_name)
            offline_bucket = self._offline[view_name]
            online_bucket = self._online[view_name]
            count = 0

            for row in records:
                if view.entity_key not in row:
                    raise KeyError(f"Row missing entity key {view.entity_key!r}.")
                if event_time_col not in row:
                    raise KeyError(f"Row missing event time column {event_time_col!r}.")

                entity_id = str(row[view.entity_key])
                ts = _ensure_utc(row[event_time_col])
                vals = view.validate_values(row)
                rec = FeatureRecord(entity_id=entity_id, event_time=ts, values=vals)

                timeline = offline_bucket.setdefault(entity_id, [])
                times = [t for t, _ in timeline]
                pos = bisect.bisect_right(times, ts)
                timeline.insert(pos, (ts, rec))

                if materialize:
                    prev = online_bucket.get(entity_id)
                    if prev is None or ts >= prev.event_time:
                        online_bucket[entity_id] = rec
                count += 1
            return count

    def materialize_online(
        self,
        view_name: str,
        as_of: Optional[datetime] = None,
    ) -> int:
        """Refresh the online store from offline history up to `as_of`."""
        cutoff = _ensure_utc(as_of) if as_of is not None else None
        with self._lock:
            self.get_view(view_name)
            offline_bucket = self._offline[view_name]
            online_bucket = self._online[view_name]
            updated = 0
            for entity_id, timeline in offline_bucket.items():
                if not timeline:
                    continue
                if cutoff is None:
                    online_bucket[entity_id] = timeline[-1][1]
                    updated += 1
                else:
                    times = [t for t, _ in timeline]
                    idx = bisect.bisect_right(times, cutoff) - 1
                    if idx >= 0:
                        online_bucket[entity_id] = timeline[idx][1]
                        updated += 1
            return updated

    def get_online_features(
        self,
        view_name: str,
        entity_ids: Sequence[str],
        features: Optional[Sequence[str]] = None,
        now: Optional[datetime] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve latest materialized features respecting view TTL."""
        ref_now = _ensure_utc(now) if now is not None else datetime.now(timezone.utc)
        with self._lock:
            view = self.get_view(view_name)
            selected = list(features) if features is not None else view.feature_names
            defaults = {s.name: s.default for s in view.schemas}
            online_bucket = self._online[view_name]

            results: List[Dict[str, Any]] = []
            for raw_id in entity_ids:
                eid = str(raw_id)
                rec = online_bucket.get(eid)
                expired = (
                    rec is not None
                    and view.ttl is not None
                    and (ref_now - rec.event_time) > view.ttl
                )
                row_out: Dict[str, Any] = {view.entity_key: eid}
                for feat in selected:
                    if rec is None or expired:
                        row_out[feat] = defaults.get(feat)
                    else:
                        row_out[feat] = rec.values.get(feat, defaults.get(feat))
                results.append(row_out)
            return results

    def get_historical_features(
        self,
        entity_spine: Sequence[Mapping[str, Any]],
        view_names: Sequence[str],
        entity_key: str,
        timestamp_col: str = "event_time",
        max_age: Optional[timedelta] = None,
    ) -> List[Dict[str, Any]]:
        """Perform leak-free point-in-time as-of joins across multiple feature views."""
        with self._lock:
            views = [self.get_view(vn) for vn in view_names]
            joined: List[Dict[str, Any]] = []

            for spine_row in entity_spine:
                eid = str(spine_row[entity_key])
                target_ts = _ensure_utc(spine_row[timestamp_col])
                merged: Dict[str, Any] = dict(spine_row)

                for view in views:
                    defaults = {s.name: s.default for s in view.schemas}
                    timeline = self._offline[view.name].get(eid, [])
                    rec: Optional[FeatureRecord] = None
                    if timeline:
                        times = [t for t, _ in timeline]
                        idx = bisect.bisect_right(times, target_ts) - 1
                        if idx >= 0:
                            candidate = timeline[idx][1]
                            eff_ttl = max_age if max_age is not None else view.ttl
                            if eff_ttl is None or (target_ts - candidate.event_time) <= eff_ttl:
                                rec = candidate
                    for feat in view.feature_names:
                        col_name = f"{view.name}__{feat}" if feat in merged else feat
                        merged[col_name] = (
                            rec.values.get(feat, defaults.get(feat))
                            if rec is not None
                            else defaults.get(feat)
                        )
                joined.append(merged)
            return joined
