"""Model registry with semantic versioning, stage promotion, and audit trail."""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional


class ModelStage(str, Enum):
    """Lifecycle stages for registered model artifacts."""

    NONE = "none"
    STAGING = "staging"
    PRODUCTION = "production"
    ARCHIVED = "archived"


_ALLOWED_TRANSITIONS = {
    ModelStage.NONE: {ModelStage.STAGING, ModelStage.PRODUCTION, ModelStage.ARCHIVED},
    ModelStage.STAGING: {ModelStage.PRODUCTION, ModelStage.ARCHIVED, ModelStage.NONE},
    ModelStage.PRODUCTION: {ModelStage.ARCHIVED, ModelStage.STAGING},
    ModelStage.ARCHIVED: {ModelStage.STAGING, ModelStage.PRODUCTION},
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _artifact_digest(artifact_uri: str, params: Dict[str, Any]) -> str:
    payload = json.dumps({"uri": artifact_uri, "params": params}, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class StageTransition:
    """Immutable audit record of a stage change."""

    version: int
    from_stage: ModelStage
    to_stage: ModelStage
    actor: str
    reason: str
    timestamp: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "from_stage": self.from_stage.value,
            "to_stage": self.to_stage.value,
            "actor": self.actor,
            "reason": self.reason,
            "timestamp": self.timestamp,
        }


@dataclass
class ModelVersion:
    """Metadata record describing a single registered model version."""

    name: str
    version: int
    artifact_uri: str
    checksum: str
    stage: ModelStage = ModelStage.NONE
    metrics: Dict[str, float] = field(default_factory=dict)
    params: Dict[str, Any] = field(default_factory=dict)
    tags: Dict[str, str] = field(default_factory=dict)
    run_id: Optional[str] = None
    description: str = ""
    created_at: str = field(default_factory=_utc_now_iso)
    updated_at: str = field(default_factory=_utc_now_iso)
    history: List[StageTransition] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "artifact_uri": self.artifact_uri,
            "checksum": self.checksum,
            "stage": self.stage.value,
            "metrics": dict(self.metrics),
            "params": dict(self.params),
            "tags": dict(self.tags),
            "run_id": self.run_id,
            "description": self.description,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "history": [t.to_dict() for t in self.history],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelVersion":
        history = [
            StageTransition(
                version=int(item["version"]),
                from_stage=ModelStage(item["from_stage"]),
                to_stage=ModelStage(item["to_stage"]),
                actor=item["actor"],
                reason=item["reason"],
                timestamp=item["timestamp"],
            )
            for item in data.get("history", [])
        ]
        return cls(
            name=data["name"],
            version=int(data["version"]),
            artifact_uri=data["artifact_uri"],
            checksum=data["checksum"],
            stage=ModelStage(data.get("stage", "none")),
            metrics={k: float(v) for k, v in data.get("metrics", {}).items()},
            params=dict(data.get("params", {})),
            tags={k: str(v) for k, v in data.get("tags", {}).items()},
            run_id=data.get("run_id"),
            description=data.get("description", ""),
            created_at=data.get("created_at", _utc_now_iso()),
            updated_at=data.get("updated_at", _utc_now_iso()),
            history=history,
        )


class ModelRegistry:
    """Thread-safe model registry with stage promotion, comparison, and persistence."""

    def __init__(self, storage_path: Optional[str | Path] = None) -> None:
        self._lock = threading.RLock()
        self._models: Dict[str, Dict[int, ModelVersion]] = {}
        self.storage_path = Path(storage_path) if storage_path is not None else None
        if self.storage_path is not None and self.storage_path.exists():
            self.load_json(self.storage_path)

    def register(
        self,
        name: str,
        artifact_uri: str,
        metrics: Optional[Dict[str, float]] = None,
        params: Optional[Dict[str, Any]] = None,
        tags: Optional[Dict[str, str]] = None,
        run_id: Optional[str] = None,
        description: str = "",
        stage: ModelStage = ModelStage.NONE,
    ) -> ModelVersion:
        if not name or not name.strip():
            raise ValueError("Model name must be non-empty.")
        if not artifact_uri or not artifact_uri.strip():
            raise ValueError("artifact_uri must be non-empty.")
        with self._lock:
            versions = self._models.setdefault(name, {})
            next_version = max(versions.keys(), default=0) + 1
            params_copy = dict(params or {})
            mv = ModelVersion(
                name=name,
                version=next_version,
                artifact_uri=artifact_uri,
                checksum=_artifact_digest(artifact_uri, params_copy),
                stage=stage,
                metrics={k: float(v) for k, v in (metrics or {}).items()},
                params=params_copy,
                tags={k: str(v) for k, v in (tags or {}).items()},
                run_id=run_id,
                description=description,
            )
            versions[next_version] = mv
            if self.storage_path is not None:
                self.save_json(self.storage_path)
            return mv

    def get(self, name: str, version: int) -> ModelVersion:
        with self._lock:
            versions = self._models.get(name)
            if not versions or version not in versions:
                raise KeyError(f"Model {name!r} version {version} not found.")
            return versions[version]

    def get_by_stage(self, name: str, stage: ModelStage) -> Optional[ModelVersion]:
        with self._lock:
            versions = self._models.get(name, {})
            matches = [mv for mv in versions.values() if mv.stage == stage]
            return max(matches, key=lambda m: m.version) if matches else None

    def list_models(self) -> List[str]:
        with self._lock:
            return sorted(self._models.keys())

    def list_versions(
        self,
        name: str,
        stage: Optional[ModelStage] = None,
    ) -> List[ModelVersion]:
        with self._lock:
            versions = self._models.get(name, {})
            items = list(versions.values())
            if stage is not None:
                items = [m for m in items if m.stage == stage]
            return sorted(items, key=lambda m: m.version)

    def promote(
        self,
        name: str,
        version: int,
        to_stage: ModelStage,
        actor: str = "system",
        reason: str = "",
        archive_existing: bool = True,
    ) -> ModelVersion:
        with self._lock:
            target = self.get(name, version)
            if target.stage == to_stage:
                return target
            allowed = _ALLOWED_TRANSITIONS.get(target.stage, set())
            if to_stage not in allowed:
                raise ValueError(
                    f"Illegal transition from {target.stage.value} to {to_stage.value}."
                )

            now = _utc_now_iso()
            if archive_existing and to_stage in (ModelStage.PRODUCTION, ModelStage.STAGING):
                for existing in self._models[name].values():
                    if existing.version != version and existing.stage == to_stage:
                        old_stage = existing.stage
                        existing.stage = ModelStage.ARCHIVED
                        existing.updated_at = now
                        existing.history.append(
                            StageTransition(
                                version=existing.version,
                                from_stage=old_stage,
                                to_stage=ModelStage.ARCHIVED,
                                actor=actor,
                                reason=f"Replaced by v{version}",
                                timestamp=now,
                            )
                        )

            prev_stage = target.stage
            target.stage = to_stage
            target.updated_at = now
            target.history.append(
                StageTransition(
                    version=target.version,
                    from_stage=prev_stage,
                    to_stage=to_stage,
                    actor=actor,
                    reason=reason,
                    timestamp=now,
                )
            )
            if self.storage_path is not None:
                self.save_json(self.storage_path)
            return target

    def rollback_production(
        self,
        name: str,
        actor: str = "system",
        reason: str = "rollback",
    ) -> ModelVersion:
        """Promote the most recently archived version back to production."""
        with self._lock:
            archived = self.list_versions(name, stage=ModelStage.ARCHIVED)
            if not archived:
                raise ValueError(f"No archived versions available to roll back {name!r}.")
            candidate = max(archived, key=lambda m: m.updated_at)
            return self.promote(
                name=name,
                version=candidate.version,
                to_stage=ModelStage.PRODUCTION,
                actor=actor,
                reason=reason,
                archive_existing=True,
            )

    def compare_versions(
        self,
        name: str,
        version_a: int,
        version_b: int,
    ) -> Dict[str, Dict[str, Optional[float]]]:
        """Compute metric deltas (version_b - version_a) across shared and unique keys."""
        mv_a = self.get(name, version_a)
        mv_b = self.get(name, version_b)
        keys = sorted(set(mv_a.metrics) | set(mv_b.metrics))
        diff: Dict[str, Dict[str, Optional[float]]] = {}
        for key in keys:
            va = mv_a.metrics.get(key)
            vb = mv_b.metrics.get(key)
            delta = (vb - va) if (va is not None and vb is not None) else None
            diff[key] = {"a": va, "b": vb, "delta": delta}
        return diff

    def save_json(self, path: str | Path) -> None:
        with self._lock:
            target = Path(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                name: {str(ver): mv.to_dict() for ver, mv in versions.items()}
                for name, versions in self._models.items()
            }
            target.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    def load_json(self, path: str | Path) -> None:
        with self._lock:
            source = Path(path)
            payload = json.loads(source.read_text(encoding="utf-8"))
            self._models = {
                name: {int(ver): ModelVersion.from_dict(mv) for ver, mv in versions.items()}
                for name, versions in payload.items()
            }
