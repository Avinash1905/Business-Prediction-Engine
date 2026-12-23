"""Lightweight experiment tracker for parameters, step metrics, and runs."""

from __future__ import annotations

import json
import threading
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional


class RunStatus(str, Enum):
    RUNNING = "running"
    FINISHED = "finished"
    FAILED = "failed"
    KILLED = "killed"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class MetricPoint:
    """Single logged metric observation at a training step."""

    step: int
    value: float
    timestamp: str


@dataclass
class ExperimentRun:
    """Complete record of a single training or evaluation run."""

    run_id: str
    experiment_name: str
    run_name: str
    status: RunStatus = RunStatus.RUNNING
    params: Dict[str, Any] = field(default_factory=dict)
    metrics: Dict[str, List[MetricPoint]] = field(default_factory=dict)
    tags: Dict[str, str] = field(default_factory=dict)
    artifacts: Dict[str, str] = field(default_factory=dict)
    error_message: Optional[str] = None
    started_at: str = field(default_factory=_now_iso)
    ended_at: Optional[str] = None

    @property
    def latest_metrics(self) -> Dict[str, float]:
        return {k: pts[-1].value for k, pts in self.metrics.items() if pts}

    def duration_seconds(self) -> Optional[float]:
        if self.ended_at is None:
            return None
        start = datetime.fromisoformat(self.started_at)
        end = datetime.fromisoformat(self.ended_at)
        return (end - start).total_seconds()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "experiment_name": self.experiment_name,
            "run_name": self.run_name,
            "status": self.status.value,
            "params": dict(self.params),
            "metrics": {
                k: [{"step": p.step, "value": p.value, "timestamp": p.timestamp} for p in pts]
                for k, pts in self.metrics.items()
            },
            "tags": dict(self.tags),
            "artifacts": dict(self.artifacts),
            "error_message": self.error_message,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExperimentRun":
        metrics = {
            k: [MetricPoint(int(p["step"]), float(p["value"]), p["timestamp"]) for p in pts]
            for k, pts in data.get("metrics", {}).items()
        }
        return cls(
            run_id=data["run_id"],
            experiment_name=data["experiment_name"],
            run_name=data["run_name"],
            status=RunStatus(data.get("status", "finished")),
            params=dict(data.get("params", {})),
            metrics=metrics,
            tags={k: str(v) for k, v in data.get("tags", {}).items()},
            artifacts={k: str(v) for k, v in data.get("artifacts", {}).items()},
            error_message=data.get("error_message"),
            started_at=data.get("started_at", _now_iso()),
            ended_at=data.get("ended_at"),
        )


class ExperimentTracker:
    """Tracks ML experiments, runs, hyperparameters, metrics, and artifacts."""

    def __init__(self, storage_path: Optional[str | Path] = None) -> None:
        self._lock = threading.RLock()
        self._runs: Dict[str, ExperimentRun] = {}
        self.storage_path = Path(storage_path) if storage_path is not None else None
        if self.storage_path is not None and self.storage_path.exists():
            self.load_json(self.storage_path)

    def create_run(
        self,
        experiment_name: str,
        run_name: Optional[str] = None,
        params: Optional[Dict[str, Any]] = None,
        tags: Optional[Dict[str, str]] = None,
    ) -> ExperimentRun:
        if not experiment_name.strip():
            raise ValueError("experiment_name must not be empty.")
        run_id = uuid.uuid4().hex[:12]
        run = ExperimentRun(
            run_id=run_id,
            experiment_name=experiment_name,
            run_name=run_name or f"run-{run_id[:6]}",
            params=dict(params or {}),
            tags={k: str(v) for k, v in (tags or {}).items()},
        )
        with self._lock:
            self._runs[run_id] = run
            self._persist()
        return run

    @contextmanager
    def start_run(
        self,
        experiment_name: str,
        run_name: Optional[str] = None,
        params: Optional[Dict[str, Any]] = None,
        tags: Optional[Dict[str, str]] = None,
    ) -> Iterator[ExperimentRun]:
        run = self.create_run(experiment_name, run_name=run_name, params=params, tags=tags)
        try:
            yield run
        except Exception as exc:
            self.end_run(run.run_id, status=RunStatus.FAILED, error_message=str(exc))
            raise
        else:
            if run.status == RunStatus.RUNNING:
                self.end_run(run.run_id, status=RunStatus.FINISHED)

    def log_params(self, run_id: str, params: Dict[str, Any]) -> None:
        with self._lock:
            run = self._get_run_locked(run_id)
            run.params.update(params)
            self._persist()

    def log_metric(
        self,
        run_id: str,
        key: str,
        value: float,
        step: Optional[int] = None,
    ) -> None:
        with self._lock:
            run = self._get_run_locked(run_id)
            series = run.metrics.setdefault(key, [])
            resolved_step = len(series) if step is None else int(step)
            series.append(MetricPoint(step=resolved_step, value=float(value), timestamp=_now_iso()))
            self._persist()

    def log_metrics(
        self,
        run_id: str,
        metrics: Dict[str, float],
        step: Optional[int] = None,
    ) -> None:
        with self._lock:
            for key, value in metrics.items():
                self.log_metric(run_id, key, value, step=step)

    def log_artifact(self, run_id: str, name: str, uri: str) -> None:
        with self._lock:
            run = self._get_run_locked(run_id)
            run.artifacts[name] = uri
            self._persist()

    def set_tag(self, run_id: str, key: str, value: str) -> None:
        with self._lock:
            run = self._get_run_locked(run_id)
            run.tags[key] = str(value)
            self._persist()

    def end_run(
        self,
        run_id: str,
        status: RunStatus = RunStatus.FINISHED,
        error_message: Optional[str] = None,
    ) -> ExperimentRun:
        with self._lock:
            run = self._get_run_locked(run_id)
            run.status = status
            run.error_message = error_message
            run.ended_at = _now_iso()
            self._persist()
            return run

    def get_run(self, run_id: str) -> ExperimentRun:
        with self._lock:
            return self._get_run_locked(run_id)

    def _get_run_locked(self, run_id: str) -> ExperimentRun:
        if run_id not in self._runs:
            raise KeyError(f"Run {run_id!r} not found.")
        return self._runs[run_id]

    def search_runs(
        self,
        experiment_name: Optional[str] = None,
        status: Optional[RunStatus] = None,
        tag_filter: Optional[Dict[str, str]] = None,
        order_by_metric: Optional[str] = None,
        descending: bool = True,
        limit: Optional[int] = None,
    ) -> List[ExperimentRun]:
        with self._lock:
            runs = list(self._runs.values())
            if experiment_name is not None:
                runs = [r for r in runs if r.experiment_name == experiment_name]
            if status is not None:
                runs = [r for r in runs if r.status == status]
            if tag_filter:
                runs = [
                    r for r in runs if all(r.tags.get(k) == v for k, v in tag_filter.items())
                ]
            if order_by_metric is not None:
                runs = [r for r in runs if order_by_metric in r.latest_metrics]
                runs.sort(key=lambda r: r.latest_metrics[order_by_metric], reverse=descending)
            else:
                runs.sort(key=lambda r: r.started_at, reverse=True)
            return runs[:limit] if limit is not None else runs

    def best_run(
        self,
        experiment_name: str,
        metric: str,
        higher_is_better: bool = True,
    ) -> Optional[ExperimentRun]:
        candidates = self.search_runs(
            experiment_name=experiment_name,
            status=RunStatus.FINISHED,
            order_by_metric=metric,
            descending=higher_is_better,
            limit=1,
        )
        return candidates[0] if candidates else None

    def diff_params(self, run_a_id: str, run_b_id: str) -> Dict[str, Dict[str, Any]]:
        run_a = self.get_run(run_a_id)
        run_b = self.get_run(run_b_id)
        keys = sorted(set(run_a.params) | set(run_b.params))
        return {
            k: {"a": run_a.params.get(k), "b": run_b.params.get(k)}
            for k in keys
            if run_a.params.get(k) != run_b.params.get(k)
        }

    def _persist(self) -> None:
        if self.storage_path is not None:
            self.save_json(self.storage_path)

    def save_json(self, path: str | Path) -> None:
        with self._lock:
            target = Path(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            payload = {rid: run.to_dict() for rid, run in self._runs.items()}
            target.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    def load_json(self, path: str | Path) -> None:
        with self._lock:
            source = Path(path)
            payload = json.loads(source.read_text(encoding="utf-8"))
            self._runs = {rid: ExperimentRun.from_dict(val) for rid, val in payload.items()}
