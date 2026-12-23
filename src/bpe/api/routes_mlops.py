"""Drift monitoring, model registry, and experiment tracking API routes."""

from __future__ import annotations

import math
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

try:
    from fastapi import APIRouter, HTTPException

    FASTAPI_AVAILABLE = True
except ImportError:  # pragma: no cover
    APIRouter = Any  # type: ignore[misc,assignment]
    HTTPException = RuntimeError  # type: ignore[misc,assignment]
    FASTAPI_AVAILABLE = False

from .schemas import DriftRequest, DriftResponse, ExperimentRecord, ModelRecord

_VALID_STAGES = ("development", "staging", "production", "archived")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def compute_psi(
    reference: Sequence[float],
    current: Sequence[float],
    bins: int = 10,
    epsilon: float = 1e-6,
) -> float:
    """Compute Population Stability Index between reference and current distributions."""
    if len(reference) < 2 or len(current) < 2:
        raise ValueError("reference and current must each contain at least 2 values")
    if bins < 2:
        raise ValueError("bins must be at least 2")

    lo = min(min(reference), min(current))
    hi = max(max(reference), max(current))
    if lo == hi:
        return 0.0

    width = (hi - lo) / bins
    ref_counts = [0] * bins
    cur_counts = [0] * bins

    for val in reference:
        idx = min(bins - 1, int((val - lo) / width))
        ref_counts[idx] += 1
    for val in current:
        idx = min(bins - 1, int((val - lo) / width))
        cur_counts[idx] += 1

    ref_n = float(len(reference))
    cur_n = float(len(current))
    psi = 0.0
    for rc, cc in zip(ref_counts, cur_counts):
        ref_p = max(rc / ref_n, epsilon)
        cur_p = max(cc / cur_n, epsilon)
        psi += (cur_p - ref_p) * math.log(cur_p / ref_p)
    return round(psi, 6)


def compute_ks_statistic(reference: Sequence[float], current: Sequence[float]) -> float:
    """Compute the two-sample Kolmogorov-Smirnov statistic."""
    if not reference or not current:
        return 0.0
    ref_sorted = sorted(float(v) for v in reference)
    cur_sorted = sorted(float(v) for v in current)
    n1 = len(ref_sorted)
    n2 = len(cur_sorted)
    i = j = 0
    max_diff = 0.0
    while i < n1 and j < n2:
        if ref_sorted[i] <= cur_sorted[j]:
            i += 1
        else:
            j += 1
        diff = abs((i / n1) - (j / n2))
        if diff > max_diff:
            max_diff = diff
    return round(max_diff, 6)


def evaluate_drift(request: DriftRequest) -> DriftResponse:
    """Evaluate PSI, KS statistic, and mean shift for a numeric feature."""
    psi = compute_psi(request.reference, request.current, bins=request.bins)
    ks = compute_ks_statistic(request.reference, request.current)
    ref_mean = sum(request.reference) / len(request.reference)
    cur_mean = sum(request.current) / len(request.current)
    mean_shift = round(cur_mean - ref_mean, 6)

    if psi >= request.psi_threshold:
        severity = "high"
    elif psi >= request.psi_threshold * 0.5:
        severity = "moderate"
    else:
        severity = "none"

    return DriftResponse(
        feature_name=request.feature_name,
        psi=psi,
        ks_statistic=ks,
        mean_shift=mean_shift,
        drifted=psi >= request.psi_threshold,
        severity=severity,
    )


class ModelRegistryStore:
    """Thread-safe in-memory model registry supporting stage promotion."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._models: Dict[str, Dict[str, ModelRecord]] = {}

    def register(self, record: ModelRecord) -> ModelRecord:
        if record.stage not in _VALID_STAGES:
            raise ValueError(f"invalid stage '{record.stage}'; expected one of {_VALID_STAGES}")
        created = record.created_at or _utc_now_iso()
        stored = ModelRecord(
            name=record.name,
            version=record.version,
            stage=record.stage,
            framework=record.framework,
            metrics=dict(record.metrics),
            tags=dict(record.tags),
            created_at=created,
        )
        with self._lock:
            self._models.setdefault(record.name, {})[record.version] = stored
        return stored

    def list_models(self, name: Optional[str] = None) -> List[ModelRecord]:
        with self._lock:
            if name is not None:
                return list(self._models.get(name, {}).values())
            result: List[ModelRecord] = []
            for versions in self._models.values():
                result.extend(versions.values())
            return result

    def promote(self, name: str, version: str, stage: str) -> ModelRecord:
        if stage not in _VALID_STAGES:
            raise ValueError(f"invalid stage '{stage}'")
        with self._lock:
            versions = self._models.get(name)
            if not versions or version not in versions:
                raise KeyError(f"model '{name}:{version}' not found")
            current = versions[version]
            if stage == "production":
                for ver, rec in list(versions.items()):
                    if ver != version and rec.stage == "production":
                        versions[ver] = ModelRecord(
                            name=rec.name,
                            version=rec.version,
                            stage="archived",
                            framework=rec.framework,
                            metrics=dict(rec.metrics),
                            tags=dict(rec.tags),
                            created_at=rec.created_at,
                        )
            updated = ModelRecord(
                name=current.name,
                version=current.version,
                stage=stage,
                framework=current.framework,
                metrics=dict(current.metrics),
                tags=dict(current.tags),
                created_at=current.created_at,
            )
            versions[version] = updated
            return updated


class ExperimentStore:
    """Thread-safe in-memory experiment tracker."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._experiments: Dict[str, ExperimentRecord] = {}

    def log(
        self,
        name: str,
        params: Optional[Dict[str, Any]] = None,
        metrics: Optional[Dict[str, float]] = None,
        status: str = "completed",
    ) -> ExperimentRecord:
        exp_id = uuid.uuid4().hex[:12]
        record = ExperimentRecord(
            experiment_id=exp_id,
            name=name,
            status=status,
            params=dict(params or {}),
            metrics=dict(metrics or {}),
            created_at=_utc_now_iso(),
        )
        with self._lock:
            self._experiments[exp_id] = record
        return record

    def list_all(self) -> List[ExperimentRecord]:
        with self._lock:
            return list(self._experiments.values())

    def get(self, experiment_id: str) -> Optional[ExperimentRecord]:
        with self._lock:
            return self._experiments.get(experiment_id)


def create_mlops_router(
    registry: Optional[ModelRegistryStore] = None,
    experiments: Optional[ExperimentStore] = None,
) -> APIRouter:
    """Create the FastAPI router for drift checks, registry, and experiments."""
    if not FASTAPI_AVAILABLE:
        raise RuntimeError("fastapi is required to create the mlops router")

    reg_store = registry or ModelRegistryStore()
    exp_store = experiments or ExperimentStore()
    router = APIRouter(prefix="/mlops", tags=["mlops"])

    @router.post("/drift", response_model=DriftResponse)
    async def api_drift(payload: DriftRequest) -> DriftResponse:
        return evaluate_drift(payload)

    @router.get("/models", response_model=List[ModelRecord])
    async def api_list_models(name: Optional[str] = None) -> List[ModelRecord]:
        return reg_store.list_models(name=name)

    @router.post("/models", response_model=ModelRecord)
    async def api_register_model(payload: ModelRecord) -> ModelRecord:
        return reg_store.register(payload)

    @router.post("/models/{name}/{version}/promote", response_model=ModelRecord)
    async def api_promote_model(name: str, version: str, stage: str = "production") -> ModelRecord:
        try:
            return reg_store.promote(name, version, stage)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.get("/experiments", response_model=List[ExperimentRecord])
    async def api_list_experiments() -> List[ExperimentRecord]:
        return exp_store.list_all()

    @router.post("/experiments", response_model=ExperimentRecord)
    async def api_log_experiment(payload: Dict[str, Any]) -> ExperimentRecord:
        return exp_store.log(
            name=str(payload.get("name", "unnamed")),
            params=payload.get("params"),
            metrics=payload.get("metrics"),
            status=str(payload.get("status", "completed")),
        )

    return router
