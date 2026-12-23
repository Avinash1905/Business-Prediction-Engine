"""Chunked batch scoring runner with retries and auditable lineage metadata."""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _fingerprint_rows(rows: Sequence[Mapping[str, Any]]) -> str:
    digest = hashlib.sha256()
    for row in rows:
        encoded = json.dumps(row, sort_keys=True, default=str).encode("utf-8")
        digest.update(encoded)
    return digest.hexdigest()[:16]


@dataclass(frozen=True)
class ChunkMetrics:
    """Execution telemetry for a single scored batch chunk."""

    chunk_index: int
    start_offset: int
    size: int
    duration_ms: float
    attempts: int
    succeeded: bool
    error: Optional[str] = None


@dataclass(frozen=True)
class BatchAuditMetadata:
    """Audit and lineage envelope for a completed batch scoring run."""

    job_id: str
    model_name: str
    model_version: str
    input_count: int
    scored_count: int
    failed_count: int
    input_fingerprint: str
    started_at: str
    finished_at: str
    total_duration_ms: float
    chunk_size: int
    chunks: List[ChunkMetrics] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "input_count": self.input_count,
            "scored_count": self.scored_count,
            "failed_count": self.failed_count,
            "input_fingerprint": self.input_fingerprint,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "total_duration_ms": self.total_duration_ms,
            "chunk_size": self.chunk_size,
            "chunks": [asdict(c) for c in self.chunks],
        }


@dataclass
class BatchScoringResult:
    """Outputs and audit record returned by `BatchScorer.run`."""

    predictions: List[Dict[str, Any]]
    audit: BatchAuditMetadata

    def write_jsonl(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as fh:
            for item in self.predictions:
                fh.write(json.dumps(item, default=str) + "\n")
        return target


ScoreBatchFn = Callable[[Sequence[Mapping[str, Any]]], Sequence[Any]]


class BatchScorer:
    """Scores large record collections in bounded chunks with audit metadata."""

    def __init__(
        self,
        model_name: str,
        model_version: str,
        score_fn: ScoreBatchFn,
        chunk_size: int = 256,
        max_retries: int = 1,
        continue_on_error: bool = False,
        id_field: Optional[str] = None,
    ) -> None:
        if chunk_size < 1:
            raise ValueError("chunk_size must be >= 1.")
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0.")
        self.model_name = model_name
        self.model_version = model_version
        self.score_fn = score_fn
        self.chunk_size = chunk_size
        self.max_retries = max_retries
        self.continue_on_error = continue_on_error
        self.id_field = id_field

    def run(
        self,
        records: Sequence[Mapping[str, Any]],
        extra_metadata: Optional[Mapping[str, Any]] = None,
    ) -> BatchScoringResult:
        job_id = f"batch-{uuid.uuid4().hex[:12]}"
        started_at = _utc_iso()
        job_start = time.perf_counter()
        fingerprint = _fingerprint_rows(records)

        predictions: List[Dict[str, Any]] = []
        chunk_metrics: List[ChunkMetrics] = []
        failed_count = 0
        extra = dict(extra_metadata or {})

        for chunk_idx, offset in enumerate(range(0, len(records), self.chunk_size)):
            chunk = records[offset : offset + self.chunk_size]
            c_start = time.perf_counter()
            attempts = 0
            last_error: Optional[str] = None
            raw_preds: Optional[Sequence[Any]] = None

            while attempts <= self.max_retries:
                attempts += 1
                try:
                    raw_preds = self.score_fn(chunk)
                    if len(raw_preds) != len(chunk):
                        raise ValueError(
                            f"score_fn returned {len(raw_preds)} outputs for chunk of {len(chunk)}."
                        )
                    last_error = None
                    break
                except Exception as exc:
                    last_error = str(exc)

            elapsed_ms = (time.perf_counter() - c_start) * 1000.0
            if raw_preds is not None and last_error is None:
                chunk_metrics.append(
                    ChunkMetrics(
                        chunk_index=chunk_idx,
                        start_offset=offset,
                        size=len(chunk),
                        duration_ms=elapsed_ms,
                        attempts=attempts,
                        succeeded=True,
                    )
                )
                for local_idx, (row, pred) in enumerate(zip(chunk, raw_preds)):
                    entry: Dict[str, Any] = {
                        "job_id": job_id,
                        "row_index": offset + local_idx,
                        "model_name": self.model_name,
                        "model_version": self.model_version,
                        "prediction": pred,
                    }
                    if self.id_field and self.id_field in row:
                        entry[self.id_field] = row[self.id_field]
                    if extra:
                        entry.update(extra)
                    predictions.append(entry)
            else:
                failed_count += len(chunk)
                chunk_metrics.append(
                    ChunkMetrics(
                        chunk_index=chunk_idx,
                        start_offset=offset,
                        size=len(chunk),
                        duration_ms=elapsed_ms,
                        attempts=attempts,
                        succeeded=False,
                        error=last_error,
                    )
                )
                if not self.continue_on_error:
                    raise RuntimeError(
                        f"Batch chunk {chunk_idx} failed after {attempts} attempts: {last_error}"
                    )

        total_ms = (time.perf_counter() - job_start) * 1000.0
        audit = BatchAuditMetadata(
            job_id=job_id,
            model_name=self.model_name,
            model_version=self.model_version,
            input_count=len(records),
            scored_count=len(predictions),
            failed_count=failed_count,
            input_fingerprint=fingerprint,
            started_at=started_at,
            finished_at=_utc_iso(),
            total_duration_ms=total_ms,
            chunk_size=self.chunk_size,
            chunks=chunk_metrics,
        )
        return BatchScoringResult(predictions=predictions, audit=audit)
