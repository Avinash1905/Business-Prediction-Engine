"""Deterministic JSON exporter with dataclass, datetime, and decimal support."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, is_dataclass
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, Mapping


def _default_encoder(value: Any) -> Any:
    """Convert non-native Python objects into JSON-serializable representations."""
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, set):
        return sorted(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _sanitize_floats(obj: Any) -> Any:
    """Replace non-finite floats with None recursively so output stays strict JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _sanitize_floats(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_floats(item) for item in obj]
    return obj


def export_json(
    payload: Any,
    pretty: bool = True,
    sort_keys: bool = True,
    strict_finite: bool = True,
) -> str:
    """Serialize payload to a deterministic JSON string."""
    normalized = _sanitize_floats(payload) if strict_finite else payload
    indent = 2 if pretty else None
    return json.dumps(
        normalized,
        indent=indent,
        sort_keys=sort_keys,
        ensure_ascii=False,
        allow_nan=not strict_finite,
        default=_default_encoder,
    )


def export_envelope_json(
    artifact_type: str,
    payload: Any,
    schema_version: str = "1.0.0",
    metadata: Mapping[str, Any] | None = None,
) -> str:
    """Wrap payload inside a versioned, checksummed JSON export envelope."""
    body_json = export_json(payload, pretty=False, sort_keys=True)
    digest = hashlib.sha256(body_json.encode("utf-8")).hexdigest()
    envelope: Dict[str, Any] = {
        "schema_version": schema_version,
        "artifact_type": artifact_type,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "sha256": digest,
        "metadata": dict(metadata or {}),
        "data": payload,
    }
    return export_json(envelope, pretty=True, sort_keys=True)


def export_jsonl(records: list[Mapping[str, Any]]) -> str:
    """Serialize a list of mapping records as newline-delimited JSON (JSONL)."""
    lines = [export_json(rec, pretty=False, sort_keys=True) for rec in records]
    return "\n".join(lines) + ("\n" if lines else "")


def write_json_file(path: str | Path, payload: Any, pretty: bool = True) -> Path:
    """Write deterministic JSON payload to disk and return resolved Path."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(export_json(payload, pretty=pretty) + "\n", encoding="utf-8")
    return target
