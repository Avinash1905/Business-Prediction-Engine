"""Dataset profiling, validation, and feature-engineering API routes."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from fastapi import APIRouter

    FASTAPI_AVAILABLE = True
except ImportError:  # pragma: no cover
    APIRouter = Any  # type: ignore[misc,assignment]
    FASTAPI_AVAILABLE = False

from .schemas import (
    ColumnProfile,
    FeatureRequest,
    FeatureResponse,
    ProfileRequest,
    ProfileResponse,
)


def _is_numeric(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _infer_dtype(values: Sequence[Any]) -> str:
    non_null = [v for v in values if v is not None and v != ""]
    if not non_null:
        return "empty"
    if all(isinstance(v, bool) for v in non_null):
        return "bool"
    if all(isinstance(v, int) and not isinstance(v, bool) for v in non_null):
        return "int"
    if all(_is_numeric(v) for v in non_null):
        return "float"
    if all(isinstance(v, str) for v in non_null):
        return "string"
    return "mixed"


def _compute_stats(values: Sequence[float]) -> Tuple[float, float, float, float]:
    n = len(values)
    mean = sum(values) / n
    var = sum((x - mean) ** 2 for x in values) / (n - 1) if n > 1 else 0.0
    return mean, math.sqrt(var), min(values), max(values)


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def profile_dataset(request: ProfileRequest) -> ProfileResponse:
    """Profile tabular rows with null ratios, uniqueness, and numeric summary stats."""
    rows = request.rows[: request.sample_size] if request.sample_size else request.rows
    if not rows:
        return ProfileResponse(
            dataset_name=request.dataset_name,
            row_count=0,
            column_count=0,
            duplicate_rows=0,
            columns=[],
        )

    columns_order: List[str] = []
    seen_cols = set()
    for row in rows:
        for key in row.keys():
            if key not in seen_cols:
                seen_cols.add(key)
                columns_order.append(key)

    seen_rows = set()
    duplicates = 0
    for row in rows:
        signature = tuple(sorted((k, repr(v)) for k, v in row.items()))
        if signature in seen_rows:
            duplicates += 1
        else:
            seen_rows.add(signature)

    profiles: List[ColumnProfile] = []
    row_count = len(rows)
    for col in columns_order:
        values = [row.get(col) for row in rows]
        null_count = sum(1 for v in values if v is None or v == "")
        non_null = [v for v in values if v is not None and v != ""]
        dtype = _infer_dtype(values)
        unique_count = len({repr(v) for v in non_null})

        mean = std = min_val = max_val = None
        if dtype in ("int", "float"):
            nums = [float(v) for v in non_null]
            mean, std, min_val, max_val = _compute_stats(nums)
            mean = round(mean, 6)
            std = round(std, 6)
            min_val = round(min_val, 6)
            max_val = round(max_val, 6)

        profiles.append(
            ColumnProfile(
                name=col,
                dtype=dtype,
                null_count=null_count,
                null_ratio=round(null_count / row_count, 6),
                unique_count=unique_count,
                mean=mean,
                std=std,
                min_value=min_val,
                max_value=max_val,
            )
        )

    return ProfileResponse(
        dataset_name=request.dataset_name,
        row_count=row_count,
        column_count=len(columns_order),
        duplicate_rows=duplicates,
        columns=profiles,
    )


def engineer_features(request: FeatureRequest) -> FeatureResponse:
    """Generate lag, rolling-mean, and optional z-score normalized features."""
    rows = [dict(r) for r in request.rows]
    if not rows:
        return FeatureResponse(row_count=0, generated_features=[], rows=[])

    numeric_cols = list(request.numeric_columns)
    if not numeric_cols:
        candidate_keys = rows[0].keys()
        for key in candidate_keys:
            if key == request.target_column:
                continue
            vals = [r.get(key) for r in rows if r.get(key) is not None]
            if vals and all(_is_numeric(v) for v in vals):
                numeric_cols.append(key)

    generated: List[str] = []
    for col in numeric_cols:
        series = [float(r[col]) if _is_numeric(r.get(col)) else None for r in rows]

        for lag in request.lags:
            if lag <= 0:
                continue
            feat_name = f"{col}_lag_{lag}"
            generated.append(feat_name)
            for idx in range(len(rows)):
                rows[idx][feat_name] = series[idx - lag] if idx >= lag else None

        for window in request.rolling_windows:
            if window <= 0:
                continue
            feat_name = f"{col}_roll_mean_{window}"
            generated.append(feat_name)
            for idx in range(len(rows)):
                start = max(0, idx - window + 1)
                win_vals = [v for v in series[start : idx + 1] if v is not None]
                rows[idx][feat_name] = round(sum(win_vals) / len(win_vals), 6) if win_vals else None

        if request.normalize:
            valid = [v for v in series if v is not None]
            if valid:
                mean, std, _, _ = _compute_stats(valid)
                feat_name = f"{col}_zscore"
                generated.append(feat_name)
                for idx, val in enumerate(series):
                    if val is None or std == 0.0:
                        rows[idx][feat_name] = 0.0 if val is not None else None
                    else:
                        rows[idx][feat_name] = round((val - mean) / std, 6)

    return FeatureResponse(
        row_count=len(rows),
        generated_features=generated,
        rows=rows,
    )


def detect_iqr_outliers(values: Sequence[float], multiplier: float = 1.5) -> Dict[str, Any]:
    """Identify numeric outliers using the Tukey IQR rule."""
    if len(values) < 4:
        return {"count": 0, "indices": [], "lower_bound": None, "upper_bound": None}
    sorted_vals = sorted(float(v) for v in values)
    q1 = _quantile(sorted_vals, 0.25)
    q3 = _quantile(sorted_vals, 0.75)
    iqr = q3 - q1
    lower = q1 - multiplier * iqr
    upper = q3 + multiplier * iqr
    indices = [idx for idx, v in enumerate(values) if v < lower or v > upper]
    return {
        "count": len(indices),
        "indices": indices,
        "lower_bound": round(lower, 6),
        "upper_bound": round(upper, 6),
    }


def validate_dataset(
    rows: Sequence[Dict[str, Any]],
    required_columns: Sequence[str],
    max_null_ratio: float = 0.25,
) -> Dict[str, Any]:
    """Validate presence of required columns and enforce a null-ratio threshold."""
    issues: List[str] = []
    if not rows:
        return {"valid": False, "issues": ["dataset is empty"], "row_count": 0}

    present_cols = {k for row in rows for k in row.keys()}
    for col in required_columns:
        if col not in present_cols:
            issues.append(f"missing required column: {col}")
            continue
        nulls = sum(1 for row in rows if row.get(col) is None or row.get(col) == "")
        ratio = nulls / len(rows)
        if ratio > max_null_ratio:
            issues.append(
                f"column '{col}' null ratio {ratio:.2%} exceeds limit {max_null_ratio:.2%}"
            )

    return {"valid": len(issues) == 0, "issues": issues, "row_count": len(rows)}


def create_data_router() -> APIRouter:
    """Create the FastAPI router for dataset profiling and feature endpoints."""
    if not FASTAPI_AVAILABLE:
        raise RuntimeError("fastapi is required to create the data router")

    router = APIRouter(prefix="/data", tags=["data"])

    @router.post("/profile", response_model=ProfileResponse)
    async def api_profile(payload: ProfileRequest) -> ProfileResponse:
        return profile_dataset(payload)

    @router.post("/features", response_model=FeatureResponse)
    async def api_features(payload: FeatureRequest) -> FeatureResponse:
        return engineer_features(payload)

    @router.post("/outliers")
    async def api_outliers(payload: Dict[str, Any]) -> Dict[str, Any]:
        values = payload.get("values", [])
        multiplier = float(payload.get("multiplier", 1.5))
        return detect_iqr_outliers(values, multiplier=multiplier)

    @router.post("/validate")
    async def api_validate(payload: Dict[str, Any]) -> Dict[str, Any]:
        rows = payload.get("rows", [])
        required = payload.get("required_columns", [])
        max_null_ratio = float(payload.get("max_null_ratio", 0.25))
        return validate_dataset(rows, required, max_null_ratio=max_null_ratio)

    return router
