"""Unit tests for core statistics, imputation, scaling, and feature engineering."""

from __future__ import annotations

import math
from typing import Any, Dict, List

import pytest

from bpe.api.routes_data import (
    detect_iqr_outliers,
    engineer_features,
    profile_dataset,
    validate_dataset,
)
from bpe.api.schemas import FeatureRequest, ProfileRequest


def _mean(values: List[float]) -> float:
    return sum(values) / len(values)


def _std(values: List[float]) -> float:
    m = _mean(values)
    return math.sqrt(sum((x - m) ** 2 for x in values) / (len(values) - 1))


def _impute_median(values: List[float | None]) -> List[float]:
    present = sorted(v for v in values if v is not None)
    mid = len(present) // 2
    med = present[mid] if len(present) % 2 == 1 else 0.5 * (present[mid - 1] + present[mid])
    return [med if v is None else v for v in values]


def _min_max_scale(values: List[float]) -> List[float]:
    lo, hi = min(values), max(values)
    if lo == hi:
        return [0.0 for _ in values]
    return [(v - lo) / (hi - lo) for v in values]


def test_profile_dataset_reports_nulls_and_duplicates(sample_rows: List[Dict[str, Any]]) -> None:
    resp = profile_dataset(ProfileRequest(dataset_name="orders", rows=sample_rows))
    assert resp.dataset_name == "orders"
    assert resp.row_count == len(sample_rows)
    assert resp.column_count == 4
    assert resp.duplicate_rows == 1

    by_name = {c.name: c for c in resp.columns}
    assert by_name["revenue"].null_count == 1
    assert by_name["revenue"].dtype == "float"
    assert by_name["revenue"].min_value == 250.0
    assert by_name["revenue"].max_value == 1400.0
    assert by_name["segment"].dtype == "string"
    assert by_name["segment"].unique_count == 3


def test_profile_dataset_empty_input() -> None:
    resp = profile_dataset(ProfileRequest(dataset_name="empty", rows=[]))
    assert resp.row_count == 0
    assert resp.column_count == 0
    assert resp.columns == []


def test_profile_respects_sample_size(sample_rows: List[Dict[str, Any]]) -> None:
    resp = profile_dataset(ProfileRequest(dataset_name="sub", rows=sample_rows, sample_size=3))
    assert resp.row_count == 3
    assert resp.duplicate_rows == 0


def test_engineer_features_lags_rolling_and_zscore() -> None:
    rows = [{"revenue": float(v)} for v in (10, 20, 30, 40, 50)]
    resp = engineer_features(
        FeatureRequest(
            rows=rows,
            numeric_columns=["revenue"],
            lags=[1, 2],
            rolling_windows=[2],
            normalize=True,
        )
    )
    assert resp.row_count == 5
    assert "revenue_lag_1" in resp.generated_features
    assert "revenue_lag_2" in resp.generated_features
    assert "revenue_roll_mean_2" in resp.generated_features
    assert "revenue_zscore" in resp.generated_features

    assert resp.rows[0]["revenue_lag_1"] is None
    assert resp.rows[2]["revenue_lag_1"] == 20.0
    assert resp.rows[2]["revenue_lag_2"] == 10.0
    assert resp.rows[2]["revenue_roll_mean_2"] == pytest.approx(25.0)

    zscores = [r["revenue_zscore"] for r in resp.rows]
    assert _mean(zscores) == pytest.approx(0.0, abs=1e-5)
    assert _std(zscores) == pytest.approx(1.0, abs=1e-4)


def test_detect_iqr_outliers_flags_extreme_point() -> None:
    values = [10.0, 11.0, 10.5, 12.0, 11.5, 9.8, 10.2, 95.0]
    result = detect_iqr_outliers(values)
    assert result["count"] == 1
    assert result["indices"] == [7]


def test_validate_dataset_missing_columns_and_null_threshold(sample_rows: List[Dict[str, Any]]) -> None:
    ok = validate_dataset(sample_rows, required_columns=["order_id", "revenue"], max_null_ratio=0.2)
    assert ok["valid"] is True

    bad = validate_dataset(
        sample_rows,
        required_columns=["order_id", "missing_col", "revenue"],
        max_null_ratio=0.1,
    )
    assert bad["valid"] is False
    assert any("missing_col" in msg for msg in bad["issues"])
    assert any("revenue" in msg for msg in bad["issues"])


def test_median_imputation_and_minmax_invariants() -> None:
    raw: List[float | None] = [10.0, None, 20.0, 30.0, None, 40.0]
    imputed = _impute_median(raw)
    assert all(v is not None for v in imputed)
    assert imputed[1] == pytest.approx(25.0)

    scaled = _min_max_scale(imputed)
    assert min(scaled) == pytest.approx(0.0)
    assert max(scaled) == pytest.approx(1.0)
    assert _min_max_scale([5.0, 5.0, 5.0]) == [0.0, 0.0, 0.0]
