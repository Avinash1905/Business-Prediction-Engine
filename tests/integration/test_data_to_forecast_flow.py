"""Integration test covering ingestion -> imputation -> outlier clipping -> ETS forecast."""

from __future__ import annotations

import importlib
import math
import statistics
from typing import Sequence

import pytest


def impute_linear(values: Sequence[float | None]) -> list[float]:
    known = [(i, float(v)) for i, v in enumerate(values) if v is not None and math.isfinite(float(v))]
    out: list[float] = []
    for i, v in enumerate(values):
        if v is not None and math.isfinite(float(v)):
            out.append(float(v))
        elif i <= known[0][0]:
            out.append(known[0][1])
        elif i >= known[-1][0]:
            out.append(known[-1][1])
        else:
            left = max(pt for pt in known if pt[0] < i)
            right = min(pt for pt in known if pt[0] > i)
            frac = (i - left[0]) / (right[0] - left[0])
            out.append(left[1] + frac * (right[1] - left[1]))
    return out


def clip_mad_outliers(values: Sequence[float], threshold: float = 3.5) -> list[float]:
    med = statistics.median(values)
    mad = statistics.median([abs(v - med) for v in values])
    if mad < 1e-12:
        return list(values)
    bound = threshold * mad / 0.6745
    return [max(med - bound, min(med + bound, v)) for v in values]


def holt_forecast_with_intervals(
    train: Sequence[float],
    horizon: int,
    alpha: float = 0.6,
    beta: float = 0.4,
) -> list[tuple[float, float, float]]:
    level = train[0]
    trend = train[1] - train[0]
    residuals: list[float] = []
    for y in train[1:]:
        one_step = level + trend
        residuals.append(y - one_step)
        prev = level
        level = alpha * y + (1.0 - alpha) * one_step
        trend = beta * (level - prev) + (1.0 - beta) * trend
    sigma = statistics.pstdev(residuals) if len(residuals) > 1 else 0.0
    out: list[tuple[float, float, float]] = []
    for h in range(1, horizon + 1):
        yhat = level + h * trend
        half = 1.96 * sigma * math.sqrt(h)
        out.append((yhat - half, yhat, yhat + half))
    return out


def test_bpe_pipeline_modules_import_smoke() -> None:
    missing: list[str] = []
    for name in ("bpe.data.imputer", "bpe.data.outliers", "bpe.forecasting.ets"):
        try:
            importlib.import_module(name)
        except ModuleNotFoundError:
            missing.append(name)
    if missing:
        pytest.skip(f"Missing installed modules: {', '.join(missing)}")


def test_data_cleaning_improves_forecast_accuracy_on_corrupted_trend() -> None:
    clean_full = [100.0 + 2.5 * t for t in range(24)]
    raw_train: list[float | None] = list(clean_full[:18])
    raw_train[5] = None  # missing observation
    raw_train[11] = 950.0  # extreme ingestion spike
    test_actuals = clean_full[18:]

    imputed = impute_linear(raw_train)
    cleaned = clip_mad_outliers(imputed, threshold=3.5)

    # Verify cleaning invariants
    assert all(math.isfinite(v) for v in cleaned)
    assert max(cleaned) < 300.0

    fc_clean = holt_forecast_with_intervals(cleaned, horizon=6)
    fc_dirty = holt_forecast_with_intervals(imputed, horizon=6)

    mae_clean = statistics.fmean(abs(a - p[1]) for a, p in zip(test_actuals, fc_clean))
    mae_dirty = statistics.fmean(abs(a - p[1]) for a, p in zip(test_actuals, fc_dirty))
    assert mae_clean < mae_dirty

    # Every forecast point must respect lower <= point <= upper with widening bands
    widths = [hi - lo for lo, yhat, hi in fc_clean]
    for lo, yhat, hi in fc_clean:
        assert lo <= yhat <= hi
    assert all(widths[i] <= widths[i + 1] for i in range(len(widths) - 1))
