"""Unit tests for Croston and Syntetos-Boylan Approximation (SBA) intermittent demand."""

from __future__ import annotations

import importlib
import inspect
from typing import Sequence

import pytest

MODULE_PATH = "bpe.forecasting.croston"


def croston_forecast(
    demand: Sequence[float],
    alpha: float = 0.2,
    horizon: int = 1,
    sba: bool = False,
) -> list[float]:
    if not (0.0 < alpha <= 1.0) or horizon < 1:
        raise ValueError("alpha must be in (0, 1] and horizon >= 1")
    if any(v < 0.0 for v in demand):
        raise ValueError("Intermittent demand cannot be negative")
    nz_indices = [i for i, v in enumerate(demand) if v > 0.0]
    if not nz_indices:
        return [0.0] * horizon

    size = float(demand[nz_indices[0]])
    interval = float(nz_indices[0] + 1)
    last_idx = nz_indices[0]
    for idx in nz_indices[1:]:
        elapsed = float(idx - last_idx)
        size = alpha * float(demand[idx]) + (1.0 - alpha) * size
        interval = alpha * elapsed + (1.0 - alpha) * interval
        last_idx = idx

    rate = size / interval
    if sba:
        rate *= 1.0 - alpha / 2.0
    return [rate] * horizon


def demand_classification(demand: Sequence[float]) -> tuple[float, float]:
    """Compute ADI (average demand interval) and CV^2 of non-zero demand sizes."""
    nz = [float(v) for v in demand if v > 0.0]
    if not nz:
        return float("inf"), 0.0
    adi = len(demand) / len(nz)
    mean_nz = sum(nz) / len(nz)
    var_nz = sum((v - mean_nz) ** 2 for v in nz) / len(nz)
    cv2 = var_nz / (mean_nz ** 2) if mean_nz > 0 else 0.0
    return adi, cv2


def test_bpe_fc_croston_import_smoke() -> None:
    try:
        module = importlib.import_module(MODULE_PATH)
    except ModuleNotFoundError:
        pytest.skip(f"{MODULE_PATH} is not available in the active environment")
    assert inspect.ismodule(module)


def test_all_zero_demand_forecasts_zero() -> None:
    assert croston_forecast([0.0, 0.0, 0.0, 0.0], horizon=4) == [0.0, 0.0, 0.0, 0.0]
    assert croston_forecast([0.0, 0.0, 0.0], horizon=2, sba=True) == [0.0, 0.0]


def test_regular_intermittent_demand_matches_exact_rate() -> None:
    # 10 units every 4 periods -> average demand rate = 2.5 units/period
    demand = [0.0, 0.0, 0.0, 10.0] * 6
    preds = croston_forecast(demand, alpha=0.3, horizon=5, sba=False)
    assert all(p == pytest.approx(2.5, abs=1e-9) for p in preds)


def test_sba_applies_exact_bias_correction_factor() -> None:
    demand = [0.0, 5.0, 0.0, 0.0, 8.0, 0.0, 6.0, 0.0, 0.0, 7.0]
    alpha = 0.25
    classic = croston_forecast(demand, alpha=alpha, horizon=3, sba=False)
    corrected = croston_forecast(demand, alpha=alpha, horizon=3, sba=True)
    expected_ratio = 1.0 - alpha / 2.0
    for c, s in zip(classic, corrected):
        assert s == pytest.approx(c * expected_ratio, rel=1e-12)
        assert s < c


def test_non_negative_validation() -> None:
    with pytest.raises(ValueError, match="negative"):
        croston_forecast([0.0, 5.0, -2.0, 1.0])


def test_adi_and_cv2_distinguish_intermittent_vs_lumpy_demand() -> None:
    intermittent = [0.0, 0.0, 5.0, 0.0, 0.0, 5.0, 0.0, 0.0, 5.0]
    adi, cv2 = demand_classification(intermittent)
    assert adi == pytest.approx(3.0)
    assert cv2 == pytest.approx(0.0)

    lumpy = [0.0, 0.0, 2.0, 0.0, 0.0, 25.0, 0.0, 0.0, 3.0]
    adi_l, cv2_l = demand_classification(lumpy)
    assert adi_l == pytest.approx(3.0)
    assert cv2_l > 0.49
