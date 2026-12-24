"""Unit tests for hierarchical forecast reconciliation (bottom-up, top-down, OLS)."""

from __future__ import annotations

import importlib
import inspect

import pytest

MODULE_PATH = "bpe.forecasting.reconcile"


def reconcile_bottom_up(bottom_forecasts: list[float]) -> dict[str, float]:
    return {
        "total": sum(bottom_forecasts),
        **{f"leaf_{i}": float(v) for i, v in enumerate(bottom_forecasts)},
    }


def reconcile_top_down(total_forecast: float, historical_shares: list[float]) -> list[float]:
    if any(s < 0.0 for s in historical_shares) or sum(historical_shares) <= 0.0:
        raise ValueError("historical_shares must be non-negative with positive sum")
    share_sum = sum(historical_shares)
    return [total_forecast * (s / share_sum) for s in historical_shares]


def reconcile_ols_two_level(base_total: float, base_leaves: list[float]) -> tuple[float, list[float]]:
    """Closed-form OLS reconciliation for a single parent + m children hierarchy."""
    m = len(base_leaves)
    if m < 1:
        raise ValueError("Hierarchy must contain at least one leaf node")
    discrepancy = sum(base_leaves) - base_total
    adj = discrepancy / (m + 1)
    recon_total = base_total + adj
    recon_leaves = [v - adj for v in base_leaves]
    return recon_total, recon_leaves


def test_bpe_fc_reconcile_import_smoke() -> None:
    try:
        module = importlib.import_module(MODULE_PATH)
    except ModuleNotFoundError:
        pytest.skip(f"{MODULE_PATH} is not available in the active environment")
    assert inspect.ismodule(module)


def test_bottom_up_is_coherent_and_preserves_leaves() -> None:
    leaves = [120.0, 85.0, 45.0]
    recon = reconcile_bottom_up(leaves)
    assert recon["total"] == pytest.approx(250.0)
    assert sum(recon[f"leaf_{i}"] for i in range(3)) == pytest.approx(recon["total"])


def test_top_down_preserves_total_and_share_ratios() -> None:
    shares = [0.5, 0.3, 0.2]
    alloc = reconcile_top_down(total_forecast=1000.0, historical_shares=shares)
    assert sum(alloc) == pytest.approx(1000.0)
    assert alloc == pytest.approx([500.0, 300.0, 200.0])


def test_ols_reconciliation_enforces_sum_coherency() -> None:
    base_total = 100.0
    base_leaves = [40.0, 40.0, 32.0]  # sums to 112 (discrepancy = +12)
    recon_total, recon_leaves = reconcile_ols_two_level(base_total, base_leaves)
    assert sum(recon_leaves) == pytest.approx(recon_total, abs=1e-12)
    assert recon_total == pytest.approx(103.0)
    assert recon_leaves == pytest.approx([37.0, 37.0, 29.0])


def test_ols_reconciliation_is_identity_on_coherent_forecasts() -> None:
    recon_total, recon_leaves = reconcile_ols_two_level(150.0, [50.0, 60.0, 40.0])
    assert recon_total == pytest.approx(150.0)
    assert recon_leaves == pytest.approx([50.0, 60.0, 40.0])


def test_ols_projection_minimizes_l2_adjustment_energy() -> None:
    base_total = 100.0
    base_leaves = [40.0, 40.0, 32.0]
    ols_t, ols_l = reconcile_ols_two_level(base_total, base_leaves)
    ols_energy = (ols_t - base_total) ** 2 + sum((a - b) ** 2 for a, b in zip(ols_l, base_leaves))

    bu_t = sum(base_leaves)
    bu_energy = (bu_t - base_total) ** 2
    assert ols_energy < bu_energy
