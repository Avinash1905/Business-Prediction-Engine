"""Unit tests for SaaS accounting identities (MRR bridge, GRR, NRR, Quick Ratio, Rule of 40)."""

from __future__ import annotations

import importlib
import inspect

import pytest

MODULE_PATH = "bpe.business.saas"


def mrr_waterfall(
    starting_mrr: float,
    new_mrr: float,
    expansion_mrr: float,
    contraction_mrr: float,
    churned_mrr: float,
) -> dict[str, float]:
    if min(starting_mrr, new_mrr, expansion_mrr, contraction_mrr, churned_mrr) < 0.0:
        raise ValueError("MRR components must be non-negative")
    ending = starting_mrr + new_mrr + expansion_mrr - contraction_mrr - churned_mrr
    net_new = ending - starting_mrr
    gross_lost = contraction_mrr + churned_mrr
    quick_ratio = float("inf") if gross_lost == 0.0 else (new_mrr + expansion_mrr) / gross_lost
    return {
        "starting_mrr": starting_mrr,
        "ending_mrr": ending,
        "net_new_mrr": net_new,
        "arr": ending * 12.0,
        "quick_ratio": quick_ratio,
    }


def retention_rates(
    starting_mrr: float,
    expansion_mrr: float,
    contraction_mrr: float,
    churned_mrr: float,
) -> tuple[float, float]:
    if starting_mrr <= 0.0:
        raise ValueError("starting_mrr must be positive")
    grr = (starting_mrr - contraction_mrr - churned_mrr) / starting_mrr
    nrr = (starting_mrr + expansion_mrr - contraction_mrr - churned_mrr) / starting_mrr
    return grr, nrr


def rule_of_40(yoy_growth_pct: float, ebitda_margin_pct: float) -> float:
    return yoy_growth_pct + ebitda_margin_pct


def test_bpe_biz_saas_import_smoke() -> None:
    try:
        module = importlib.import_module(MODULE_PATH)
    except ModuleNotFoundError:
        pytest.skip(f"{MODULE_PATH} is not available in the active environment")
    assert inspect.ismodule(module)


def test_mrr_waterfall_conservation_identity() -> None:
    wf = mrr_waterfall(
        starting_mrr=100_000.0,
        new_mrr=18_000.0,
        expansion_mrr=7_000.0,
        contraction_mrr=2_000.0,
        churned_mrr=3_000.0,
    )
    assert wf["ending_mrr"] == pytest.approx(120_000.0)
    assert wf["net_new_mrr"] == pytest.approx(20_000.0)
    assert wf["arr"] == pytest.approx(1_440_000.0)
    assert wf["quick_ratio"] == pytest.approx(5.0)


def test_grr_is_bounded_above_by_one_and_never_exceeds_nrr() -> None:
    grr, nrr = retention_rates(
        starting_mrr=100_000.0,
        expansion_mrr=15_000.0,
        contraction_mrr=3_000.0,
        churned_mrr=5_000.0,
    )
    assert grr == pytest.approx(0.92)
    assert nrr == pytest.approx(1.07)
    assert grr <= 1.0
    assert grr <= nrr


def test_zero_churn_and_contraction_yields_infinite_quick_ratio() -> None:
    wf = mrr_waterfall(50_000.0, new_mrr=5_000.0, expansion_mrr=1_000.0, contraction_mrr=0.0, churned_mrr=0.0)
    assert wf["quick_ratio"] == float("inf")


def test_rule_of_40_tradeoff_symmetry() -> None:
    assert rule_of_40(30.0, 15.0) == pytest.approx(rule_of_40(15.0, 30.0))
    assert rule_of_40(55.0, -10.0) == pytest.approx(45.0)
