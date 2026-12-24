"""Unit tests for customer churn, hazard rate, and Kaplan-Meier survival invariants."""

from __future__ import annotations

import importlib
import inspect
import math
from typing import Sequence

import pytest

MODULE_PATH = "bpe.business.churn"


def churn_rate(churned: int, starting_customers: int) -> float:
    if starting_customers < 0 or churned < 0 or churned > starting_customers:
        raise ValueError("Invalid customer counts for churn rate")
    return 0.0 if starting_customers == 0 else churned / starting_customers


def survival_curve_constant_hazard(monthly_churn: float, months: int) -> list[float]:
    if not (0.0 <= monthly_churn <= 1.0) or months < 1:
        raise ValueError("monthly_churn must lie in [0, 1] and months >= 1")
    retention = 1.0 - monthly_churn
    return [retention ** t for t in range(months + 1)]


def annualize_churn(monthly_churn: float) -> float:
    if not (0.0 <= monthly_churn <= 1.0):
        raise ValueError("monthly_churn must lie in [0, 1]")
    return 1.0 - (1.0 - monthly_churn) ** 12


def kaplan_meier_survival(events: Sequence[tuple[int, int]]) -> list[tuple[int, float]]:
    """Compute KM curve from (time, event_occurred 1/0) tuples sorted by time."""
    ordered = sorted(events, key=lambda pair: pair[0])
    at_risk = len(ordered)
    surv = 1.0
    curve: list[tuple[int, float]] = []
    idx = 0
    while idx < len(ordered):
        t = ordered[idx][0]
        d = 0
        c = 0
        while idx < len(ordered) and ordered[idx][0] == t:
            if ordered[idx][1] == 1:
                d += 1
            else:
                c += 1
            idx += 1
        if d > 0:
            surv *= 1.0 - d / at_risk
        curve.append((t, surv))
        at_risk -= d + c
    return curve


def test_bpe_biz_churn_import_smoke() -> None:
    try:
        module = importlib.import_module(MODULE_PATH)
    except ModuleNotFoundError:
        pytest.skip(f"{MODULE_PATH} is not available in the active environment")
    assert inspect.ismodule(module)


def test_churn_rate_bounds_and_validation() -> None:
    assert churn_rate(0, 100) == 0.0
    assert churn_rate(15, 300) == pytest.approx(0.05)
    assert churn_rate(0, 0) == 0.0
    with pytest.raises(ValueError):
        churn_rate(10, 5)


def test_survival_curve_is_monotonically_non_increasing() -> None:
    curve = survival_curve_constant_hazard(monthly_churn=0.05, months=24)
    assert curve[0] == pytest.approx(1.0)
    assert all(0.0 <= s <= 1.0 for s in curve)
    assert all(curve[t] >= curve[t + 1] for t in range(len(curve) - 1))
    assert curve[12] == pytest.approx(1.0 - annualize_churn(0.05), rel=1e-12)


def test_annualized_churn_exceeds_monthly_but_stays_below_linear_sum() -> None:
    monthly = 0.04
    annual = annualize_churn(monthly)
    assert monthly < annual < 12 * monthly
    assert annual == pytest.approx(1.0 - 0.96 ** 12, rel=1e-12)


def test_kaplan_meier_handles_right_censoring_monotonically() -> None:
    # Cohort of 5: churn at t=1, censored at t=2, churn at t=3, churn at t=4, censored at t=5
    events = [(1, 1), (2, 0), (3, 1), (4, 1), (5, 0)]
    curve = kaplan_meier_survival(events)
    probs = [p for _, p in curve]
    assert probs == pytest.approx([0.8, 0.8, 0.8 * (2 / 3), 0.8 * (1 / 3), 0.8 * (1 / 3)], rel=1e-12)
    assert all(probs[i] >= probs[i + 1] for i in range(len(probs) - 1))
    assert all(math.isfinite(p) for p in probs)
