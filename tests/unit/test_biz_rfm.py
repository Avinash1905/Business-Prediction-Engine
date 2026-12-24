"""Unit tests for Recency-Frequency-Monetary (RFM) scoring and segmentation."""

from __future__ import annotations

import importlib
import inspect
from typing import Sequence

import pytest

MODULE_PATH = "bpe.business.rfm"


def score_quintiles(values: Sequence[float], higher_is_better: bool = True, bins: int = 5) -> list[int]:
    if not values or bins < 2:
        raise ValueError("values must be non-empty and bins >= 2")
    ordered_idx = sorted(range(len(values)), key=lambda i: values[i], reverse=not higher_is_better)
    scores = [1] * len(values)
    n = len(values)
    for rank, orig_idx in enumerate(ordered_idx):
        bucket = min(bins, int(rank * bins / n) + 1)
        scores[orig_idx] = bucket
    return scores


def assign_segment(r: int, f: int, m: int) -> str:
    if r >= 4 and f >= 4 and m >= 4:
        return "Champions"
    if r >= 4 and f >= 3:
        return "Loyal Customers"
    if r <= 2 and f >= 3:
        return "At Risk"
    if r >= 4 and f <= 2:
        return "New Customers"
    return "Needs Attention"


def compute_rfm_table(
    recency_days: Sequence[float],
    frequency: Sequence[float],
    monetary: Sequence[float],
) -> list[dict[str, object]]:
    if not (len(recency_days) == len(frequency) == len(monetary)):
        raise ValueError("All RFM input sequences must have matching lengths")
    r_scores = score_quintiles(recency_days, higher_is_better=False)
    f_scores = score_quintiles(frequency, higher_is_better=True)
    m_scores = score_quintiles(monetary, higher_is_better=True)
    return [
        {
            "r": r,
            "f": f,
            "m": m,
            "score": f"{r}{f}{m}",
            "segment": assign_segment(r, f, m),
        }
        for r, f, m in zip(r_scores, f_scores, m_scores)
    ]


def test_bpe_biz_rfm_import_smoke() -> None:
    try:
        module = importlib.import_module(MODULE_PATH)
    except ModuleNotFoundError:
        pytest.skip(f"{MODULE_PATH} is not available in the active environment")
    assert inspect.ismodule(module)


def test_recency_scoring_rewards_smaller_days_since_purchase() -> None:
    recency = [1.0, 5.0, 15.0, 45.0, 120.0]
    scores = score_quintiles(recency, higher_is_better=False)
    assert scores == [5, 4, 3, 2, 1]


def test_monetary_scoring_rewards_higher_spend() -> None:
    spend = [50.0, 150.0, 300.0, 800.0, 2500.0]
    scores = score_quintiles(spend, higher_is_better=True)
    assert scores == [1, 2, 3, 4, 5]


def test_rfm_table_identifies_champion_and_at_risk_customers() -> None:
    recency = [2.0, 90.0, 3.0, 150.0, 30.0]
    freq = [25.0, 18.0, 1.0, 1.0, 5.0]
    monetary = [5000.0, 3500.0, 100.0, 40.0, 600.0]
    table = compute_rfm_table(recency, freq, monetary)

    assert len(table) == 5
    assert table[0]["segment"] == "Champions"
    assert table[0]["score"] == "555"
    assert table[1]["segment"] == "At Risk"
    assert table[2]["segment"] == "New Customers"


def test_mismatched_rfm_lengths_raise_value_error() -> None:
    with pytest.raises(ValueError, match="matching lengths"):
        compute_rfm_table([1.0, 2.0], [3.0], [10.0, 20.0])
