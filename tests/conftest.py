"""Shared pytest fixtures for the Business Prediction Engine test suite."""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if SRC_DIR.exists() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


@pytest.fixture
def rng() -> random.Random:
    """Deterministic pseudo-random generator for reproducible tests."""
    return random.Random(2026)


@pytest.fixture
def sample_rows() -> List[Dict[str, Any]]:
    """Small business orders table with nulls and one duplicate row."""
    return [
        {"order_id": 1, "segment": "enterprise", "revenue": 1200.0, "units": 10},
        {"order_id": 2, "segment": "smb", "revenue": 250.0, "units": 2},
        {"order_id": 3, "segment": "enterprise", "revenue": 1400.0, "units": 12},
        {"order_id": 4, "segment": "smb", "revenue": None, "units": 3},
        {"order_id": 5, "segment": "mid", "revenue": 680.0, "units": 6},
        {"order_id": 6, "segment": "mid", "revenue": 720.0, "units": 7},
        {"order_id": 2, "segment": "smb", "revenue": 250.0, "units": 2},
    ]


@pytest.fixture
def trending_series() -> List[float]:
    """Monthly revenue series with linear trend and mild weekly-like oscillation."""
    return [round(100.0 + 3.5 * t + 4.0 * math.sin(t), 3) for t in range(36)]


@pytest.fixture
def seasonal_series() -> List[float]:
    """Periodic series with exact period 4 for seasonal model checks."""
    pattern = [10.0, 25.0, 15.0, 30.0]
    return pattern * 6
