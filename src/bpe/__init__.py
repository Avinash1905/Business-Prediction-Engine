"""Business Prediction Engine (bpe).

A modular, dependency-light Python toolkit for time-series ingestion, data
quality validation, feature engineering, statistical forecasting, backtesting,
and decision-support analytics.
"""

from __future__ import annotations

__title__ = "bpe"
__description__ = "Business Prediction Engine for time-series forecasting and analytics."
__version__ = "0.1.0"
__license__ = "MIT"


def get_version() -> str:
    """Return the semantic version string of the installed ``bpe`` package."""
    return __version__


__all__ = [
    "__description__",
    "__license__",
    "__title__",
    "__version__",
    "get_version",
]
