"""HTTP API package for the Business Prediction Engine (bpe).

Optional web dependencies (``fastapi``, ``uvicorn``, ``pydantic``) are guarded
so pure-Python SDK, CLI, and test workflows can import this package cleanly.
"""

from __future__ import annotations

from .app import APIConfig, AppUnavailableError, create_app, get_health_payload
from .middleware import (
    CORSConfig,
    FASTAPI_AVAILABLE,
    RateLimitConfig,
    RateLimitDecision,
    RateLimiter,
    RequestMetrics,
    SlidingWindowRateLimiter,
)

__all__ = [
    "APIConfig",
    "AppUnavailableError",
    "CORSConfig",
    "FASTAPI_AVAILABLE",
    "RateLimitConfig",
    "RateLimitDecision",
    "RateLimiter",
    "RequestMetrics",
    "SlidingWindowRateLimiter",
    "create_app",
    "get_health_payload",
]
