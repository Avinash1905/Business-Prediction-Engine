"""FastAPI application factory for the Business Prediction Engine."""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .middleware import (
    CORSConfig,
    FASTAPI_AVAILABLE,
    RateLimitConfig,
    RequestMetrics,
    configure_middleware,
)

logger = logging.getLogger("bpe.api")

try:
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse
except ImportError:  # pragma: no cover
    FastAPI = Any  # type: ignore[misc,assignment]
    Request = Any  # type: ignore[misc,assignment]
    JSONResponse = None  # type: ignore[assignment]


class AppUnavailableError(RuntimeError):
    """Raised when ``create_app`` is invoked without FastAPI installed."""


@dataclass(frozen=True)
class APIConfig:
    """Runtime settings for the BPE HTTP service."""

    title: str = "Business Prediction Engine API"
    version: str = "0.1.0"
    api_prefix: str = "/api/v1"
    environment: str = field(default_factory=lambda: os.getenv("BPE_ENV", "development"))
    debug: bool = False
    cors: CORSConfig = field(default_factory=CORSConfig)
    rate_limit: RateLimitConfig = field(default_factory=RateLimitConfig)
    docs_url: Optional[str] = "/docs"
    redoc_url: Optional[str] = "/redoc"


def get_health_payload(
    config: Optional[APIConfig] = None,
    started_at: Optional[float] = None,
    ready: bool = True,
) -> Dict[str, Any]:
    """Return a JSON-serializable service health payload."""
    cfg = config or APIConfig()
    uptime_s = round(max(0.0, time.time() - started_at), 2) if started_at else 0.0
    return {
        "status": "ok" if ready else "degraded",
        "service": "bpe-api",
        "version": cfg.version,
        "environment": cfg.environment,
        "uptime_seconds": uptime_s,
    }


def _mount_optional_routers(app: FastAPI, prefix: str) -> List[str]:
    """Mount data, prediction, and MLOps routers if their modules are present."""
    mounted: List[str] = []
    router_specs = (
        ("bpe.api.routes_data", "create_data_router", "data"),
        ("bpe.api.routes_predict", "create_predict_router", "predict"),
        ("bpe.api.routes_mlops", "create_mlops_router", "mlops"),
    )
    for module_name, factory_name, label in router_specs:
        try:
            module = __import__(module_name, fromlist=[factory_name])
            factory = getattr(module, factory_name, None)
            if callable(factory):
                app.include_router(factory(), prefix=prefix)
                mounted.append(label)
        except ImportError:
            logger.debug("Optional router module %s not available", module_name)
    return mounted


def create_app(config: Optional[APIConfig] = None) -> FastAPI:
    """Create and configure a FastAPI instance for BPE."""
    if not FASTAPI_AVAILABLE:
        raise AppUnavailableError(
            "FastAPI is not installed. Install API extras with `pip install 'bpe[api]'`."
        )

    cfg = config or APIConfig()
    started_at = time.time()
    metrics = RequestMetrics()

    app = FastAPI(
        title=cfg.title,
        version=cfg.version,
        debug=cfg.debug,
        docs_url=cfg.docs_url,
        redoc_url=cfg.redoc_url,
    )

    limiter, req_metrics = configure_middleware(
        app,
        cors_config=cfg.cors,
        rate_limit_config=cfg.rate_limit,
        metrics=metrics,
    )

    app.state.config = cfg
    app.state.started_at = started_at
    app.state.rate_limiter = limiter
    app.state.metrics = req_metrics
    app.state.mounted_routers = _mount_optional_routers(app, cfg.api_prefix)

    @app.exception_handler(ValueError)
    async def handle_value_error(request: Request, exc: ValueError) -> Any:
        return JSONResponse(
            status_code=422,
            content={
                "error": "validation_error",
                "message": str(exc),
                "path": request.url.path,
            },
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> Any:
        logger.exception("Unhandled error on %s", request.url.path)
        return JSONResponse(
            status_code=500,
            content={
                "error": "internal_server_error",
                "message": "An unexpected error occurred." if not cfg.debug else str(exc),
                "path": request.url.path,
            },
        )

    @app.get("/health", tags=["system"])
    async def health() -> Dict[str, Any]:
        return get_health_payload(cfg, started_at=started_at, ready=True)

    @app.get("/ready", tags=["system"])
    async def ready() -> Dict[str, Any]:
        payload = get_health_payload(cfg, started_at=started_at, ready=True)
        payload["routers"] = list(app.state.mounted_routers)
        return payload

    @app.get("/metrics", tags=["system"])
    async def get_metrics() -> Dict[str, Any]:
        return req_metrics.snapshot()

    return app
