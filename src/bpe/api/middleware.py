"""Middleware utilities for request tracing, CORS, metrics, and rate limiting."""

from __future__ import annotations

import threading
import time
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

try:
    from fastapi import FastAPI, Request
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse

    FASTAPI_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised in minimal environments
    FastAPI = Any  # type: ignore[misc,assignment]
    Request = Any  # type: ignore[misc,assignment]
    CORSMiddleware = None  # type: ignore[assignment]
    JSONResponse = None  # type: ignore[assignment]
    FASTAPI_AVAILABLE = False


@dataclass(frozen=True)
class CORSConfig:
    """Cross-Origin Resource Sharing configuration."""

    allow_origins: Tuple[str, ...] = ("*",)
    allow_credentials: bool = False
    allow_methods: Tuple[str, ...] = ("GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS")
    allow_headers: Tuple[str, ...] = ("Authorization", "Content-Type", "X-Request-ID")
    max_age: int = 600


@dataclass(frozen=True)
class RateLimitConfig:
    """Configuration for per-client rate limiting."""

    requests_per_minute: int = 120
    burst: int = 30
    enabled: bool = True
    exempt_paths: Tuple[str, ...] = ("/health", "/ready", "/metrics")


@dataclass(frozen=True)
class RateLimitDecision:
    """Outcome of a single rate-limit check."""

    allowed: bool
    remaining: int
    reset_after_seconds: float
    limit: int


class SlidingWindowRateLimiter:
    """Thread-safe sliding-window rate limiter keyed by client identifier."""

    def __init__(
        self,
        max_requests: int = 120,
        window_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_requests <= 0:
            raise ValueError("max_requests must be positive")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._events: Dict[str, Deque[float]] = defaultdict(deque)

    def check(self, client_key: str) -> RateLimitDecision:
        """Record a request for ``client_key`` if within quota and return decision."""
        now = self._clock()
        cutoff = now - self.window_seconds
        with self._lock:
            bucket = self._events[client_key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_requests:
                reset_after = max(0.0, bucket[0] + self.window_seconds - now)
                return RateLimitDecision(
                    allowed=False,
                    remaining=0,
                    reset_after_seconds=round(reset_after, 3),
                    limit=self.max_requests,
                )
            bucket.append(now)
            remaining = max(0, self.max_requests - len(bucket))
            reset_after = max(0.0, bucket[0] + self.window_seconds - now)
            return RateLimitDecision(
                allowed=True,
                remaining=remaining,
                reset_after_seconds=round(reset_after, 3),
                limit=self.max_requests,
            )

    def reset(self, client_key: Optional[str] = None) -> None:
        """Clear tracked timestamps for one client or all clients."""
        with self._lock:
            if client_key is None:
                self._events.clear()
            else:
                self._events.pop(client_key, None)


class RateLimiter(SlidingWindowRateLimiter):
    """Alias configured directly from ``RateLimitConfig``."""

    def __init__(
        self,
        config: Optional[RateLimitConfig] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config or RateLimitConfig()
        super().__init__(
            max_requests=self.config.requests_per_minute,
            window_seconds=60.0,
            clock=clock,
        )


@dataclass
class RequestMetrics:
    """In-memory request counters and latency summary."""

    total_requests: int = 0
    total_errors: int = 0
    rate_limited_requests: int = 0
    total_latency_ms: float = 0.0
    status_counts: Dict[int, int] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record(self, status_code: int, latency_ms: float) -> None:
        with self._lock:
            self.total_requests += 1
            self.total_latency_ms += latency_ms
            self.status_counts[status_code] = self.status_counts.get(status_code, 0) + 1
            if status_code >= 500:
                self.total_errors += 1
            elif status_code == 429:
                self.rate_limited_requests += 1

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            avg_ms = (
                self.total_latency_ms / self.total_requests
                if self.total_requests > 0
                else 0.0
            )
            return {
                "total_requests": self.total_requests,
                "total_errors": self.total_errors,
                "rate_limited_requests": self.rate_limited_requests,
                "avg_latency_ms": round(avg_ms, 3),
                "status_counts": dict(self.status_counts),
            }


def resolve_client_key(headers: Dict[str, str], client_host: str = "unknown") -> str:
    """Extract a stable rate-limit key from headers or peer address."""
    forwarded = headers.get("x-forwarded-for") or headers.get("X-Forwarded-For")
    if forwarded:
        return forwarded.split(",")[0].strip() or client_host
    api_key = headers.get("x-api-key") or headers.get("X-API-Key")
    if api_key:
        return f"key:{api_key[:16]}"
    return client_host


def configure_middleware(
    app: FastAPI,
    cors_config: Optional[CORSConfig] = None,
    rate_limit_config: Optional[RateLimitConfig] = None,
    metrics: Optional[RequestMetrics] = None,
) -> Tuple[RateLimiter, RequestMetrics]:
    """Attach CORS, request tracing, timing metrics, and rate-limiting middleware."""
    if not FASTAPI_AVAILABLE:
        raise RuntimeError("fastapi is required to attach HTTP middleware")

    cors = cors_config or CORSConfig()
    rl_config = rate_limit_config or RateLimitConfig()
    limiter = RateLimiter(rl_config)
    req_metrics = metrics or RequestMetrics()

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cors.allow_origins),
        allow_credentials=cors.allow_credentials,
        allow_methods=list(cors.allow_methods),
        allow_headers=list(cors.allow_headers),
        max_age=cors.max_age,
    )

    exempt: List[str] = list(rl_config.exempt_paths)

    @app.middleware("http")
    async def request_context_and_rate_limit(request: Request, call_next: Callable[..., Any]) -> Any:
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        start = time.perf_counter()

        if rl_config.enabled and request.url.path not in exempt:
            client_host = request.client.host if request.client else "unknown"
            key = resolve_client_key(dict(request.headers), client_host)
            decision = limiter.check(key)
            if not decision.allowed:
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                req_metrics.record(429, elapsed_ms)
                return JSONResponse(
                    status_code=429,
                    content={
                        "error": "rate_limit_exceeded",
                        "message": "Too many requests; please retry shortly.",
                        "request_id": request_id,
                    },
                    headers={
                        "X-Request-ID": request_id,
                        "X-RateLimit-Limit": str(decision.limit),
                        "X-RateLimit-Remaining": "0",
                        "Retry-After": str(max(1, int(decision.reset_after_seconds + 0.999))),
                    },
                )
        else:
            decision = None

        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        req_metrics.record(response.status_code, elapsed_ms)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
        if decision is not None:
            response.headers["X-RateLimit-Limit"] = str(decision.limit)
            response.headers["X-RateLimit-Remaining"] = str(decision.remaining)
        return response

    return limiter, req_metrics
