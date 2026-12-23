"""Unit tests for API schemas, rate limiter, metrics, SDK client, and CLI."""

from __future__ import annotations

import json
from typing import Dict

import pytest

from bpe.api.app import APIConfig, get_health_payload
from bpe.api.client import BPEClient, BPEClientConfig
from bpe.api.middleware import (
    RequestMetrics,
    SlidingWindowRateLimiter,
    resolve_client_key,
)
from bpe.api.schemas import (
    ForecastRequest,
    HealthResponse,
    ModelRecord,
    ScenarioRequest,
)
from bpe.cli import main as cli_main


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_sliding_window_rate_limiter_enforces_and_recovers() -> None:
    clock = _FakeClock()
    limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=10.0, clock=clock)

    d1 = limiter.check("client-a")
    d2 = limiter.check("client-a")
    d3 = limiter.check("client-a")
    assert d1.allowed is True and d1.remaining == 1
    assert d2.allowed is True and d2.remaining == 0
    assert d3.allowed is False and d3.remaining == 0

    # Other client has independent quota
    assert limiter.check("client-b").allowed is True

    clock.advance(11.0)
    d4 = limiter.check("client-a")
    assert d4.allowed is True and d4.remaining == 1


def test_resolve_client_key_priority() -> None:
    assert resolve_client_key({"X-Forwarded-For": "203.0.113.1, 10.0.0.1"}, "127.0.0.1") == "203.0.113.1"
    assert resolve_client_key({"x-api-key": "secret-token-12345"}, "127.0.0.1").startswith("key:")
    assert resolve_client_key({}, "10.0.0.5") == "10.0.0.5"


def test_request_metrics_aggregates_counts_and_latency() -> None:
    metrics = RequestMetrics()
    metrics.record(200, 10.0)
    metrics.record(429, 2.0)
    metrics.record(500, 18.0)

    snap = metrics.snapshot()
    assert snap["total_requests"] == 3
    assert snap["total_errors"] == 1
    assert snap["rate_limited_requests"] == 1
    assert snap["avg_latency_ms"] == pytest.approx(10.0)
    assert snap["status_counts"] == {200: 1, 429: 1, 500: 1}


def test_schemas_support_model_dump() -> None:
    health = HealthResponse(version="1.2.3")
    assert health.model_dump()["version"] == "1.2.3"

    fc = ForecastRequest(series=[1.0, 2.0, 3.0], horizon=4)
    assert fc.model_dump()["horizon"] == 4

    sc = ScenarioRequest(base_revenue=1000.0)
    assert sc.model_dump()["base_revenue"] == 1000.0

    rec = ModelRecord(name="ets", version="1.0.0")
    assert rec.model_dump()["stage"] == "development"


def test_health_payload_and_client_url_building() -> None:
    payload = get_health_payload(APIConfig(version="0.9.0", environment="staging"), ready=True)
    assert payload["status"] == "ok"
    assert payload["version"] == "0.9.0"
    assert payload["environment"] == "staging"

    client = BPEClient(config=BPEClientConfig(base_url="https://api.example.com/", api_prefix="/api/v1/"))
    try:
        assert client.build_url("/health", versioned=False) == "https://api.example.com/health"
        assert client.build_url("predict/forecast") == "https://api.example.com/api/v1/predict/forecast"
    finally:
        client.close()


def test_cli_health_and_forecast_outputs_valid_json(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main(["health"]) == 0
    health_data: Dict[str, object] = json.loads(capsys.readouterr().out)
    assert health_data["service"] == "bpe-api"

    assert cli_main(["forecast", "--series", "10,12,14,16", "--horizon", "3", "--method", "holt"]) == 0
    fc_data = json.loads(capsys.readouterr().out)
    assert fc_data["method"] == "holt"
    assert len(fc_data["points"]) == 3
