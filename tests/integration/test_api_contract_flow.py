"""Integration test for the prediction API request/response contract."""

from __future__ import annotations

import json
import unittest
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Tuple


@dataclass(frozen=True)
class PredictionRequest:
    """Validated prediction request payload."""

    request_id: str
    model_name: str
    model_version: str
    horizon: int
    features: Dict[str, float]


@dataclass(frozen=True)
class PredictionResponse:
    """Standardized prediction API response envelope."""

    request_id: str
    model_name: str
    model_version: str
    predictions: List[float]
    lower_bounds: List[float]
    upper_bounds: List[float]
    latency_ms: float
    status: str = "ok"


@dataclass(frozen=True)
class ApiError:
    """Structured error envelope for failed API requests."""

    code: str
    message: str
    field: str = ""


def parse_request(raw_json: str) -> Tuple[PredictionRequest | None, ApiError | None]:
    """Parse and validate a raw JSON prediction request."""
    try:
        payload = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        return None, ApiError(code="INVALID_JSON", message=str(exc))

    if not isinstance(payload, dict):
        return None, ApiError(code="INVALID_TYPE", message="Payload must be an object")

    for required in ("request_id", "model_name", "model_version", "horizon", "features"):
        if required not in payload:
            return None, ApiError(code="MISSING_FIELD", message=f"Missing {required}", field=required)

    horizon = payload["horizon"]
    if not isinstance(horizon, int) or isinstance(horizon, bool) or not (1 <= horizon <= 90):
        return None, ApiError(code="INVALID_HORIZON", message="horizon must be int in [1, 90]", field="horizon")

    features = payload["features"]
    if not isinstance(features, dict) or not features:
        return None, ApiError(code="INVALID_FEATURES", message="features must be non-empty object", field="features")

    coerced: Dict[str, float] = {}
    for key, value in features.items():
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return None, ApiError(
                code="INVALID_FEATURE_VALUE",
                message=f"Feature '{key}' must be numeric",
                field=f"features.{key}",
            )
        coerced[str(key)] = float(value)

    return (
        PredictionRequest(
            request_id=str(payload["request_id"]),
            model_name=str(payload["model_name"]),
            model_version=str(payload["model_version"]),
            horizon=horizon,
            features=coerced,
        ),
        None,
    )


def handle_predict(raw_json: str) -> Tuple[int, Dict[str, Any]]:
    """Simulate API handler enforcing request and response contracts."""
    req, err = parse_request(raw_json)
    if err is not None:
        return 400, {"status": "error", "error": asdict(err)}
    assert req is not None

    base = req.features.get("baseline", 100.0)
    trend = req.features.get("trend", 0.0)
    promo = req.features.get("promo", 0.0)

    preds: List[float] = []
    lows: List[float] = []
    highs: List[float] = []
    for step in range(1, req.horizon + 1):
        point = round(base + step * trend + promo * 5.0, 4)
        spread = round(max(1.0, abs(point) * 0.08 + step * 0.25), 4)
        preds.append(point)
        lows.append(round(point - spread, 4))
        highs.append(round(point + spread, 4))

    response = PredictionResponse(
        request_id=req.request_id,
        model_name=req.model_name,
        model_version=req.model_version,
        predictions=preds,
        lower_bounds=lows,
        upper_bounds=highs,
        latency_ms=4.2,
    )
    return 200, asdict(response)


class TestApiContractFlow(unittest.TestCase):
    """Contract tests covering serialization, bounds ordering, and errors."""

    def test_valid_request_returns_ordered_intervals(self) -> None:
        raw = json.dumps(
            {
                "request_id": "req-001",
                "model_name": "demand_v3",
                "model_version": "3.1.0",
                "horizon": 4,
                "features": {"baseline": 50.0, "trend": 2.5, "promo": 1.0},
            }
        )
        code, body = handle_predict(raw)
        self.assertEqual(code, 200)
        self.assertEqual(body["status"], "ok")
        self.assertEqual(len(body["predictions"]), 4)
        for lo, mid, hi in zip(body["lower_bounds"], body["predictions"], body["upper_bounds"]):
            self.assertLessEqual(lo, mid)
            self.assertLessEqual(mid, hi)

    def test_invalid_horizon_returns_400_with_field_error(self) -> None:
        raw = json.dumps(
            {
                "request_id": "req-002",
                "model_name": "demand_v3",
                "model_version": "3.1.0",
                "horizon": 0,
                "features": {"baseline": 20.0},
            }
        )
        code, body = handle_predict(raw)
        self.assertEqual(code, 400)
        self.assertEqual(body["error"]["code"], "INVALID_HORIZON")
        self.assertEqual(body["error"]["field"], "horizon")

    def test_malformed_json_returns_400(self) -> None:
        code, body = handle_predict("{not-json")
        self.assertEqual(code, 400)
        self.assertEqual(body["error"]["code"], "INVALID_JSON")

    def test_non_numeric_feature_is_rejected(self) -> None:
        raw = json.dumps(
            {
                "request_id": "req-003",
                "model_name": "demand_v3",
                "model_version": "3.1.0",
                "horizon": 2,
                "features": {"baseline": "high"},
            }
        )
        code, body = handle_predict(raw)
        self.assertEqual(code, 400)
        self.assertEqual(body["error"]["field"], "features.baseline")


if __name__ == "__main__":
    unittest.main()
