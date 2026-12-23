"""Command-line interface for the Business Prediction Engine (bpe)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .api.app import get_health_payload
from .api.routes_data import profile_dataset
from .api.routes_mlops import evaluate_drift
from .api.routes_predict import run_forecast, run_scenario_simulation
from .api.schemas import DriftRequest, ForecastRequest, ProfileRequest, ScenarioRequest


def _load_csv_rows(file_path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with Path(file_path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            parsed: Dict[str, Any] = {}
            for key, val in raw.items():
                if val is None or val == "":
                    parsed[key] = None
                    continue
                try:
                    num = float(val)
                    parsed[key] = int(num) if num.is_integer() and "." not in val else num
                except ValueError:
                    parsed[key] = val
            rows.append(parsed)
    return rows


def _parse_float_list(raw: str) -> List[float]:
    return [float(part.strip()) for part in raw.split(",") if part.strip()]


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="bpe",
        description="Business Prediction Engine CLI for profiling, forecasting, and MLOps.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("health", help="Print service health metadata as JSON.")

    p_profile = sub.add_parser("profile", help="Profile a CSV dataset.")
    p_profile.add_argument("csv_path", help="Path to input CSV file.")
    p_profile.add_argument("--name", default="dataset", help="Dataset label.")

    p_forecast = sub.add_parser("forecast", help="Run a time-series forecast.")
    p_forecast.add_argument("--series", required=True, help="Comma-separated numeric series.")
    p_forecast.add_argument("--horizon", type=int, default=6)
    p_forecast.add_argument(
        "--method",
        choices=("ets", "naive", "seasonal_naive", "moving_average", "holt"),
        default="ets",
    )
    p_forecast.add_argument("--confidence", type=float, default=0.95)

    p_scenario = sub.add_parser("scenario", help="Run a Monte Carlo revenue scenario.")
    p_scenario.add_argument("--base-revenue", type=float, required=True)
    p_scenario.add_argument("--growth-mean", type=float, default=0.05)
    p_scenario.add_argument("--growth-std", type=float, default=0.02)
    p_scenario.add_argument("--churn-rate", type=float, default=0.03)
    p_scenario.add_argument("--periods", type=int, default=12)
    p_scenario.add_argument("--simulations", type=int, default=500)

    p_drift = sub.add_parser("drift", help="Evaluate PSI/KS drift between two samples.")
    p_drift.add_argument("--feature", default="metric")
    p_drift.add_argument("--reference", required=True, help="Comma-separated reference values.")
    p_drift.add_argument("--current", required=True, help="Comma-separated current values.")
    p_drift.add_argument("--threshold", type=float, default=0.2)

    p_serve = sub.add_parser("serve", help="Start the FastAPI HTTP server with uvicorn.")
    p_serve.add_argument("--host", default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--reload", action="store_true")

    return parser


def _dump_json(payload: Any) -> str:
    if hasattr(payload, "model_dump"):
        payload = payload.model_dump()
    return json.dumps(payload, indent=2)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint returning a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "health":
        print(_dump_json(get_health_payload()))
        return 0

    if args.command == "profile":
        rows = _load_csv_rows(args.csv_path)
        result = profile_dataset(ProfileRequest(dataset_name=args.name, rows=rows))
        print(_dump_json(result))
        return 0

    if args.command == "forecast":
        series = _parse_float_list(args.series)
        req = ForecastRequest(
            series=series,
            horizon=args.horizon,
            method=args.method,
            confidence_level=args.confidence,
        )
        print(_dump_json(run_forecast(req)))
        return 0

    if args.command == "scenario":
        req = ScenarioRequest(
            base_revenue=args.base_revenue,
            growth_mean=args.growth_mean,
            growth_std=args.growth_std,
            churn_rate=args.churn_rate,
            periods=args.periods,
            simulations=args.simulations,
        )
        print(_dump_json(run_scenario_simulation(req)))
        return 0

    if args.command == "drift":
        req = DriftRequest(
            feature_name=args.feature,
            reference=_parse_float_list(args.reference),
            current=_parse_float_list(args.current),
            psi_threshold=args.threshold,
        )
        print(_dump_json(evaluate_drift(req)))
        return 0

    if args.command == "serve":
        try:
            import uvicorn  # type: ignore[import-not-found]
        except ImportError:
            print("uvicorn is required to serve the API. Install `bpe[api]`.", file=sys.stderr)
            return 1
        from .api.app import create_app

        app = create_app()
        uvicorn.run(app, host=args.host, port=args.port, reload=args.reload)
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
