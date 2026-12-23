# Architecture Overview

The **Business Prediction Engine (`bpe`)** is a modular analytics, forecasting, simulation, and MLOps platform designed to run both as a pure-Python library and as a FastAPI-backed service with a React/TypeScript dashboard.

## Layered Design

1. **Core & Data (`src/bpe/data`, `src/bpe/api/routes_data.py`)**
   - Tabular profiling, null-ratio validation, Tukey IQR outlier detection, median imputation, scaling, lag features, and rolling statistics.
2. **Modeling & Simulation (`src/bpe/api/routes_predict.py`)**
   - Time-series forecasting (ETS, Holt linear trend, seasonal naive, moving average, naive) with expanding normal-approximation prediction intervals.
   - Tabular linear regression and logistic classification scoring.
   - Deterministic seeded Monte Carlo revenue scenario simulation and cohort retention curves.
3. **Evaluation & MLOps (`src/bpe/api/routes_mlops.py`)**
   - Two-sample drift checks using Population Stability Index (PSI) and Kolmogorov-Smirnov (KS) statistics.
   - Thread-safe model registry supporting `development`, `staging`, `production`, and `archived` lifecycle transitions.
   - Experiment tracking store capturing parameters, metrics, and status.
4. **Delivery Surfaces**
   - **HTTP API** (`src/bpe/api/app.py`, `middleware.py`, `schemas.py`): FastAPI app factory with CORS, request-ID propagation, timing metrics, and sliding-window rate limiting.
   - **Python SDK & CLI** (`src/bpe/api/client.py`, `src/bpe/cli.py`): `httpx` client with stdlib `urllib` fallback and `argparse` CLI.
   - **Web Dashboard** (`frontend/src/`): Strict TypeScript + React UI for KPIs, forecasts, cohort retention, what-if scenarios, drift alerts, and model promotion.

## Optional-Dependency Strategy

Web and HTTP libraries (`fastapi`, `pydantic`, `httpx`, `uvicorn`) are isolated behind `try/except ImportError` guards. Business logic, schema dataclasses, CLI subcommands, and unit tests remain executable in minimal Python environments.

## Data Flow

```text
Client / UI / CLI
    │
    ▼
FastAPI App Factory ──► CORS + Request ID + Sliding-Window Rate Limiter
    │
    ├── /api/v1/data/*     ──► Profile / Validate / Outliers / Features
    ├── /api/v1/predict/*  ──► Forecast / Score / Scenario / Retention
    └── /api/v1/mlops/*    ──► Drift (PSI/KS) / Registry / Experiments
```
