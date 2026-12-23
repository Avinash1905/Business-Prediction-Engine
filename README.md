# Business Prediction Engine

A modular, end-to-end predictive analytics platform for business forecasting, revenue and churn intelligence, pricing and inventory optimization, causal and Monte Carlo scenario simulation, model evaluation/drift monitoring, and MLOps orchestration.

## Architecture Overview

```text
Data Ingestion & Profiling -> Time-Series & Feature Engineering
    -> Forecasting (ETS/ARIMA/Fourier/Croston) & ML Models (Linear/Trees/Ensembles)
    -> Business Intelligence (Churn/CLV/RFM/SaaS/Pricing/Attribution/Inventory)
    -> Scenario, A/B & Monte Carlo Simulation -> Backtesting, Calibration & Drift
    -> MLOps Registry, Feature Store & Workflows -> FastAPI, CLI & Web Console
```

## Module Layout

| Package / Directory | Responsibility |
| --- | --- |
| `src/bpe/core/` | Config, domain models, linear-algebra/stats helpers, exceptions, logging, telemetry, registry, cache |
| `src/bpe/data/` | CSV/JSONL/SQLite loaders, profiler, imputation, outliers, encoders, calendars, lag/window features, splits |
| `src/bpe/forecasting/` | Naive, MA/EMA, Holt/Holt-Winters, decomposition, ARIMA/SARIMA, Fourier, Croston, intervals, reconciliation |
| `src/bpe/ml/` | Linear/Ridge/Lasso, Logistic, CART, Random Forest, GBDT, KNN, Naive Bayes, K-Means, stacking |
| `src/bpe/business/` | Churn, CLV, RFM, SaaS MRR/NRR cohorts, EOQ/safety stock, elasticity/pricing, leads, attribution, unit econ |
| `src/bpe/simulation/` | Scenarios, sensitivity, Monte Carlo, what-if, A/B tests, Bayesian/bandits, DiD/uplift, queuing, optimizer |
| `src/bpe/evaluation/` | Regression/classification/lift metrics, calibration, backtesting, residual checks, PSI/KS/concept drift, SHAP |
| `src/bpe/mlops/` | Model registry, experiments, feature store, HPO, batch scoring, shadow router, explainability, SLA monitor |
| `src/bpe/workflows/` | DAG pipeline runner, retraining scheduler & alert webhooks |
| `src/bpe/api/` | FastAPI app factory, middleware, schemas, forecast/predict/scenario/registry routes, SDK client & CLI |
| `frontend/src/` | TypeScript types, API client, React forecast/KPI/scenario/churn/drift/registry console |
| `tests/` | Unit test suites across data, forecasting, ML, business models, simulation, eval & MLOps |
| `infra/` | Dockerfile, Compose, Kubernetes, Helm values & GitHub Actions CI |
| `docs/` | Architecture, API reference, modeling guide, deployment runbook & ADR |

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## License

MIT
