# API & CLI Guide

## Base Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Liveness probe returning status, version, environment, and uptime. |
| `GET` | `/ready` | Readiness probe including mounted router names. |
| `GET` | `/metrics` | In-memory request totals, error counts, rate-limit hits, and mean latency. |

## Versioned Routes (`/api/v1`)

### Data
- `POST /api/v1/data/profile` — Column types, null ratios, uniqueness, duplicate count, and numeric summary stats.
- `POST /api/v1/data/features` — Lag, rolling mean, and optional z-score normalization features.
- `POST /api/v1/data/outliers` — Tukey IQR outlier indices and bounds.
- `POST /api/v1/data/validate` — Required-column presence and max null-ratio enforcement.

### Prediction & Scenarios
- `POST /api/v1/predict/forecast` — Point forecasts and prediction intervals (`ets`, `holt`, `naive`, `seasonal_naive`, `moving_average`).
- `POST /api/v1/predict/score` — Linear regression or logistic classification batch scoring.
- `POST /api/v1/predict/scenario` — Monte Carlo terminal revenue quantiles (`p10`, `p50`, `p90`, `mean`).
- `GET /api/v1/predict/retention?monthly_churn=0.05&months=12` — Monthly retention and cumulative churn curve.

### MLOps
- `POST /api/v1/mlops/drift` — PSI, KS statistic, mean shift, and severity (`none`, `moderate`, `high`).
- `GET /api/v1/mlops/models` — List registered models (optional `?name=` filter).
- `POST /api/v1/mlops/models` — Register a model version.
- `POST /api/v1/mlops/models/{name}/{version}/promote?stage=production` — Promote stage; promoting to `production` archives any prior production version.
- `GET /api/v1/mlops/experiments` / `POST /api/v1/mlops/experiments` — Retrieve or log experiment runs.

## Python SDK Example

```python
from bpe.api.client import BPEClient

with BPEClient(base_url="http://localhost:8000", api_key="your-key") as client:
    fc = client.forecast([100, 108, 115, 121, 130], horizon=6, method="holt")
    print(fc["points"])
```

## CLI Quickstart

```bash
python -m bpe.cli health
python -m bpe.cli forecast --series 10,12,14,16,18 --horizon 4 --method holt
python -m bpe.cli scenario --base-revenue 100000 --growth-mean 0.05 --churn-rate 0.03
python -m bpe.cli drift --feature revenue --reference 10,11,12,13,14 --current 20,21,22,23,24
```
