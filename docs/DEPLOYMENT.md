# Deployment Guide

## Local Development with Docker Compose

```bash
docker compose -f infra/docker-compose.yml up --build
```

- API server: `http://localhost:8000` (OpenAPI docs at `/docs`, health at `/health`)
- Dashboard UI: `http://localhost:5173`

## Container Build

The multi-stage image in `infra/Dockerfile` builds wheels in a builder stage and runs as a non-root `bpe` user in the runtime stage with a built-in HTTP `/health` check.

```bash
docker build -f infra/Dockerfile -t bpe-api:0.1.0 .
docker run --rm -p 8000:8000 -e BPE_ENV=production bpe-api:0.1.0
```

## Kubernetes & Helm

- Raw manifests: `infra/k8s/deployment.yaml` defines a 2-replica zero-downtime `RollingUpdate` deployment (`maxUnavailable: 0`), liveness/readiness probes, CPU/memory requests & limits, and a `ClusterIP` Service.
- Helm configuration: `infra/helm/values.yaml` exposes replica count, autoscaling targets (`minReplicas: 2`, `maxReplicas: 8`, 70% CPU), CORS origins, and rate-limit settings.

## Production Checklist

1. Restrict `allow_origins` in `CORSConfig` to trusted dashboard domains.
2. Place TLS termination and API-key/OAuth enforcement at the ingress gateway.
3. Back `ModelRegistryStore` and `ExperimentStore` with persistent storage (e.g., PostgreSQL + object store) for multi-replica deployments.
4. Scrape `/metrics` and monitor `rate_limited_requests`, `total_errors`, and `avg_latency_ms`.
5. Run `ci.yml` gates (syntax check, `pytest`, and frontend `tsc --noEmit`) before every release tag.
