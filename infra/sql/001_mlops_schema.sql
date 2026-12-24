-- Business-Prediction-Engine (bpe)
-- Migration 001: Core MLOps registry, training runs, evaluations, and promotions.
-- Compatible with PostgreSQL 14+.

BEGIN;

CREATE SCHEMA IF NOT EXISTS bpe_mlops;

CREATE TABLE IF NOT EXISTS bpe_mlops.models (
    model_id        BIGSERIAL PRIMARY KEY,
    model_name      VARCHAR(128) NOT NULL UNIQUE,
    domain          VARCHAR(64)  NOT NULL,
    owner_team      VARCHAR(128) NOT NULL,
    description     TEXT         NOT NULL DEFAULT '',
    created_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS bpe_mlops.model_versions (
    version_id      BIGSERIAL PRIMARY KEY,
    model_id        BIGINT       NOT NULL REFERENCES bpe_mlops.models (model_id) ON DELETE CASCADE,
    version         VARCHAR(64)  NOT NULL,
    stage           VARCHAR(32)  NOT NULL DEFAULT 'staging'
                    CHECK (stage IN ('draft', 'staging', 'champion', 'archived', 'rejected')),
    artifact_uri    TEXT         NOT NULL,
    artifact_sha256 CHAR(64)     NOT NULL,
    git_commit      VARCHAR(64)  NOT NULL DEFAULT '',
    hyperparams     JSONB        NOT NULL DEFAULT '{}'::jsonb,
    created_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    promoted_at     TIMESTAMPTZ,
    UNIQUE (model_id, version)
);

CREATE INDEX IF NOT EXISTS idx_model_versions_stage
    ON bpe_mlops.model_versions (model_id, stage);

CREATE TABLE IF NOT EXISTS bpe_mlops.training_runs (
    run_id          BIGSERIAL PRIMARY KEY,
    version_id      BIGINT       REFERENCES bpe_mlops.model_versions (version_id) ON DELETE SET NULL,
    model_name      VARCHAR(128) NOT NULL,
    status          VARCHAR(32)  NOT NULL
                    CHECK (status IN ('queued', 'running', 'succeeded', 'failed', 'cancelled')),
    dataset_ref     TEXT         NOT NULL,
    started_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    finished_at     TIMESTAMPTZ,
    duration_ms     BIGINT       CHECK (duration_ms IS NULL OR duration_ms >= 0),
    error_message   TEXT
);

CREATE INDEX IF NOT EXISTS idx_training_runs_model_status
    ON bpe_mlops.training_runs (model_name, status, started_at DESC);

CREATE TABLE IF NOT EXISTS bpe_mlops.evaluation_metrics (
    metric_id       BIGSERIAL PRIMARY KEY,
    version_id      BIGINT       NOT NULL REFERENCES bpe_mlops.model_versions (version_id) ON DELETE CASCADE,
    dataset_split   VARCHAR(32)  NOT NULL
                    CHECK (dataset_split IN ('train', 'val', 'test', 'shadow', 'prod')),
    metric_name     VARCHAR(64)  NOT NULL,
    metric_value    DOUBLE PRECISION NOT NULL,
    slice_name      VARCHAR(64)  NOT NULL DEFAULT 'global',
    recorded_at     TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_eval_metrics_lookup
    ON bpe_mlops.evaluation_metrics (version_id, dataset_split, metric_name);

CREATE TABLE IF NOT EXISTS bpe_mlops.promotion_events (
    event_id        BIGSERIAL PRIMARY KEY,
    model_id        BIGINT       NOT NULL REFERENCES bpe_mlops.models (model_id) ON DELETE CASCADE,
    from_version_id BIGINT       REFERENCES bpe_mlops.model_versions (version_id) ON DELETE SET NULL,
    to_version_id   BIGINT       NOT NULL REFERENCES bpe_mlops.model_versions (version_id) ON DELETE CASCADE,
    decision        VARCHAR(16)  NOT NULL CHECK (decision IN ('promote', 'rollback', 'reject')),
    actor           VARCHAR(128) NOT NULL,
    gate_summary    JSONB        NOT NULL DEFAULT '{}'::jsonb,
    reason          TEXT         NOT NULL DEFAULT '',
    decided_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_promotion_events_model_time
    ON bpe_mlops.promotion_events (model_id, decided_at DESC);

COMMIT;
