-- Business-Prediction-Engine (bpe)
-- Migration 002: Feature drift events, alert acknowledgements, and retrain triggers.
-- Depends on: 001_mlops_schema.sql (PostgreSQL 14+).

BEGIN;

CREATE TABLE IF NOT EXISTS bpe_mlops.drift_snapshots (
    snapshot_id         BIGSERIAL PRIMARY KEY,
    model_id            BIGINT           NOT NULL REFERENCES bpe_mlops.models (model_id) ON DELETE CASCADE,
    version_id          BIGINT           REFERENCES bpe_mlops.model_versions (version_id) ON DELETE SET NULL,
    window_start        TIMESTAMPTZ      NOT NULL,
    window_end          TIMESTAMPTZ      NOT NULL,
    overall_status      VARCHAR(16)      NOT NULL CHECK (overall_status IN ('ok', 'warning', 'critical')),
    max_psi             DOUBLE PRECISION NOT NULL CHECK (max_psi >= 0),
    retrain_recommended BOOLEAN          NOT NULL DEFAULT FALSE,
    sample_count        BIGINT           NOT NULL CHECK (sample_count >= 0),
    created_at          TIMESTAMPTZ      NOT NULL DEFAULT NOW(),
    CHECK (window_end >= window_start)
);

CREATE INDEX IF NOT EXISTS idx_drift_snapshots_model_window
    ON bpe_mlops.drift_snapshots (model_id, window_end DESC);

CREATE TABLE IF NOT EXISTS bpe_mlops.drift_feature_events (
    event_id            BIGSERIAL PRIMARY KEY,
    snapshot_id         BIGINT           NOT NULL REFERENCES bpe_mlops.drift_snapshots (snapshot_id) ON DELETE CASCADE,
    feature_name        VARCHAR(128)     NOT NULL,
    psi                 DOUBLE PRECISION NOT NULL CHECK (psi >= 0),
    ks_statistic        DOUBLE PRECISION CHECK (ks_statistic IS NULL OR (ks_statistic >= 0 AND ks_statistic <= 1)),
    mean_shift_z        DOUBLE PRECISION NOT NULL DEFAULT 0,
    missing_rate_delta  DOUBLE PRECISION NOT NULL DEFAULT 0,
    severity            VARCHAR(16)      NOT NULL CHECK (severity IN ('ok', 'warning', 'critical')),
    message             TEXT             NOT NULL DEFAULT '',
    detected_at         TIMESTAMPTZ      NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_drift_feature_events_severity
    ON bpe_mlops.drift_feature_events (severity, detected_at DESC);

CREATE INDEX IF NOT EXISTS idx_drift_feature_events_feature
    ON bpe_mlops.drift_feature_events (feature_name, detected_at DESC);

CREATE TABLE IF NOT EXISTS bpe_mlops.drift_alerts (
    alert_id            BIGSERIAL PRIMARY KEY,
    snapshot_id         BIGINT       NOT NULL REFERENCES bpe_mlops.drift_snapshots (snapshot_id) ON DELETE CASCADE,
    channel             VARCHAR(64)  NOT NULL,
    severity            VARCHAR(16)  NOT NULL CHECK (severity IN ('warning', 'critical')),
    status              VARCHAR(32)  NOT NULL DEFAULT 'open'
                        CHECK (status IN ('open', 'acknowledged', 'resolved', 'suppressed')),
    acknowledged_by     VARCHAR(128),
    acknowledged_at     TIMESTAMPTZ,
    triggered_run_id    BIGINT       REFERENCES bpe_mlops.training_runs (run_id) ON DELETE SET NULL,
    created_at          TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    resolved_at         TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_drift_alerts_open
    ON bpe_mlops.drift_alerts (status, severity, created_at DESC);

CREATE OR REPLACE VIEW bpe_mlops.v_active_critical_drift AS
SELECT
    m.model_name,
    s.snapshot_id,
    s.window_end,
    s.max_psi,
    COUNT(fe.event_id) AS critical_feature_count
FROM bpe_mlops.drift_snapshots s
JOIN bpe_mlops.models m ON m.model_id = s.model_id
JOIN bpe_mlops.drift_feature_events fe ON fe.snapshot_id = s.snapshot_id
WHERE s.overall_status = 'critical'
  AND fe.severity = 'critical'
GROUP BY m.model_name, s.snapshot_id, s.window_end, s.max_psi;

COMMIT;
