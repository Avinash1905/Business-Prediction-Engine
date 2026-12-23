export type ForecastMethod =
  | "ets"
  | "naive"
  | "seasonal_naive"
  | "moving_average"
  | "holt";

export type ModelStage = "development" | "staging" | "production" | "archived";

export type DriftSeverity = "none" | "moderate" | "high";

export interface HealthResponse {
  status: "ok" | "degraded";
  service: string;
  version: string;
  environment: string;
  uptime_seconds: number;
}

export interface KpiMetric {
  id: string;
  label: string;
  value: string;
  deltaPct: number;
  trend: "up" | "down" | "flat";
  hint?: string;
}

export interface ForecastPoint {
  step: number;
  point: number;
  lower: number;
  upper: number;
}

export interface ForecastRequest {
  series: number[];
  horizon: number;
  method: ForecastMethod;
  alpha?: number;
  beta?: number;
  confidence_level?: number;
  season_length?: number;
}

export interface ForecastResponse {
  method: string;
  horizon: number;
  confidence_level: number;
  points: ForecastPoint[];
  residuals_std: number;
}

export interface ScenarioRequest {
  base_revenue: number;
  growth_mean: number;
  growth_std: number;
  churn_rate: number;
  periods: number;
  simulations: number;
  seed?: number;
}

export interface ScenarioSummary {
  p10: number;
  p50: number;
  p90: number;
  mean: number;
  periods: number;
  simulations: number;
}

export interface CohortRow {
  cohort: string;
  size: number;
  retentionByMonth: number[];
}

export interface DriftRequest {
  feature_name: string;
  reference: number[];
  current: number[];
  bins?: number;
  psi_threshold?: number;
}

export interface DriftResponse {
  feature_name: string;
  psi: number;
  ks_statistic: number;
  mean_shift: number;
  drifted: boolean;
  severity: DriftSeverity;
}

export interface ModelRecord {
  name: string;
  version: string;
  stage: ModelStage;
  framework: string;
  metrics: Record<string, number>;
  tags: Record<string, string>;
  created_at: string;
}

export interface ApiErrorBody {
  error: string;
  message: string;
  request_id?: string;
}
