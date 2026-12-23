import React, { useState } from "react";
import { defaultClient } from "./api";
import { ChurnPanel } from "./components/ChurnPanel";
import { DriftMonitor } from "./components/DriftMonitor";
import { ForecastView } from "./components/ForecastView";
import { KpiOverview } from "./components/KpiOverview";
import { ModelRegistry } from "./components/ModelRegistry";
import { ScenarioSimulator } from "./components/ScenarioSimulator";
import type {
  CohortRow,
  DriftResponse,
  ForecastMethod,
  ForecastResponse,
  KpiMetric,
  ModelRecord,
  ModelStage,
  ScenarioRequest,
  ScenarioSummary,
} from "./types";

type ActiveTab = "overview" | "forecast" | "growth" | "mlops";

const SAMPLE_HISTORY = [102, 108, 105, 114, 121, 119, 127, 134, 138, 142, 149, 155];

const SAMPLE_KPIS: KpiMetric[] = [
  { id: "mrr", label: "Monthly Recurring Revenue", value: "$155,000", deltaPct: 8.4, trend: "up" },
  { id: "churn", label: "Logo Churn Rate", value: "2.8%", deltaPct: -0.4, trend: "down", hint: "Lower is better" },
  { id: "ltv", label: "Customer LTV", value: "$4,820", deltaPct: 5.2, trend: "up" },
  { id: "drift", label: "Drifted Features", value: "1 / 6", deltaPct: 0.0, trend: "flat" },
];

const SAMPLE_COHORTS: CohortRow[] = [
  { cohort: "2026-01", size: 420, retentionByMonth: [100, 88, 81, 76, 73] },
  { cohort: "2026-02", size: 465, retentionByMonth: [100, 90, 84, 79] },
  { cohort: "2026-03", size: 510, retentionByMonth: [100, 91, 86] },
];

const SAMPLE_DRIFT: DriftResponse[] = [
  { feature_name: "order_value", psi: 0.0412, ks_statistic: 0.062, mean_shift: 1.24, drifted: false, severity: "none" },
  { feature_name: "session_duration", psi: 0.2435, ks_statistic: 0.194, mean_shift: -14.8, drifted: true, severity: "high" },
];

const INITIAL_MODELS: ModelRecord[] = [
  {
    name: "revenue-ets",
    version: "1.2.0",
    stage: "production",
    framework: "bpe",
    metrics: { mape: 0.062, rmse: 4.18 },
    tags: { owner: "analytics" },
    created_at: "2026-03-10T12:00:00Z",
  },
  {
    name: "churn-logreg",
    version: "2.0.1",
    stage: "staging",
    framework: "bpe",
    metrics: { roc_auc: 0.874, brier: 0.118 },
    tags: { owner: "growth" },
    created_at: "2026-03-18T09:30:00Z",
  },
];

export const App: React.FC = () => {
  const [tab, setTab] = useState<ActiveTab>("overview");
  const [forecast, setForecast] = useState<ForecastResponse | null>(null);
  const [scenario, setScenario] = useState<ScenarioSummary | null>(null);
  const [models, setModels] = useState<ModelRecord[]>(INITIAL_MODELS);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const handleForecast = async (method: ForecastMethod, horizon: number) => {
    setLoading(true);
    setError(null);
    try {
      const res = await defaultClient.forecast({
        series: SAMPLE_HISTORY,
        method,
        horizon,
      });
      setForecast(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Forecast request failed");
    } finally {
      setLoading(false);
    }
  };

  const handleSimulate = async (payload: ScenarioRequest) => {
    setLoading(true);
    setError(null);
    try {
      const res = await defaultClient.simulateScenario(payload);
      setScenario(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Scenario request failed");
    } finally {
      setLoading(false);
    }
  };

  const handlePromote = (name: string, version: string, stage: ModelStage) => {
    setModels((prev) =>
      prev.map((m) => {
        if (m.name !== name) return m;
        if (m.version === version) return { ...m, stage };
        if (stage === "production" && m.stage === "production") {
          return { ...m, stage: "archived" };
        }
        return m;
      }),
    );
  };

  return (
    <div style={{ fontFamily: "system-ui, sans-serif", maxWidth: 1120, margin: "0 auto", padding: 24 }}>
      <header style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 20 }}>
        <div>
          <h1 style={{ fontSize: 24, margin: 0, color: "#0f172a" }}>Business Prediction Engine</h1>
          <p style={{ margin: "4px 0 0", fontSize: 13, color: "#64748b" }}>
            Forecasting, cohort analytics, scenario simulation, and MLOps monitoring
          </p>
        </div>
        <nav aria-label="Main views" style={{ display: "flex", gap: 8 }}>
          {(["overview", "forecast", "growth", "mlops"] as ActiveTab[]).map((id) => (
            <button
              key={id}
              type="button"
              onClick={() => setTab(id)}
              style={{
                padding: "6px 12px",
                borderRadius: 6,
                border: "1px solid #cbd5e1",
                backgroundColor: tab === id ? "#0f172a" : "#ffffff",
                color: tab === id ? "#ffffff" : "#0f172a",
                textTransform: "capitalize",
                cursor: "pointer",
              }}
            >
              {id}
            </button>
          ))}
        </nav>
      </header>

      {error ? (
        <div
          role="alert"
          style={{
            marginBottom: 16,
            padding: "10px 14px",
            borderRadius: 8,
            backgroundColor: "#fef2f2",
            color: "#991b1b",
            fontSize: 13,
          }}
        >
          API unreachable (showing local estimates): {error}
        </div>
      ) : null}

      <main style={{ display: "grid", gap: 20 }}>
        {tab === "overview" || tab === "forecast" ? (
          <>
            <KpiOverview metrics={SAMPLE_KPIS} />
            <ForecastView
              history={SAMPLE_HISTORY}
              forecast={forecast}
              onRunForecast={handleForecast}
              loading={loading}
            />
          </>
        ) : null}

        {tab === "overview" || tab === "growth" ? (
          <>
            <ChurnPanel cohorts={SAMPLE_COHORTS} />
            <ScenarioSimulator
              summary={scenario}
              onSimulate={handleSimulate}
              loading={loading}
            />
          </>
        ) : null}

        {tab === "overview" || tab === "mlops" ? (
          <>
            <DriftMonitor reports={SAMPLE_DRIFT} />
            <ModelRegistry models={models} onPromote={handlePromote} />
          </>
        ) : null}
      </main>
    </div>
  );
};

export default App;
