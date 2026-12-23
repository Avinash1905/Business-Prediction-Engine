import React, { useMemo, useState } from "react";
import type { ScenarioRequest, ScenarioSummary } from "../types";

export interface ScenarioSimulatorProps {
  initialBaseRevenue?: number;
  summary?: ScenarioSummary | null;
  onSimulate?: (request: ScenarioRequest) => void;
  loading?: boolean;
}

function estimateScenario(req: ScenarioRequest): ScenarioSummary {
  const netMean = req.growth_mean - req.churn_rate;
  const mu = req.periods * netMean;
  const sigma = Math.sqrt(req.periods) * req.growth_std;
  const mean = req.base_revenue * Math.exp(mu + 0.5 * sigma * sigma);
  const p50 = req.base_revenue * Math.exp(mu);
  const p10 = req.base_revenue * Math.exp(mu - 1.2816 * sigma);
  const p90 = req.base_revenue * Math.exp(mu + 1.2816 * sigma);
  return {
    p10: Number(p10.toFixed(2)),
    p50: Number(p50.toFixed(2)),
    p90: Number(p90.toFixed(2)),
    mean: Number(mean.toFixed(2)),
    periods: req.periods,
    simulations: req.simulations,
  };
}

export const ScenarioSimulator: React.FC<ScenarioSimulatorProps> = ({
  initialBaseRevenue = 100000,
  summary,
  onSimulate,
  loading = false,
}) => {
  const [baseRevenue, setBaseRevenue] = useState<number>(initialBaseRevenue);
  const [growthMean, setGrowthMean] = useState<number>(0.05);
  const [growthStd, setGrowthStd] = useState<number>(0.02);
  const [churnRate, setChurnRate] = useState<number>(0.03);
  const [periods, setPeriods] = useState<number>(12);

  const request: ScenarioRequest = useMemo(
    () => ({
      base_revenue: baseRevenue,
      growth_mean: growthMean,
      growth_std: growthStd,
      churn_rate: churnRate,
      periods,
      simulations: 500,
    }),
    [baseRevenue, growthMean, growthStd, churnRate, periods],
  );

  const result = summary ?? estimateScenario(request);

  return (
    <section
      aria-label="Scenario Simulator"
      style={{
        border: "1px solid #e2e8f0",
        borderRadius: 10,
        padding: 16,
        backgroundColor: "#ffffff",
      }}
    >
      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 12 }}>
        <h2 style={{ fontSize: 18, fontWeight: 600, margin: 0 }}>
          What-If Scenario Simulator
        </h2>
        <button
          type="button"
          disabled={loading}
          onClick={() => onSimulate?.(request)}
          style={{
            padding: "6px 12px",
            borderRadius: 6,
            border: "none",
            backgroundColor: "#1d4ed8",
            color: "#ffffff",
            cursor: loading ? "wait" : "pointer",
          }}
        >
          {loading ? "Simulating..." : "Run Simulation"}
        </button>
      </div>

      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(160px, 1fr))",
          gap: 12,
          marginBottom: 16,
        }}
      >
        <label style={{ fontSize: 12, color: "#475569" }}>
          Base Revenue ($)
          <input
            type="number"
            min={1000}
            step={5000}
            value={baseRevenue}
            onChange={(e) => setBaseRevenue(Number(e.target.value))}
            style={{ width: "100%", marginTop: 4, padding: 6 }}
          />
        </label>
        <label style={{ fontSize: 12, color: "#475569" }}>
          Monthly Growth ({(growthMean * 100).toFixed(1)}%)
          <input
            type="range"
            min={-0.05}
            max={0.2}
            step={0.005}
            value={growthMean}
            onChange={(e) => setGrowthMean(Number(e.target.value))}
            style={{ width: "100%", marginTop: 8 }}
          />
        </label>
        <label style={{ fontSize: 12, color: "#475569" }}>
          Volatility ({(growthStd * 100).toFixed(1)}%)
          <input
            type="range"
            min={0}
            max={0.1}
            step={0.005}
            value={growthStd}
            onChange={(e) => setGrowthStd(Number(e.target.value))}
            style={{ width: "100%", marginTop: 8 }}
          />
        </label>
        <label style={{ fontSize: 12, color: "#475569" }}>
          Churn Rate ({(churnRate * 100).toFixed(1)}%)
          <input
            type="range"
            min={0}
            max={0.15}
            step={0.005}
            value={churnRate}
            onChange={(e) => setChurnRate(Number(e.target.value))}
            style={{ width: "100%", marginTop: 8 }}
          />
        </label>
        <label style={{ fontSize: 12, color: "#475569" }}>
          Months ({periods})
          <input
            type="range"
            min={3}
            max={36}
            step={1}
            value={periods}
            onChange={(e) => setPeriods(Number(e.target.value))}
            style={{ width: "100%", marginTop: 8 }}
          />
        </label>
      </div>

      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(4, minmax(120px, 1fr))",
          gap: 10,
        }}
      >
        {[
          { label: "P10 (Downside)", value: result.p10 },
          { label: "P50 (Median)", value: result.p50 },
          { label: "P90 (Upside)", value: result.p90 },
          { label: "Expected Mean", value: result.mean },
        ].map((item) => (
          <div
            key={item.label}
            style={{
              padding: 12,
              borderRadius: 8,
              backgroundColor: "#f8fafc",
              border: "1px solid #e2e8f0",
            }}
          >
            <div style={{ fontSize: 11, color: "#64748b" }}>{item.label}</div>
            <div style={{ fontSize: 18, fontWeight: 700, color: "#0f172a" }}>
              ${item.value.toLocaleString(undefined, { maximumFractionDigits: 0 })}
            </div>
          </div>
        ))}
      </div>
    </section>
  );
};

export default ScenarioSimulator;
