import React, { useMemo, useState } from "react";
import type { ForecastMethod, ForecastPoint, ForecastResponse } from "../types";

export interface ForecastViewProps {
  history: number[];
  forecast?: ForecastResponse | null;
  onRunForecast?: (method: ForecastMethod, horizon: number) => void;
  loading?: boolean;
}

const METHODS: { value: ForecastMethod; label: string }[] = [
  { value: "ets", label: "ETS (Exponential Smoothing)" },
  { value: "holt", label: "Holt Linear Trend" },
  { value: "seasonal_naive", label: "Seasonal Naive" },
  { value: "moving_average", label: "Moving Average" },
  { value: "naive", label: "Naive" },
];

function buildLocalFallback(
  history: number[],
  horizon: number,
  method: ForecastMethod,
): ForecastPoint[] {
  const last = history[history.length - 1] ?? 0;
  const prev = history[history.length - 2] ?? last;
  const slope = method === "holt" ? last - prev : 0;
  const mean = history.length
    ? history.reduce((acc, v) => acc + v, 0) / history.length
    : 0;
  const variance =
    history.length > 1
      ? history.reduce((acc, v) => acc + (v - mean) ** 2, 0) / (history.length - 1)
      : 0;
  const std = Math.sqrt(variance);

  return Array.from({ length: horizon }, (_, idx) => {
    const step = idx + 1;
    const base = method === "moving_average" ? mean : last + slope * step;
    const margin = 1.96 * std * Math.sqrt(step) * 0.25;
    return {
      step,
      point: Number(base.toFixed(2)),
      lower: Number((base - margin).toFixed(2)),
      upper: Number((base + margin).toFixed(2)),
    };
  });
}

export const ForecastView: React.FC<ForecastViewProps> = ({
  history,
  forecast,
  onRunForecast,
  loading = false,
}) => {
  const [method, setMethod] = useState<ForecastMethod>("ets");
  const [horizon, setHorizon] = useState<number>(6);

  const points = useMemo<ForecastPoint[]>(() => {
    if (forecast?.points?.length) {
      return forecast.points;
    }
    return buildLocalFallback(history, horizon, method);
  }, [forecast, history, horizon, method]);

  const chart = useMemo(() => {
    const width = 640;
    const height = 220;
    const pad = 28;
    const totalLen = Math.max(1, history.length + points.length);
    const allVals = [
      ...history,
      ...points.map((p) => p.lower),
      ...points.map((p) => p.upper),
    ];
    const minVal = allVals.length ? Math.min(...allVals) : 0;
    const maxVal = allVals.length ? Math.max(...allVals) : 100;
    const span = Math.max(1, maxVal - minVal);

    const xAt = (idx: number) => pad + (idx / Math.max(1, totalLen - 1)) * (width - pad * 2);
    const yAt = (val: number) => height - pad - ((val - minVal) / span) * (height - pad * 2);

    const histPath = history
      .map((v, i) => `${i === 0 ? "M" : "L"}${xAt(i).toFixed(1)},${yAt(v).toFixed(1)}`)
      .join(" ");

    const fcStart = history.length;
    const fcPath = points
      .map((p, i) => {
        const prefix = i === 0 ? "M" : "L";
        return `${prefix}${xAt(fcStart + i).toFixed(1)},${yAt(p.point).toFixed(1)}`;
      })
      .join(" ");

    const upperPoly = points
      .map((p, i) => `${xAt(fcStart + i).toFixed(1)},${yAt(p.upper).toFixed(1)}`)
      .join(" ");
    const lowerPoly = [...points]
      .reverse()
      .map((p, i) => {
        const origIdx = points.length - 1 - i;
        return `${xAt(fcStart + origIdx).toFixed(1)},${yAt(p.lower).toFixed(1)}`;
      })
      .join(" ");

    return { width, height, histPath, fcPath, band: `${upperPoly} ${lowerPoly}` };
  }, [history, points]);

  return (
    <section
      aria-label="Forecast View"
      style={{
        border: "1px solid #e2e8f0",
        borderRadius: 10,
        padding: 16,
        backgroundColor: "#ffffff",
      }}
    >
      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          gap: 12,
          alignItems: "center",
          justifyContent: "space-between",
          marginBottom: 12,
        }}
      >
        <h2 style={{ fontSize: 18, fontWeight: 600, margin: 0 }}>Revenue Forecast</h2>
        <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
          <select
            aria-label="Forecast method"
            value={method}
            onChange={(e) => setMethod(e.target.value as ForecastMethod)}
            style={{ padding: "6px 8px", borderRadius: 6, border: "1px solid #cbd5e1" }}
          >
            {METHODS.map((item) => (
              <option key={item.value} value={item.value}>
                {item.label}
              </option>
            ))}
          </select>
          <label style={{ fontSize: 13, color: "#475569" }}>
            Horizon: {horizon}
            <input
              type="range"
              min={3}
              max={24}
              value={horizon}
              onChange={(e) => setHorizon(Number(e.target.value))}
              style={{ marginLeft: 8, verticalAlign: "middle" }}
            />
          </label>
          <button
            type="button"
            disabled={loading}
            onClick={() => onRunForecast?.(method, horizon)}
            style={{
              padding: "6px 12px",
              borderRadius: 6,
              border: "none",
              backgroundColor: "#0f766e",
              color: "#ffffff",
              cursor: loading ? "wait" : "pointer",
            }}
          >
            {loading ? "Running..." : "Run Forecast"}
          </button>
        </div>
      </div>

      <svg
        viewBox={`0 0 ${chart.width} ${chart.height}`}
        style={{ width: "100%", height: 220, display: "block" }}
        role="img"
        aria-label="Historical and forecasted series with confidence interval"
      >
        {points.length > 0 ? (
          <polygon points={chart.band} fill="rgba(15, 118, 110, 0.16)" />
        ) : null}
        <path d={chart.histPath} fill="none" stroke="#1e293b" strokeWidth={2} />
        <path
          d={chart.fcPath}
          fill="none"
          stroke="#0f766e"
          strokeWidth={2}
          strokeDasharray="6 4"
        />
      </svg>

      <table style={{ width: "100%", borderCollapse: "collapse", marginTop: 12, fontSize: 13 }}>
        <thead>
          <tr style={{ textAlign: "left", borderBottom: "1px solid #e2e8f0" }}>
            <th style={{ padding: "6px 4px" }}>Step</th>
            <th style={{ padding: "6px 4px" }}>Point</th>
            <th style={{ padding: "6px 4px" }}>Lower</th>
            <th style={{ padding: "6px 4px" }}>Upper</th>
          </tr>
        </thead>
        <tbody>
          {points.slice(0, 6).map((pt) => (
            <tr key={pt.step} style={{ borderBottom: "1px solid #f1f5f9" }}>
              <td style={{ padding: "6px 4px" }}>+{pt.step}</td>
              <td style={{ padding: "6px 4px", fontWeight: 600 }}>{pt.point.toFixed(2)}</td>
              <td style={{ padding: "6px 4px", color: "#64748b" }}>{pt.lower.toFixed(2)}</td>
              <td style={{ padding: "6px 4px", color: "#64748b" }}>{pt.upper.toFixed(2)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
};

export default ForecastView;
