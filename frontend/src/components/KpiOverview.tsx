import React from "react";
import type { KpiMetric } from "../types";

export interface KpiOverviewProps {
  metrics: KpiMetric[];
  title?: string;
}

const trendColors: Record<KpiMetric["trend"], string> = {
  up: "#0f766e",
  down: "#b91c1c",
  flat: "#475569",
};

const trendArrows: Record<KpiMetric["trend"], string> = {
  up: "▲",
  down: "▼",
  flat: "■",
};

export const KpiOverview: React.FC<KpiOverviewProps> = ({
  metrics,
  title = "Business KPIs",
}) => {
  return (
    <section aria-label={title} style={{ marginBottom: 24 }}>
      <h2 style={{ fontSize: 18, fontWeight: 600, marginBottom: 12 }}>{title}</h2>
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(180px, 1fr))",
          gap: 12,
        }}
      >
        {metrics.map((metric) => {
          const sign = metric.deltaPct > 0 ? "+" : "";
          return (
            <article
              key={metric.id}
              style={{
                border: "1px solid #e2e8f0",
                borderRadius: 10,
                padding: 16,
                backgroundColor: "#ffffff",
                boxShadow: "0 1px 2px rgba(15, 23, 42, 0.04)",
              }}
            >
              <div style={{ fontSize: 12, color: "#64748b", marginBottom: 6 }}>
                {metric.label}
              </div>
              <div style={{ fontSize: 24, fontWeight: 700, color: "#0f172a" }}>
                {metric.value}
              </div>
              <div
                style={{
                  marginTop: 8,
                  fontSize: 12,
                  fontWeight: 600,
                  color: trendColors[metric.trend],
                }}
              >
                {trendArrows[metric.trend]} {sign}
                {metric.deltaPct.toFixed(1)}%
              </div>
              {metric.hint ? (
                <div style={{ marginTop: 4, fontSize: 11, color: "#94a3b8" }}>
                  {metric.hint}
                </div>
              ) : null}
            </article>
          );
        })}
      </div>
    </section>
  );
};

export default KpiOverview;
