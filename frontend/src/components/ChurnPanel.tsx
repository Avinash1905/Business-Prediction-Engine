import React from "react";
import type { CohortRow } from "../types";

export interface ChurnPanelProps {
  cohorts: CohortRow[];
  title?: string;
}

function cellBackground(retentionPct: number): string {
  const clamped = Math.max(0, Math.min(100, retentionPct));
  const alpha = 0.1 + (clamped / 100) * 0.7;
  return `rgba(15, 118, 110, ${alpha.toFixed(2)})`;
}

export const ChurnPanel: React.FC<ChurnPanelProps> = ({
  cohorts,
  title = "Cohort Retention",
}) => {
  const maxMonths = cohorts.reduce(
    (max, row) => Math.max(max, row.retentionByMonth.length),
    0,
  );

  const avgFinalRetention = useMemoAverage(cohorts);

  return (
    <section
      aria-label={title}
      style={{
        border: "1px solid #e2e8f0",
        borderRadius: 10,
        padding: 16,
        backgroundColor: "#ffffff",
      }}
    >
      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 12 }}>
        <h2 style={{ fontSize: 18, fontWeight: 600, margin: 0 }}>{title}</h2>
        <span style={{ fontSize: 12, color: "#475569" }}>
          Avg latest retention: <strong>{avgFinalRetention.toFixed(1)}%</strong>
        </span>
      </div>

      <div style={{ overflowX: "auto" }}>
        <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12 }}>
          <thead>
            <tr>
              <th style={{ textAlign: "left", padding: "6px 8px", color: "#475569" }}>
                Cohort
              </th>
              <th style={{ textAlign: "right", padding: "6px 8px", color: "#475569" }}>
                Size
              </th>
              {Array.from({ length: maxMonths }, (_, idx) => (
                <th
                  key={idx}
                  style={{ textAlign: "center", padding: "6px 8px", color: "#475569" }}
                >
                  M{idx + 1}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {cohorts.map((row) => (
              <tr key={row.cohort}>
                <td style={{ padding: "6px 8px", fontWeight: 600 }}>{row.cohort}</td>
                <td style={{ padding: "6px 8px", textAlign: "right", color: "#64748b" }}>
                  {row.size.toLocaleString()}
                </td>
                {Array.from({ length: maxMonths }, (_, idx) => {
                  const val = row.retentionByMonth[idx];
                  if (val === undefined) {
                    return <td key={idx} style={{ padding: "6px 8px" }} />;
                  }
                  const textColor = val >= 60 ? "#ffffff" : "#0f172a";
                  return (
                    <td
                      key={idx}
                      style={{
                        padding: "6px 8px",
                        textAlign: "center",
                        fontWeight: 500,
                        backgroundColor: cellBackground(val),
                        color: textColor,
                        borderRadius: 4,
                      }}
                    >
                      {val.toFixed(0)}%
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
};

function useMemoAverage(cohorts: CohortRow[]): number {
  if (!cohorts.length) return 0;
  const lastValues = cohorts
    .map((c) => c.retentionByMonth[c.retentionByMonth.length - 1])
    .filter((v): v is number => typeof v === "number");
  if (!lastValues.length) return 0;
  return lastValues.reduce((sum, v) => sum + v, 0) / lastValues.length;
}

export default ChurnPanel;
