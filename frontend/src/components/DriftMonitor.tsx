import React from "react";
import type { DriftResponse, DriftSeverity } from "../types";

export interface DriftMonitorProps {
  reports: DriftResponse[];
  psiThreshold?: number;
}

const badgeStyle: Record<DriftSeverity, { bg: string; color: string; label: string }> = {
  none: { bg: "#dcfce7", color: "#166534", label: "Stable" },
  moderate: { bg: "#fef3c7", color: "#92400e", label: "Moderate" },
  high: { bg: "#fee2e2", color: "#991b1b", label: "Drifted" },
};

export const DriftMonitor: React.FC<DriftMonitorProps> = ({
  reports,
  psiThreshold = 0.2,
}) => {
  const driftedCount = reports.filter((r) => r.drifted).length;

  return (
    <section
      aria-label="Drift Monitor"
      style={{
        border: "1px solid #e2e8f0",
        borderRadius: 10,
        padding: 16,
        backgroundColor: "#ffffff",
      }}
    >
      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 12 }}>
        <h2 style={{ fontSize: 18, fontWeight: 600, margin: 0 }}>Feature Drift Monitor</h2>
        <span style={{ fontSize: 12, color: driftedCount > 0 ? "#b91c1c" : "#15803d" }}>
          {driftedCount} / {reports.length} features above PSI {psiThreshold.toFixed(2)}
        </span>
      </div>

      <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 13 }}>
        <thead>
          <tr style={{ textAlign: "left", borderBottom: "1px solid #e2e8f0" }}>
            <th style={{ padding: "8px 6px" }}>Feature</th>
            <th style={{ padding: "8px 6px" }}>PSI</th>
            <th style={{ padding: "8px 6px" }}>KS Stat</th>
            <th style={{ padding: "8px 6px" }}>Mean Shift</th>
            <th style={{ padding: "8px 6px" }}>Status</th>
          </tr>
        </thead>
        <tbody>
          {reports.map((report) => {
            const badge = badgeStyle[report.severity];
            return (
              <tr key={report.feature_name} style={{ borderBottom: "1px solid #f1f5f9" }}>
                <td style={{ padding: "8px 6px", fontWeight: 600 }}>
                  {report.feature_name}
                </td>
                <td style={{ padding: "8px 6px" }}>{report.psi.toFixed(4)}</td>
                <td style={{ padding: "8px 6px" }}>{report.ks_statistic.toFixed(4)}</td>
                <td style={{ padding: "8px 6px" }}>
                  {report.mean_shift >= 0 ? "+" : ""}
                  {report.mean_shift.toFixed(3)}
                </td>
                <td style={{ padding: "8px 6px" }}>
                  <span
                    style={{
                      display: "inline-block",
                      padding: "2px 8px",
                      borderRadius: 999,
                      fontSize: 11,
                      fontWeight: 600,
                      backgroundColor: badge.bg,
                      color: badge.color,
                    }}
                  >
                    {badge.label}
                  </span>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </section>
  );
};

export default DriftMonitor;
