import React from "react";
import type { ModelRecord, ModelStage } from "../types";

export interface ModelRegistryProps {
  models: ModelRecord[];
  onPromote?: (name: string, version: string, stage: ModelStage) => void;
}

const stageColors: Record<ModelStage, string> = {
  development: "#475569",
  staging: "#b45309",
  production: "#0f766e",
  archived: "#94a3b8",
};

export const ModelRegistry: React.FC<ModelRegistryProps> = ({ models, onPromote }) => {
  return (
    <section
      aria-label="Model Registry"
      style={{
        border: "1px solid #e2e8f0",
        borderRadius: 10,
        padding: 16,
        backgroundColor: "#ffffff",
      }}
    >
      <h2 style={{ fontSize: 18, fontWeight: 600, marginTop: 0, marginBottom: 12 }}>
        Model Registry
      </h2>
      <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 13 }}>
        <thead>
          <tr style={{ textAlign: "left", borderBottom: "1px solid #e2e8f0" }}>
            <th style={{ padding: "8px 6px" }}>Model</th>
            <th style={{ padding: "8px 6px" }}>Version</th>
            <th style={{ padding: "8px 6px" }}>Stage</th>
            <th style={{ padding: "8px 6px" }}>Metrics</th>
            <th style={{ padding: "8px 6px" }}>Actions</th>
          </tr>
        </thead>
        <tbody>
          {models.map((model) => {
            const metricSummary = Object.entries(model.metrics)
              .map(([k, v]) => `${k}: ${v.toFixed(3)}`)
              .join(" · ");
            return (
              <tr
                key={`${model.name}:${model.version}`}
                style={{ borderBottom: "1px solid #f1f5f9" }}
              >
                <td style={{ padding: "8px 6px", fontWeight: 600 }}>{model.name}</td>
                <td style={{ padding: "8px 6px" }}>v{model.version}</td>
                <td style={{ padding: "8px 6px" }}>
                  <span
                    style={{
                      color: stageColors[model.stage],
                      fontWeight: 600,
                      textTransform: "uppercase",
                      fontSize: 11,
                    }}
                  >
                    {model.stage}
                  </span>
                </td>
                <td style={{ padding: "8px 6px", color: "#475569" }}>
                  {metricSummary || "—"}
                </td>
                <td style={{ padding: "8px 6px" }}>
                  {model.stage !== "production" && onPromote ? (
                    <button
                      type="button"
                      onClick={() => onPromote(model.name, model.version, "production")}
                      style={{
                        padding: "4px 10px",
                        fontSize: 12,
                        borderRadius: 6,
                        border: "1px solid #0f766e",
                        backgroundColor: "#ffffff",
                        color: "#0f766e",
                        cursor: "pointer",
                      }}
                    >
                      Promote
                    </button>
                  ) : (
                    <span style={{ fontSize: 12, color: "#94a3b8" }}>Active</span>
                  )}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </section>
  );
};

export default ModelRegistry;
