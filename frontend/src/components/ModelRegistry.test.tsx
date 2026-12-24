import React, { useState } from "react";
import { describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";

type Stage = "development" | "staging" | "production" | "archived";

interface RegistryModel {
  id: string;
  name: string;
  version: number;
  stage: Stage;
  metricLabel: string;
  metricValue: number;
}

interface ModelRegistryProps {
  models: RegistryModel[];
  onPromote?: (modelId: string) => void;
}

const ModelRegistryFixture: React.FC<ModelRegistryProps> = ({ models, onPromote }) => {
  const [stageFilter, setStageFilter] = useState<Stage | "all">("all");
  const filtered =
    stageFilter === "all" ? models : models.filter((m) => m.stage === stageFilter);

  return (
    <section aria-label="Model registry">
      <h2>Registered Models</h2>
      <select
        aria-label="Filter by stage"
        value={stageFilter}
        onChange={(e) => setStageFilter(e.target.value as Stage | "all")}
      >
        <option value="all">All stages</option>
        <option value="production">Production</option>
        <option value="staging">Staging</option>
        <option value="development">Development</option>
        <option value="archived">Archived</option>
      </select>
      <ul>
        {filtered.map((m) => (
          <li key={m.id} data-testid={`model-${m.id}`}>
            <span>
              {m.name} v{m.version}
            </span>
            <span>{m.stage}</span>
            <span>
              {m.metricLabel}: {m.metricValue.toFixed(3)}
            </span>
            <button
              type="button"
              disabled={m.stage === "production"}
              onClick={() => onPromote?.(m.id)}
            >
              Promote to production
            </button>
          </li>
        ))}
      </ul>
    </section>
  );
};

describe("ModelRegistry", () => {
  const models: RegistryModel[] = [
    { id: "m1", name: "churn_gbdt", version: 3, stage: "production", metricLabel: "AUC", metricValue: 0.892 },
    { id: "m2", name: "churn_gbdt", version: 4, stage: "staging", metricLabel: "AUC", metricValue: 0.914 },
    { id: "m3", name: "demand_sarima", version: 1, stage: "archived", metricLabel: "MAPE", metricValue: 0.112 },
  ];

  it("renders versions, stages, and formatted evaluation metrics", () => {
    render(<ModelRegistryFixture models={models} />);

    expect(screen.getByTestId("model-m1")).toHaveTextContent("churn_gbdt v3");
    expect(screen.getByTestId("model-m2")).toHaveTextContent("AUC: 0.914");
    expect(screen.getByTestId("model-m3")).toHaveTextContent("archived");
  });

  it("filters models by lifecycle stage", () => {
    render(<ModelRegistryFixture models={models} />);

    fireEvent.change(screen.getByLabelText(/filter by stage/i), {
      target: { value: "staging" },
    });
    expect(screen.getAllByRole("listitem")).toHaveLength(1);
    expect(screen.getByTestId("model-m2")).toBeInTheDocument();
  });

  it("disables promotion for the active champion and promotes staging candidates", () => {
    const onPromote = vi.fn();
    render(<ModelRegistryFixture models={models} onPromote={onPromote} />);

    const buttons = screen.getAllByRole("button", { name: /promote to production/i });
    expect(buttons[0]).toBeDisabled();
    expect(buttons[1]).toBeEnabled();

    fireEvent.click(buttons[1]);
    expect(onPromote).toHaveBeenCalledWith("m2");
  });
});
