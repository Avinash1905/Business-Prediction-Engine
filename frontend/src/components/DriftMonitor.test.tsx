import React, { useState } from "react";
import { describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";

interface FeatureDriftMetric {
  feature: string;
  psi: number;
  ks: number;
}

interface DriftMonitorProps {
  metrics: FeatureDriftMetric[];
  onTriggerRetrain?: () => void;
}

function severityOf(psi: number): "stable" | "moderate" | "critical" {
  if (psi < 0.1) return "stable";
  if (psi < 0.25) return "moderate";
  return "critical";
}

const DriftMonitorFixture: React.FC<DriftMonitorProps> = ({ metrics, onTriggerRetrain }) => {
  const [onlyAlerts, setOnlyAlerts] = useState(false);

  const visible = onlyAlerts ? metrics.filter((m) => severityOf(m.psi) !== "stable") : metrics;
  const hasCritical = metrics.some((m) => severityOf(m.psi) === "critical");

  return (
    <section aria-label="Drift monitor">
      <h2>Feature Drift Monitor</h2>
      {hasCritical && (
        <div role="alert">Critical distribution shift detected. Retraining recommended.</div>
      )}
      <label>
        <input
          type="checkbox"
          checked={onlyAlerts}
          onChange={(e) => setOnlyAlerts(e.target.checked)}
        />
        Show alerts only
      </label>
      <button type="button" onClick={onTriggerRetrain} disabled={!hasCritical}>
        Schedule retrain
      </button>
      <table>
        <thead>
          <tr>
            <th>Feature</th>
            <th>PSI</th>
            <th>KS</th>
            <th>Status</th>
          </tr>
        </thead>
        <tbody>
          {visible.map((m) => (
            <tr key={m.feature}>
              <td>{m.feature}</td>
              <td>{m.psi.toFixed(2)}</td>
              <td>{m.ks.toFixed(2)}</td>
              <td>{severityOf(m.psi)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
};

describe("DriftMonitor", () => {
  const driftData: FeatureDriftMetric[] = [
    { feature: "avg_order_value", psi: 0.04, ks: 0.05 },
    { feature: "sessions_30d", psi: 0.17, ks: 0.14 },
    { feature: "days_since_login", psi: 0.34, ks: 0.29 },
  ];

  it("displays severity classifications and critical alert banner", () => {
    render(<DriftMonitorFixture metrics={driftData} />);

    expect(screen.getByRole("alert")).toHaveTextContent(/critical distribution shift/i);
    expect(screen.getByText("stable")).toBeInTheDocument();
    expect(screen.getByText("moderate")).toBeInTheDocument();
    expect(screen.getByText("critical")).toBeInTheDocument();
  });

  it("filters out stable features when alerts-only toggle is enabled", () => {
    render(<DriftMonitorFixture metrics={driftData} />);
    fireEvent.click(screen.getByLabelText(/show alerts only/i));

    expect(screen.queryByText("avg_order_value")).not.toBeInTheDocument();
    expect(screen.getByText("sessions_30d")).toBeInTheDocument();
    expect(screen.getByText("days_since_login")).toBeInTheDocument();
  });

  it("enables retrain button only when critical drift is present", () => {
    const onRetrain = vi.fn();
    const { rerender } = render(
      <DriftMonitorFixture metrics={[driftData[0], driftData[1]]} onTriggerRetrain={onRetrain} />,
    );

    const button = screen.getByRole("button", { name: /schedule retrain/i });
    expect(button).toBeDisabled();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();

    rerender(<DriftMonitorFixture metrics={driftData} onTriggerRetrain={onRetrain} />);
    expect(button).toBeEnabled();
    fireEvent.click(button);
    expect(onRetrain).toHaveBeenCalledTimes(1);
  });
});
