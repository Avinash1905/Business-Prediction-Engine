import React, { useMemo, useState } from "react";
import { describe, expect, it } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";

interface ScenarioSimulatorProps {
  baseMrr: number;
  baseChurnRate: number;
  months?: number;
}

const ScenarioSimulatorFixture: React.FC<ScenarioSimulatorProps> = ({
  baseMrr,
  baseChurnRate,
  months = 12,
}) => {
  const [churnDeltaPct, setChurnDeltaPct] = useState(0);
  const [priceLiftPct, setPriceLiftPct] = useState(0);

  const projection = useMemo(() => {
    const adjustedChurn = Math.max(0, Math.min(0.95, baseChurnRate + churnDeltaPct / 100));
    const adjustedMrr = baseMrr * (1 + priceLiftPct / 100);
    const endingMrr = adjustedMrr * Math.pow(1 - adjustedChurn, months);
    const baselineEnd = baseMrr * Math.pow(1 - baseChurnRate, months);
    return {
      adjustedChurn,
      endingMrr,
      deltaMrr: endingMrr - baselineEnd,
    };
  }, [baseMrr, baseChurnRate, churnDeltaPct, priceLiftPct, months]);

  return (
    <section aria-label="Scenario simulator">
      <h2>What-If Revenue Simulator</h2>
      <label htmlFor="churn-delta">Churn delta (% pts)</label>
      <input
        id="churn-delta"
        type="number"
        value={churnDeltaPct}
        onChange={(e) => setChurnDeltaPct(Number(e.target.value))}
      />
      <label htmlFor="price-lift">Price lift (%)</label>
      <input
        id="price-lift"
        type="number"
        value={priceLiftPct}
        onChange={(e) => setPriceLiftPct(Number(e.target.value))}
      />
      <button
        type="button"
        onClick={() => {
          setChurnDeltaPct(0);
          setPriceLiftPct(0);
        }}
      >
        Reset
      </button>
      <p data-testid="ending-mrr">Ending MRR: ${projection.endingMrr.toFixed(0)}</p>
      <p data-testid="delta-mrr">Delta vs baseline: ${projection.deltaMrr.toFixed(0)}</p>
    </section>
  );
};

describe("ScenarioSimulator", () => {
  it("starts with zero delta versus baseline projection", () => {
    render(<ScenarioSimulatorFixture baseMrr={100000} baseChurnRate={0.05} months={12} />);
    expect(screen.getByTestId("delta-mrr")).toHaveTextContent("$0");
  });

  it("projects higher ending MRR when churn drops and price increases", () => {
    render(<ScenarioSimulatorFixture baseMrr={100000} baseChurnRate={0.05} months={12} />);

    fireEvent.change(screen.getByLabelText(/churn delta/i), { target: { value: "-2" } });
    fireEvent.change(screen.getByLabelText(/price lift/i), { target: { value: "10" } });

    const deltaText = screen.getByTestId("delta-mrr").textContent ?? "";
    const deltaVal = Number(deltaText.replace(/[^0-9.-]/g, ""));
    expect(deltaVal).toBeGreaterThan(20000);
  });

  it("restores baseline values when Reset is clicked", () => {
    render(<ScenarioSimulatorFixture baseMrr={100000} baseChurnRate={0.05} months={12} />);

    fireEvent.change(screen.getByLabelText(/price lift/i), { target: { value: "15" } });
    expect(screen.getByTestId("delta-mrr")).not.toHaveTextContent("$0");

    fireEvent.click(screen.getByRole("button", { name: /reset/i }));
    expect(screen.getByTestId("delta-mrr")).toHaveTextContent("$0");
  });
});
