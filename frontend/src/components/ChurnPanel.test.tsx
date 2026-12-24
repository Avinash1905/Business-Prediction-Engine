import React, { useMemo, useState } from "react";
import { describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";

interface ChurnAccount {
  id: string;
  name: string;
  mrr: number;
  churnRisk: number;
  segment: "Enterprise" | "Mid-Market" | "SMB";
}

interface ChurnPanelProps {
  accounts: ChurnAccount[];
  onFlagOutreach?: (accountId: string) => void;
}

const ChurnPanelFixture: React.FC<ChurnPanelProps> = ({ accounts, onFlagOutreach }) => {
  const [threshold, setThreshold] = useState(0.5);

  const atRisk = useMemo(
    () =>
      accounts
        .filter((acc) => acc.churnRisk >= threshold)
        .sort((a, b) => b.churnRisk - a.churnRisk),
    [accounts, threshold],
  );

  const revenueAtRisk = useMemo(
    () => atRisk.reduce((sum, acc) => sum + acc.mrr * acc.churnRisk, 0),
    [atRisk],
  );

  return (
    <section aria-label="Churn risk panel">
      <h2>Churn Risk Overview</h2>
      <label htmlFor="risk-threshold">Risk threshold: {Math.round(threshold * 100)}%</label>
      <input
        id="risk-threshold"
        type="range"
        min={0}
        max={1}
        step={0.05}
        value={threshold}
        onChange={(e) => setThreshold(Number(e.target.value))}
      />
      <p data-testid="at-risk-count">{atRisk.length} accounts at risk</p>
      <p data-testid="revenue-at-risk">${revenueAtRisk.toFixed(0)} weighted MRR</p>
      {atRisk.length === 0 ? (
        <p role="status">No accounts exceed the current risk threshold.</p>
      ) : (
        <ul>
          {atRisk.map((acc) => (
            <li key={acc.id} data-testid={`account-${acc.id}`}>
              <span>{acc.name}</span>
              <span>{acc.segment}</span>
              <span>{Math.round(acc.churnRisk * 100)}%</span>
              <button type="button" onClick={() => onFlagOutreach?.(acc.id)}>
                Flag outreach
              </button>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
};

const sampleAccounts: ChurnAccount[] = [
  { id: "a1", name: "Acme Corp", mrr: 5000, churnRisk: 0.8, segment: "Enterprise" },
  { id: "a2", name: "Beacon Labs", mrr: 1200, churnRisk: 0.55, segment: "Mid-Market" },
  { id: "a3", name: "Cloud Nine", mrr: 400, churnRisk: 0.2, segment: "SMB" },
];

describe("ChurnPanel", () => {
  it("renders high-risk accounts sorted by probability descending", () => {
    render(<ChurnPanelFixture accounts={sampleAccounts} />);

    expect(screen.getByRole("region", { name: /churn risk panel/i })).toBeInTheDocument();
    expect(screen.getByTestId("at-risk-count")).toHaveTextContent("2 accounts at risk");
    expect(screen.getByTestId("revenue-at-risk")).toHaveTextContent("$4660 weighted MRR");

    const items = screen.getAllByRole("listitem");
    expect(items[0]).toHaveTextContent("Acme Corp");
    expect(items[1]).toHaveTextContent("Beacon Labs");
    expect(screen.queryByText("Cloud Nine")).not.toBeInTheDocument();
  });

  it("updates filtered accounts when the risk threshold slider changes", () => {
    render(<ChurnPanelFixture accounts={sampleAccounts} />);
    const slider = screen.getByLabelText(/risk threshold/i);

    fireEvent.change(slider, { target: { value: "0.75" } });
    expect(screen.getByTestId("at-risk-count")).toHaveTextContent("1 accounts at risk");
    expect(screen.queryByText("Beacon Labs")).not.toBeInTheDocument();

    fireEvent.change(slider, { target: { value: "0.95" } });
    expect(screen.getByRole("status")).toHaveTextContent(/no accounts exceed/i);
  });

  it("triggers outreach callback with the selected account identifier", () => {
    const onFlagOutreach = vi.fn();
    render(<ChurnPanelFixture accounts={sampleAccounts} onFlagOutreach={onFlagOutreach} />);

    const buttons = screen.getAllByRole("button", { name: /flag outreach/i });
    fireEvent.click(buttons[0]);
    expect(onFlagOutreach).toHaveBeenCalledTimes(1);
    expect(onFlagOutreach).toHaveBeenCalledWith("a1");
  });
});
