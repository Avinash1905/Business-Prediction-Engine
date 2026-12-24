import React from "react";
import { describe, expect, it } from "vitest";
import { render, screen } from "@testing-library/react";

interface KpiCardData {
  id: string;
  label: string;
  value: string;
  deltaPct: number;
  positiveIsGood?: boolean;
}

interface KpiOverviewProps {
  items: KpiCardData[];
  loading?: boolean;
}

const KpiOverviewFixture: React.FC<KpiOverviewProps> = ({ items, loading = false }) => {
  if (loading) {
    return (
      <div role="status" aria-busy="true">
        Loading KPI metrics...
      </div>
    );
  }
  if (items.length === 0) {
    return <p role="status">No KPI metrics available.</p>;
  }
  return (
    <section aria-label="KPI overview">
      {items.map((kpi) => {
        const good = kpi.positiveIsGood === false ? kpi.deltaPct <= 0 : kpi.deltaPct >= 0;
        const sign = kpi.deltaPct > 0 ? "+" : "";
        return (
          <article key={kpi.id} data-testid={`kpi-${kpi.id}`}>
            <h3>{kpi.label}</h3>
            <p>{kpi.value}</p>
            <span data-trend={good ? "positive" : "negative"}>
              {sign}
              {kpi.deltaPct.toFixed(1)}%
            </span>
          </article>
        );
      })}
    </section>
  );
};

describe("KpiOverview", () => {
  const sampleKpis: KpiCardData[] = [
    { id: "mrr", label: "MRR", value: "$120,000", deltaPct: 8.4, positiveIsGood: true },
    { id: "churn", label: "Churn Rate", value: "3.2%", deltaPct: -0.6, positiveIsGood: false },
    { id: "nrr", label: "NRR", value: "107%", deltaPct: -1.5, positiveIsGood: true },
  ];

  it("renders all KPI values and semantic trend polarity", () => {
    render(<KpiOverviewFixture items={sampleKpis} />);

    expect(screen.getByTestId("kpi-mrr")).toHaveTextContent("$120,000");
    expect(screen.getByText("+8.4%")).toHaveAttribute("data-trend", "positive");
    expect(screen.getByText("-0.6%")).toHaveAttribute("data-trend", "positive");
    expect(screen.getByText("-1.5%")).toHaveAttribute("data-trend", "negative");
  });

  it("renders accessible loading state while metrics are pending", () => {
    render(<KpiOverviewFixture items={[]} loading />);
    const status = screen.getByRole("status");
    expect(status).toHaveAttribute("aria-busy", "true");
    expect(status).toHaveTextContent(/loading kpi metrics/i);
  });

  it("renders empty state when no KPIs are supplied", () => {
    render(<KpiOverviewFixture items={[]} />);
    expect(screen.getByRole("status")).toHaveTextContent(/no kpi metrics available/i);
  });
});
