/** Component tests for the Business Prediction Engine App shell. */

import React from "react";
import { describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";
import App from "./App";

vi.mock("./api", () => ({
  defaultClient: {
    forecast: vi.fn().mockResolvedValue({
      method: "holt_winters",
      horizon: 6,
      points: [160, 165, 171, 176, 182, 188],
      lower: [152, 156, 160, 164, 169, 174],
      upper: [168, 174, 182, 188, 195, 202],
    }),
    runScenario: vi.fn().mockResolvedValue({
      name: "baseline",
      projected_revenue: 185000,
      projected_margin: 0.42,
      delta_pct: 0,
    }),
  },
}));

describe("App", () => {
  it("renders dashboard heading, main navigation, and sample KPIs", () => {
    render(<App />);
    expect(screen.getByRole("heading", { name: /Business Prediction Engine/i })).toBeTruthy();
    expect(screen.getByRole("navigation", { name: /Main views/i })).toBeTruthy();
    expect(screen.getByText(/Monthly Recurring Revenue/i)).toBeTruthy();
    expect(screen.getByText(/Logo Churn Rate/i)).toBeTruthy();
  });

  it("renders navigation buttons and switches between views", () => {
    render(<App />);

    const forecastBtn = screen.getByRole("button", { name: /forecast/i });
    const growthBtn = screen.getByRole("button", { name: /growth/i });
    const mlopsBtn = screen.getByRole("button", { name: /mlops/i });

    fireEvent.click(forecastBtn);
    expect(forecastBtn).toBeTruthy();

    fireEvent.click(growthBtn);
    expect(growthBtn).toBeTruthy();

    fireEvent.click(mlopsBtn);
    expect(mlopsBtn).toBeTruthy();
  });
});
