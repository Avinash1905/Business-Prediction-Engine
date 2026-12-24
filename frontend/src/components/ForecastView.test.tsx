import React, { useState } from "react";
import { describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";

interface ForecastPoint {
  date: string;
  yhat: number;
  lower: number;
  upper: number;
}

interface ForecastViewProps {
  modelName: string;
  points: ForecastPoint[];
  onHorizonChange?: (horizon: number) => void;
}

const ForecastViewFixture: React.FC<ForecastViewProps> = ({
  modelName,
  points,
  onHorizonChange,
}) => {
  const [horizon, setHorizon] = useState(points.length);
  const [showBands, setShowBands] = useState(true);

  const sliced = points.slice(0, horizon);
  const totalForecast = sliced.reduce((sum, p) => sum + p.yhat, 0);

  return (
    <section aria-label="Forecast view">
      <header>
        <h2>{modelName} Forecast</h2>
        <select
          aria-label="Forecast horizon"
          value={horizon}
          onChange={(e) => {
            const next = Number(e.target.value);
            setHorizon(next);
            onHorizonChange?.(next);
          }}
        >
          <option value={2}>2 periods</option>
          <option value={4}>4 periods</option>
        </select>
        <label>
          <input
            type="checkbox"
            checked={showBands}
            onChange={(e) => setShowBands(e.target.checked)}
          />
          Confidence bands
        </label>
      </header>
      <p data-testid="forecast-total">Projected total: {totalForecast.toFixed(1)}</p>
      <ul>
        {sliced.map((p) => (
          <li key={p.date}>
            <span>{p.date}</span>: <strong>{p.yhat.toFixed(1)}</strong>
            {showBands && (
              <span data-testid={`band-${p.date}`}>
                {" "}
                [{p.lower.toFixed(1)}, {p.upper.toFixed(1)}]
              </span>
            )}
          </li>
        ))}
      </ul>
    </section>
  );
};

const samplePoints: ForecastPoint[] = [
  { date: "2026-01", yhat: 100.0, lower: 90.0, upper: 110.0 },
  { date: "2026-02", yhat: 110.0, lower: 96.0, upper: 124.0 },
  { date: "2026-03", yhat: 120.0, lower: 102.0, upper: 138.0 },
  { date: "2026-04", yhat: 130.0, lower: 108.0, upper: 152.0 },
];

describe("ForecastView", () => {
  it("renders model title, projected sum, and prediction intervals", () => {
    render(<ForecastViewFixture modelName="SARIMA" points={samplePoints} />);

    expect(screen.getByRole("heading", { name: "SARIMA Forecast" })).toBeInTheDocument();
    expect(screen.getByTestId("forecast-total")).toHaveTextContent("460.0");
    expect(screen.getByTestId("band-2026-01")).toHaveTextContent("[90.0, 110.0]");
  });

  it("updates visible rows and notifies parent when horizon changes", () => {
    const onHorizonChange = vi.fn();
    render(
      <ForecastViewFixture
        modelName="ETS"
        points={samplePoints}
        onHorizonChange={onHorizonChange}
      />,
    );

    fireEvent.change(screen.getByLabelText(/forecast horizon/i), { target: { value: "2" } });
    expect(onHorizonChange).toHaveBeenCalledWith(2);
    expect(screen.getAllByRole("listitem")).toHaveLength(2);
    expect(screen.getByTestId("forecast-total")).toHaveTextContent("210.0");
  });

  it("toggles confidence interval band visibility", () => {
    render(<ForecastViewFixture modelName="ETS" points={samplePoints} />);

    const toggle = screen.getByLabelText(/confidence bands/i);
    expect(screen.getByTestId("band-2026-02")).toBeInTheDocument();
    fireEvent.click(toggle);
    expect(screen.queryByTestId("band-2026-02")).not.toBeInTheDocument();
  });
});
