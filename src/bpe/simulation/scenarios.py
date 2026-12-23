"""Named scenario runner and baseline variance comparator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Sequence


ModelFn = Callable[[Mapping[str, float]], Mapping[str, float]]


@dataclass(frozen=True)
class Scenario:
    """Named scenario specification with additive, multiplicative, or absolute overrides."""

    name: str
    description: str = ""
    probability: float = 0.0
    overrides: Mapping[str, float] = field(default_factory=dict)
    multipliers: Mapping[str, float] = field(default_factory=dict)
    deltas: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("scenario name must not be empty")
        if self.probability < 0.0:
            raise ValueError("scenario probability must be non-negative")

    def apply(self, baseline: Mapping[str, float]) -> Dict[str, float]:
        """Materialize scenario parameters by applying overrides, multipliers, then deltas."""
        params = dict(baseline)
        for key, val in self.overrides.items():
            params[key] = float(val)
        for key, mult in self.multipliers.items():
            if key not in params:
                raise KeyError(f"multiplier target '{key}' missing from baseline")
            params[key] = float(params[key]) * float(mult)
        for key, delta in self.deltas.items():
            if key not in params:
                raise KeyError(f"delta target '{key}' missing from baseline")
            params[key] = float(params[key]) + float(delta)
        return params


@dataclass(frozen=True)
class ScenarioResult:
    """Executed scenario outputs paired with its materialized parameters."""

    name: str
    description: str
    probability: float
    parameters: Dict[str, float]
    metrics: Dict[str, float]


@dataclass(frozen=True)
class ScenarioVariance:
    """Absolute and percentage delta of a single metric relative to baseline."""

    metric: str
    baseline_value: float
    scenario_value: float
    abs_delta: float
    pct_delta: float | None


@dataclass(frozen=True)
class ScenarioComparison:
    """Comparison report of all executed scenarios against a chosen baseline scenario."""

    baseline_name: str
    results: Dict[str, ScenarioResult]
    variances: Dict[str, Dict[str, ScenarioVariance]]

    def get_variance(self, scenario_name: str, metric: str) -> ScenarioVariance:
        """Retrieve a specific variance record."""
        return self.variances[scenario_name][metric]

    def rank_by(self, metric: str, descending: bool = True) -> List[ScenarioResult]:
        """Return scenarios ordered by the chosen output metric."""
        items = list(self.results.values())
        items.sort(key=lambda r: r.metrics.get(metric, 0.0), reverse=descending)
        return items


def default_planning_scenarios(
    downside_scale: float = 0.85,
    upside_scale: float = 1.15,
    revenue_param: str = "revenue",
    cost_param: str = "variable_cost_rate",
) -> List[Scenario]:
    """Build standard Base / Downside / Upside strategic planning scenarios."""
    return [
        Scenario(
            name="base",
            description="Baseline operating plan",
            probability=0.50,
        ),
        Scenario(
            name="downside",
            description="Softer demand and cost pressure",
            probability=0.25,
            multipliers={revenue_param: downside_scale, cost_param: 1.05},
        ),
        Scenario(
            name="upside",
            description="Accelerated growth and operating leverage",
            probability=0.25,
            multipliers={revenue_param: upside_scale, cost_param: 0.96},
        ),
    ]


def run_scenarios(
    baseline_params: Mapping[str, float],
    scenarios: Sequence[Scenario],
    model_fn: ModelFn,
) -> Dict[str, ScenarioResult]:
    """Execute ``model_fn`` across each named scenario."""
    results: Dict[str, ScenarioResult] = {}
    for scenario in scenarios:
        if scenario.name in results:
            raise ValueError(f"duplicate scenario name: {scenario.name}")
        params = scenario.apply(baseline_params)
        raw_metrics = model_fn(params)
        results[scenario.name] = ScenarioResult(
            name=scenario.name,
            description=scenario.description,
            probability=scenario.probability,
            parameters=params,
            metrics={k: float(v) for k, v in raw_metrics.items()},
        )
    return results


def compare_scenarios(
    baseline_params: Mapping[str, float],
    scenarios: Sequence[Scenario],
    model_fn: ModelFn,
    baseline_name: str | None = None,
) -> ScenarioComparison:
    """Run scenarios and compute per-metric variances against ``baseline_name``."""
    results = run_scenarios(baseline_params, scenarios, model_fn)
    if not results:
        raise ValueError("scenarios must not be empty")

    if baseline_name is not None:
        if baseline_name not in results:
            raise ValueError(f"baseline_name '{baseline_name}' not found in scenarios")
        base_metrics = results[baseline_name].metrics
        ref_name = baseline_name
    else:
        ref_name = "baseline"
        base_metrics = {k: float(v) for k, v in model_fn(baseline_params).items()}

    variances: Dict[str, Dict[str, ScenarioVariance]] = {}
    for name, res in results.items():
        var_map: Dict[str, ScenarioVariance] = {}
        all_keys = set(base_metrics.keys()) | set(res.metrics.keys())
        for metric in sorted(all_keys):
            b_val = base_metrics.get(metric, 0.0)
            s_val = res.metrics.get(metric, 0.0)
            delta = s_val - b_val
            pct = (delta / abs(b_val)) if abs(b_val) > 1e-12 else None
            var_map[metric] = ScenarioVariance(
                metric=metric,
                baseline_value=b_val,
                scenario_value=s_val,
                abs_delta=delta,
                pct_delta=pct,
            )
        variances[name] = var_map

    return ScenarioComparison(
        baseline_name=ref_name,
        results=results,
        variances=variances,
    )


def expected_outcome(results: Mapping[str, ScenarioResult]) -> Dict[str, float]:
    """Compute probability-weighted expected values across scenario results."""
    items = list(results.values())
    if not items:
        return {}
    total_prob = sum(item.probability for item in items)
    if total_prob <= 0.0:
        weights = [1.0 / len(items)] * len(items)
    else:
        weights = [item.probability / total_prob for item in items]

    all_metrics = sorted({m for item in items for m in item.metrics})
    return {
        metric: sum(w * item.metrics.get(metric, 0.0) for w, item in zip(weights, items))
        for metric in all_metrics
    }


def format_variance_table(
    comparison: ScenarioComparison,
    metric: str,
) -> List[Dict[str, float | str | None]]:
    """Build structured row dicts for reporting a single metric across scenarios."""
    rows: List[Dict[str, float | str | None]] = []
    for name, var_map in comparison.variances.items():
        if metric not in var_map:
            continue
        v = var_map[metric]
        rows.append(
            {
                "scenario": name,
                "baseline": v.baseline_value,
                "value": v.scenario_value,
                "abs_delta": v.abs_delta,
                "pct_delta": v.pct_delta,
            }
        )
    return rows
