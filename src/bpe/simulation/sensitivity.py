"""One-way, tornado, elasticity, and two-way sensitivity analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Sequence, Tuple


ScalarModelFn = Callable[[Mapping[str, float]], float]


@dataclass(frozen=True)
class OneWayPoint:
    """Single point on a one-way parameter sensitivity curve."""

    param_value: float
    pct_change: float
    output_value: float
    output_delta: float


@dataclass(frozen=True)
class TornadoBar:
    """Tornado-chart impact summary for a single input parameter."""

    parameter: str
    baseline_param: float
    low_param: float
    high_param: float
    baseline_output: float
    low_output: float
    high_output: float
    swing: float
    normalized_elasticity: float


@dataclass(frozen=True)
class TwoWayGrid:
    """Two-way sensitivity matrix for a pair of parameters."""

    row_param: str
    col_param: str
    row_values: List[float]
    col_values: List[float]
    matrix: List[List[float]]


def one_way_sweep(
    baseline_params: Mapping[str, float],
    parameter: str,
    pct_deltas: Sequence[float],
    model_fn: ScalarModelFn,
) -> List[OneWayPoint]:
    """Sweep one parameter across relative perturbations (e.g., ``[-0.2, -0.1, 0, 0.1, 0.2]``)."""
    if parameter not in baseline_params:
        raise KeyError(f"parameter '{parameter}' not found in baseline_params")
    base_output = float(model_fn(baseline_params))
    base_val = float(baseline_params[parameter])

    points: List[OneWayPoint] = []
    for delta in pct_deltas:
        params = dict(baseline_params)
        new_val = base_val * (1.0 + delta)
        params[parameter] = new_val
        out = float(model_fn(params))
        points.append(
            OneWayPoint(
                param_value=new_val,
                pct_change=delta,
                output_value=out,
                output_delta=out - base_output,
            )
        )
    return points


def local_elasticity(
    baseline_params: Mapping[str, float],
    parameter: str,
    model_fn: ScalarModelFn,
    rel_step: float = 0.01,
) -> float:
    """Estimate point elasticity ``(dY / Y) / (dX / X)`` via central finite difference."""
    if parameter not in baseline_params:
        raise KeyError(f"parameter '{parameter}' not found in baseline_params")
    if rel_step <= 0.0 or rel_step >= 1.0:
        raise ValueError("rel_step must lie in (0, 1)")

    base_x = float(baseline_params[parameter])
    base_y = float(model_fn(baseline_params))
    if abs(base_x) <= 1e-12 or abs(base_y) <= 1e-12:
        return 0.0

    step = base_x * rel_step
    low_params = dict(baseline_params)
    low_params[parameter] = base_x - step
    high_params = dict(baseline_params)
    high_params[parameter] = base_x + step

    y_low = float(model_fn(low_params))
    y_high = float(model_fn(high_params))
    dy_dx = (y_high - y_low) / (2.0 * step)
    return dy_dx * (base_x / base_y)


def tornado_analysis(
    baseline_params: Mapping[str, float],
    model_fn: ScalarModelFn,
    parameters: Sequence[str] | None = None,
    default_pct_swing: float = 0.15,
    custom_bounds: Mapping[str, Tuple[float, float]] | None = None,
) -> List[TornadoBar]:
    """Compute a tornado ranking sorted by descending total output swing."""
    if not (0.0 < default_pct_swing < 1.0):
        raise ValueError("default_pct_swing must lie in (0, 1)")

    target_params = list(parameters) if parameters is not None else list(baseline_params.keys())
    bounds_map = custom_bounds or {}
    base_output = float(model_fn(baseline_params))

    bars: List[TornadoBar] = []
    for name in target_params:
        if name not in baseline_params:
            raise KeyError(f"parameter '{name}' not found in baseline_params")
        base_x = float(baseline_params[name])
        if name in bounds_map:
            low_x, high_x = bounds_map[name]
        else:
            low_x = base_x * (1.0 - default_pct_swing)
            high_x = base_x * (1.0 + default_pct_swing)
            if base_x < 0.0:
                low_x, high_x = high_x, low_x

        low_params = dict(baseline_params)
        low_params[name] = low_x
        high_params = dict(baseline_params)
        high_params[name] = high_x

        low_y = float(model_fn(low_params))
        high_y = float(model_fn(high_params))
        swing = abs(high_y - low_y)
        elast = local_elasticity(baseline_params, name, model_fn)
        bars.append(
            TornadoBar(
                parameter=name,
                baseline_param=base_x,
                low_param=low_x,
                high_param=high_x,
                baseline_output=base_output,
                low_output=low_y,
                high_output=high_y,
                swing=swing,
                normalized_elasticity=elast,
            )
        )

    bars.sort(key=lambda b: b.swing, reverse=True)
    return bars


def two_way_sensitivity(
    baseline_params: Mapping[str, float],
    row_param: str,
    row_values: Sequence[float],
    col_param: str,
    col_values: Sequence[float],
    model_fn: ScalarModelFn,
) -> TwoWayGrid:
    """Evaluate ``model_fn`` over the Cartesian product of two parameter ranges."""
    if row_param not in baseline_params or col_param not in baseline_params:
        raise KeyError("row_param and col_param must exist in baseline_params")
    if not row_values or not col_values:
        raise ValueError("row_values and col_values must not be empty")

    matrix: List[List[float]] = []
    for r_val in row_values:
        row: List[float] = []
        for c_val in col_values:
            params = dict(baseline_params)
            params[row_param] = float(r_val)
            params[col_param] = float(c_val)
            row.append(float(model_fn(params)))
        matrix.append(row)

    return TwoWayGrid(
        row_param=row_param,
        col_param=col_param,
        row_values=[float(v) for v in row_values],
        col_values=[float(v) for v in col_values],
        matrix=matrix,
    )


def find_breakeven_param(
    baseline_params: Mapping[str, float],
    parameter: str,
    model_fn: ScalarModelFn,
    low: float,
    high: float,
    target: float = 0.0,
    tol: float = 1e-6,
    max_iter: int = 80,
) -> float:
    """Solve for the parameter value where ``model_fn(params) == target`` via bisection."""
    if parameter not in baseline_params:
        raise KeyError(f"parameter '{parameter}' not found in baseline_params")
    if high <= low:
        raise ValueError("require high > low")

    def f(x: float) -> float:
        params = dict(baseline_params)
        params[parameter] = x
        return float(model_fn(params)) - target

    f_low = f(low)
    f_high = f(high)
    if abs(f_low) <= tol:
        return low
    if abs(f_high) <= tol:
        return high
    if f_low * f_high > 0.0:
        raise ValueError("target is not bracketed by [low, high]")

    a, b = low, high
    fa = f_low
    for _ in range(max_iter):
        mid = 0.5 * (a + b)
        fm = f(mid)
        if abs(fm) <= tol or abs(b - a) <= tol:
            return mid
        if fa * fm <= 0.0:
            b = mid
        else:
            a = mid
            fa = fm
    return 0.5 * (a + b)


def top_drivers_share(bars: Sequence[TornadoBar], top_k: int = 3) -> Dict[str, float]:
    """Return share of total absolute swing explained by the top-k parameters."""
    total_swing = sum(b.swing for b in bars)
    if total_swing <= 1e-12:
        return {}
    return {b.parameter: b.swing / total_swing for b in bars[:top_k]}
