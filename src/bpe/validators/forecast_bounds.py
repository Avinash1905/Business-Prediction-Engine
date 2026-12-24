"""Validator verifying forecast prediction intervals and sanity bounds."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence


@dataclass(frozen=True)
class ForecastBoundRules:
    """Bounds constraints for point forecasts and uncertainty intervals."""

    min_value: Optional[float] = 0.0
    max_value: Optional[float] = None
    max_relative_width: float = 3.0
    require_expanding_uncertainty: bool = False
    max_step_jump_ratio: Optional[float] = 2.0


@dataclass(frozen=True)
class BoundViolation:
    """Single prediction interval or range violation at a forecast step."""

    step: int
    code: str
    severity: str
    message: str


@dataclass
class ForecastBoundResult:
    """Summary result of forecast bounds validation."""

    ok: bool
    horizon: int
    avg_interval_width: float
    violations: List[BoundViolation] = field(default_factory=list)


def validate_forecast_bounds(
    point: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
    rules: ForecastBoundRules | None = None,
) -> ForecastBoundResult:
    """Validate ordering, finiteness, range, and width of forecast intervals."""
    cfg = rules or ForecastBoundRules()
    violations: List[BoundViolation] = []

    if not (len(point) == len(lower) == len(upper)) or not point:
        violations.append(BoundViolation(-1, "LENGTH_MISMATCH", "error", "Forecast arrays must be non-empty and equal length"))
        return ForecastBoundResult(ok=False, horizon=len(point), avg_interval_width=0.0, violations=violations)

    widths: List[float] = []
    for idx, (p_val, l_val, u_val) in enumerate(zip(point, lower, upper)):
        if not (math.isfinite(p_val) and math.isfinite(l_val) and math.isfinite(u_val)):
            violations.append(BoundViolation(idx, "NON_FINITE", "error", "Forecast contains NaN or Inf"))
            continue

        if not (l_val <= p_val <= u_val):
            violations.append(
                BoundViolation(
                    idx,
                    "INVALID_ORDERING",
                    "error",
                    f"Expected lower <= point <= upper, got ({l_val}, {p_val}, {u_val})",
                )
            )

        if cfg.min_value is not None and (p_val < cfg.min_value or l_val < cfg.min_value):
            violations.append(BoundViolation(idx, "BELOW_MIN", "error", f"Forecast dips below min_value {cfg.min_value}"))

        if cfg.max_value is not None and (p_val > cfg.max_value or u_val > cfg.max_value):
            violations.append(BoundViolation(idx, "ABOVE_MAX", "error", f"Forecast exceeds max_value {cfg.max_value}"))

        width = max(0.0, u_val - l_val)
        widths.append(width)
        denom = max(abs(p_val), 1.0)
        if (width / denom) > cfg.max_relative_width:
            violations.append(
                BoundViolation(
                    idx,
                    "EXCESSIVE_WIDTH",
                    "warning",
                    f"Interval width {width:.2f} exceeds {cfg.max_relative_width:.1f}x point magnitude",
                )
            )

        if cfg.require_expanding_uncertainty and len(widths) >= 2 and widths[-1] + 1e-6 < widths[-2]:
            violations.append(
                BoundViolation(idx, "SHRINKING_INTERVAL", "warning", "Interval narrowed relative to previous horizon step")
            )

        if cfg.max_step_jump_ratio is not None and idx > 0 and math.isfinite(point[idx - 1]):
            prev = max(abs(point[idx - 1]), 1.0)
            jump = abs(p_val - point[idx - 1]) / prev
            if jump > cfg.max_step_jump_ratio:
                violations.append(
                    BoundViolation(
                        idx,
                        "STEP_SPIKE",
                        "warning",
                        f"Point forecast jumped by {jump:.2f}x between steps {idx - 1} and {idx}",
                    )
                )

    avg_width = round(sum(widths) / len(widths), 4) if widths else 0.0
    has_error = any(v.severity == "error" for v in violations)
    return ForecastBoundResult(ok=not has_error, horizon=len(point), avg_interval_width=avg_width, violations=violations)
