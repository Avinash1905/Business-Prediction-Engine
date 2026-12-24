"""Champion-challenger model promotion gate recipe."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class ModelCandidate:
    """Evaluated metrics and operational attributes for a model version."""

    name: str
    version: str
    rmse: float
    mae: float
    r_squared: float
    p95_latency_ms: float
    calibration_error: float
    has_model_card: bool = True


@dataclass(frozen=True)
class PromotionPolicy:
    """Governance gates required to promote a challenger model."""

    min_rmse_improvement_pct: float = 0.02
    max_mae_regression_pct: float = 0.01
    min_r_squared: float = 0.65
    max_p95_latency_ms: float = 120.0
    max_calibration_error: float = 0.08
    require_model_card: bool = True


@dataclass(frozen=True)
class GateCheck:
    """Outcome of a single promotion policy gate."""

    gate: str
    passed: bool
    observed: str
    threshold: str
    blocking: bool = True


@dataclass(frozen=True)
class PromotionResult:
    """Final promotion decision with audit trail and rollback metadata."""

    decision: str
    promoted_version: str
    gate_results: List[GateCheck]
    failed_gates: List[str]
    rollback_plan: Dict[str, str]


def _pct_change(baseline: float, challenger: float) -> float:
    """Compute relative change (challenger - baseline) / |baseline|."""
    denom = max(abs(baseline), 1e-9)
    return (challenger - baseline) / denom


def run_model_promotion_recipe(
    champion: ModelCandidate,
    challenger: ModelCandidate,
    policy: PromotionPolicy | None = None,
) -> PromotionResult:
    """Evaluate all governance gates and decide whether to promote challenger."""
    pol = policy or PromotionPolicy()
    rmse_delta = _pct_change(champion.rmse, challenger.rmse)
    mae_delta = _pct_change(champion.mae, challenger.mae)

    gates: List[GateCheck] = [
        GateCheck(
            gate="rmse_improvement",
            passed=rmse_delta <= -pol.min_rmse_improvement_pct,
            observed=f"{rmse_delta * 100.0:+.2f}%",
            threshold=f"<= {-pol.min_rmse_improvement_pct * 100.0:.2f}%",
        ),
        GateCheck(
            gate="mae_guardrail",
            passed=mae_delta <= pol.max_mae_regression_pct,
            observed=f"{mae_delta * 100.0:+.2f}%",
            threshold=f"<= +{pol.max_mae_regression_pct * 100.0:.2f}%",
        ),
        GateCheck(
            gate="r_squared_floor",
            passed=challenger.r_squared >= pol.min_r_squared,
            observed=f"{challenger.r_squared:.4f}",
            threshold=f">= {pol.min_r_squared:.4f}",
        ),
        GateCheck(
            gate="latency_sla",
            passed=challenger.p95_latency_ms <= pol.max_p95_latency_ms,
            observed=f"{challenger.p95_latency_ms:.1f}ms",
            threshold=f"<= {pol.max_p95_latency_ms:.1f}ms",
        ),
        GateCheck(
            gate="calibration_guardrail",
            passed=challenger.calibration_error <= pol.max_calibration_error,
            observed=f"{challenger.calibration_error:.4f}",
            threshold=f"<= {pol.max_calibration_error:.4f}",
        ),
    ]

    if pol.require_model_card:
        gates.append(
            GateCheck(
                gate="model_card_present",
                passed=challenger.has_model_card,
                observed=str(challenger.has_model_card),
                threshold="True",
            )
        )

    failed = [g.gate for g in gates if g.blocking and not g.passed]
    promote = len(failed) == 0
    decision = "promote" if promote else "reject"
    active_version = challenger.version if promote else champion.version

    rollback_plan = {
        "restore_model": champion.name,
        "restore_version": champion.version,
        "trigger": "p95_latency_spike_or_error_budget_breach",
        "owner": "mlops-oncall",
    }

    return PromotionResult(
        decision=decision,
        promoted_version=active_version,
        gate_results=gates,
        failed_gates=failed,
        rollback_plan=rollback_plan,
    )
