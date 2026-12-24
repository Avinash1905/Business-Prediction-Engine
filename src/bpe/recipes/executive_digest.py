"""Executive digest recipe aggregating KPIs, risks, and prioritized actions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence


@dataclass(frozen=True)
class KpiEntry:
    """Single KPI measurement compared against its prior period and target."""

    name: str
    current: float
    previous: float
    target: float
    unit: str = ""
    higher_is_better: bool = True


@dataclass(frozen=True)
class RiskItem:
    """Operational or forecast risk flagged for executive attention."""

    title: str
    severity: str
    owner: str
    mitigation: str


@dataclass(frozen=True)
class KpiDigestRow:
    """Formatted KPI summary row with computed deltas and status."""

    name: str
    current: float
    delta_pct: float
    target_gap_pct: float
    status: str
    unit: str


@dataclass(frozen=True)
class ExecutiveDigestResult:
    """Compiled weekly or monthly executive briefing payload."""

    headline: str
    overall_health: str
    kpi_summary: List[KpiDigestRow]
    highlights: List[str]
    risks: List[RiskItem]
    action_items: List[str]


def _safe_pct_delta(current: float, baseline: float) -> float:
    """Compute percentage delta safely when baseline is close to zero."""
    if abs(baseline) < 1e-9:
        return 0.0
    return ((current - baseline) / abs(baseline)) * 100.0


def _evaluate_kpi_status(entry: KpiEntry) -> str:
    """Classify KPI as on_track, watch, or off_track relative to target."""
    if entry.higher_is_better:
        ratio = entry.current / entry.target if entry.target > 0 else 1.0
        if ratio >= 1.0:
            return "on_track"
        if ratio >= 0.92:
            return "watch"
        return "off_track"
    ratio = entry.target / entry.current if entry.current > 0 else 1.0
    if ratio >= 1.0:
        return "on_track"
    if ratio >= 0.92:
        return "watch"
    return "off_track"


def run_executive_digest_recipe(
    kpis: Sequence[KpiEntry],
    highlights: Sequence[str],
    risks: Sequence[RiskItem],
    period_label: str = "Weekly",
) -> ExecutiveDigestResult:
    """Build a structured executive digest with headline and action items."""
    rows: List[KpiDigestRow] = []
    status_counts: Dict[str, int] = {"on_track": 0, "watch": 0, "off_track": 0}
    actions: List[str] = []

    for entry in kpis:
        delta_pct = _safe_pct_delta(entry.current, entry.previous)
        gap_pct = _safe_pct_delta(entry.current, entry.target)
        status = _evaluate_kpi_status(entry)
        status_counts[status] += 1
        rows.append(
            KpiDigestRow(
                name=entry.name,
                current=round(entry.current, 2),
                delta_pct=round(delta_pct, 2),
                target_gap_pct=round(gap_pct, 2),
                status=status,
                unit=entry.unit,
            )
        )
        if status == "off_track":
            actions.append(f"Recover {entry.name}: gap {gap_pct:+.1f}% vs target.")

    severity_rank = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    sorted_risks = sorted(risks, key=lambda r: severity_rank.get(r.severity.lower(), 4))
    for risk in sorted_risks:
        if risk.severity.lower() in ("critical", "high"):
            actions.append(f"[{risk.owner}] {risk.title}: {risk.mitigation}")

    if any(r.severity.lower() == "critical" for r in sorted_risks) or status_counts["off_track"] >= 2:
        overall = "red"
    elif status_counts["off_track"] == 1 or status_counts["watch"] >= 2:
        overall = "amber"
    else:
        overall = "green"

    headline = (
        f"{period_label} Status: {overall.upper()} | "
        f"{status_counts['on_track']} on track, {status_counts['watch']} watch, "
        f"{status_counts['off_track']} off track"
    )

    return ExecutiveDigestResult(
        headline=headline,
        overall_health=overall,
        kpi_summary=rows,
        highlights=list(highlights),
        risks=sorted_risks,
        action_items=actions,
    )
