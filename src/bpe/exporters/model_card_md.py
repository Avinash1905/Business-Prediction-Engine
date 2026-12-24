"""Governance-ready Markdown model card renderer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass(frozen=True)
class ModelCardContent:
    """Structured model card fields rendered to Markdown documentation."""

    model_name: str
    version: str
    owner: str
    intended_use: str
    out_of_scope_use: str
    training_data_summary: str
    evaluation_metrics: Dict[str, float]
    slice_metrics: Dict[str, Dict[str, float]] = field(default_factory=dict)
    limitations: List[str] = field(default_factory=list)
    ethical_considerations: List[str] = field(default_factory=list)
    monitoring_plan: str = ""
    rollback_procedure: str = ""


def _bullet_list(items: List[str], fallback: str) -> str:
    """Render a Markdown bullet list or fallback note."""
    if not items:
        return f"_{fallback}_"
    return "\n".join(f"- {item}" for item in items)


def _render_metric_table(metrics: Dict[str, float]) -> str:
    """Format flat metric mapping as a Markdown table."""
    if not metrics:
        return "_No evaluation metrics provided._"
    lines = ["| Metric | Value |", "| --- | ---: |"]
    for key in sorted(metrics):
        lines.append(f"| {key} | {metrics[key]:.4f} |")
    return "\n".join(lines)


def _render_slice_table(slice_metrics: Dict[str, Dict[str, float]]) -> str:
    """Format subgroup/slice performance metrics matrix."""
    if not slice_metrics:
        return ""
    metric_keys = sorted({m for vals in slice_metrics.values() for m in vals})
    if not metric_keys:
        return ""
    header = "| Slice | " + " | ".join(metric_keys) + " |"
    divider = "| --- | " + " | ".join("---:" for _ in metric_keys) + " |"
    lines = [header, divider]
    for slice_name in sorted(slice_metrics):
        row = slice_metrics[slice_name]
        cells = [f"{row[m]:.4f}" if m in row else "-" for m in metric_keys]
        lines.append(f"| {slice_name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_model_card_md(card: ModelCardContent) -> str:
    """Render a complete ModelCardContent record as GitHub-Flavored Markdown."""
    sections: List[str] = [
        f"# Model Card: {card.model_name} (v{card.version})",
        "",
        f"**Owner:** {card.owner}",
        "",
        "## Intended Use",
        "",
        card.intended_use.strip(),
        "",
        "## Out-of-Scope Use",
        "",
        card.out_of_scope_use.strip(),
        "",
        "## Training Data Summary",
        "",
        card.training_data_summary.strip(),
        "",
        "## Evaluation Metrics",
        "",
        _render_metric_table(card.evaluation_metrics),
    ]

    slice_md = _render_slice_table(card.slice_metrics)
    if slice_md:
        sections.extend(["", "## Sliced Evaluation", "", slice_md])

    sections.extend(
        [
            "",
            "## Known Limitations",
            "",
            _bullet_list(card.limitations, "None documented."),
            "",
            "## Ethical & Fairness Considerations",
            "",
            _bullet_list(card.ethical_considerations, "None documented."),
            "",
            "## Monitoring & Rollback",
            "",
            f"- **Monitoring Plan:** {card.monitoring_plan or 'TBD'}",
            f"- **Rollback Procedure:** {card.rollback_procedure or 'Revert registry alias to prior champion.'}",
            "",
        ]
    )
    return "\n".join(sections)
