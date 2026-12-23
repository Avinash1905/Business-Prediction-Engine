"""Human-readable model cards and narrative explainability reports."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


def _today_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


@dataclass
class ModelCard:
    """Governance model card capturing purpose, data, performance, and caveats."""

    model_name: str
    version: str
    owner: str
    summary: str
    model_type: str
    created_date: str = field(default_factory=_today_iso)
    intended_uses: List[str] = field(default_factory=list)
    out_of_scope_uses: List[str] = field(default_factory=list)
    training_data_summary: str = ""
    evaluation_data_summary: str = ""
    features: List[str] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)
    slice_metrics: Dict[str, Dict[str, float]] = field(default_factory=dict)
    top_feature_importances: List[Tuple[str, float]] = field(default_factory=list)
    fairness_notes: List[str] = field(default_factory=list)
    limitations: List[str] = field(default_factory=list)
    monitoring_plan: str = ""

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["top_feature_importances"] = [
            {"feature": f, "importance": v} for f, v in self.top_feature_importances
        ]
        return payload

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    def to_markdown(self) -> str:
        return render_model_card_markdown(self)

    def save_markdown(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_markdown(), encoding="utf-8")
        return target


def _bullet_section(title: str, items: Sequence[str], empty_text: str) -> List[str]:
    lines = [f"## {title}", ""]
    if items:
        for item in items:
            lines.append(f"- {item}")
    else:
        lines.append(empty_text)
    lines.append("")
    return lines


def render_model_card_markdown(card: ModelCard) -> str:
    """Render a `ModelCard` into clean, stakeholder-ready Markdown."""
    lines: List[str] = [
        f"# Model Card: {card.model_name} (v{card.version})",
        "",
        f"- **Owner:** {card.owner}",
        f"- **Model Type:** {card.model_type}",
        f"- **Date:** {card.created_date}",
        "",
        "## Overview",
        "",
        card.summary,
        "",
    ]
    lines.extend(_bullet_section("Intended Uses", card.intended_uses, "_Not specified._"))
    lines.extend(_bullet_section("Out-of-Scope Uses", card.out_of_scope_uses, "_Not specified._"))

    lines.extend(
        [
            "## Data",
            "",
            f"- **Training Data:** {card.training_data_summary or 'Not documented.'}",
            f"- **Evaluation Data:** {card.evaluation_data_summary or 'Not documented.'}",
            f"- **Feature Count:** {len(card.features)}",
            "",
        ]
    )

    lines.extend(["## Evaluation Metrics", ""])
    if card.metrics:
        lines.append("| Metric | Value |")
        lines.append("| --- | ---: |")
        for name, val in sorted(card.metrics.items()):
            lines.append(f"| {name} | {val:.4f} |")
    else:
        lines.append("_No aggregate metrics recorded._")
    lines.append("")

    if card.slice_metrics:
        lines.extend(["## Slice Performance", ""])
        all_keys = sorted({k for m in card.slice_metrics.values() for k in m})
        header = "| Slice | " + " | ".join(all_keys) + " |"
        sep = "| --- | " + " | ".join("---:" for _ in all_keys) + " |"
        lines.extend([header, sep])
        for slice_name, vals in sorted(card.slice_metrics.items()):
            row = [f"{vals[k]:.4f}" if k in vals else "—" for k in all_keys]
            lines.append(f"| {slice_name} | " + " | ".join(row) + " |")
        lines.append("")

    if card.top_feature_importances:
        lines.extend(["## Key Feature Drivers", ""])
        lines.append("| Rank | Feature | Importance |")
        lines.append("| ---: | --- | ---: |")
        for rank, (feat, score) in enumerate(card.top_feature_importances, start=1):
            lines.append(f"| {rank} | `{feat}` | {score:.4f} |")
        lines.append("")

    lines.extend(_bullet_section("Fairness & Risk Notes", card.fairness_notes, "_No fairness issues noted._"))
    lines.extend(_bullet_section("Limitations & Caveats", card.limitations, "_None documented._"))

    if card.monitoring_plan:
        lines.extend(["## Monitoring Plan", "", card.monitoring_plan, ""])

    return "\n".join(lines).rstrip() + "\n"


@dataclass(frozen=True)
class ExplainabilitySummary:
    """Plain-English explanation of an individual prediction."""

    entity_id: str
    prediction: float
    base_value: float
    narrative: str
    top_positive_drivers: List[Tuple[str, float]]
    top_negative_drivers: List[Tuple[str, float]]


def explain_prediction_text(
    entity_id: str,
    prediction: float,
    base_value: float,
    attributions: Mapping[str, float],
    top_k: int = 3,
    target_label: str = "predicted value",
) -> ExplainabilitySummary:
    """Generate a concise human-readable narrative from local feature attributions."""
    positives = sorted(
        ((k, v) for k, v in attributions.items() if v > 0.0),
        key=lambda item: item[1],
        reverse=True,
    )[:top_k]
    negatives = sorted(
        ((k, v) for k, v in attributions.items() if v < 0.0),
        key=lambda item: item[1],
    )[:top_k]

    delta = prediction - base_value
    direction = "above" if delta >= 0 else "below"
    parts = [
        f"For {entity_id}, the {target_label} is {prediction:.4f} "
        f"({abs(delta):.4f} {direction} the baseline of {base_value:.4f})."
    ]
    if positives:
        pos_desc = ", ".join(f"{name} (+{val:.4f})" for name, val in positives)
        parts.append(f"Upward drivers: {pos_desc}.")
    if negatives:
        neg_desc = ", ".join(f"{name} ({val:.4f})" for name, val in negatives)
        parts.append(f"Downward drivers: {neg_desc}.")

    return ExplainabilitySummary(
        entity_id=entity_id,
        prediction=prediction,
        base_value=base_value,
        narrative=" ".join(parts),
        top_positive_drivers=positives,
        top_negative_drivers=negatives,
    )
