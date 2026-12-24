"""Prometheus text exposition format exporter for bpe service metrics."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Sequence


_METRIC_NAME_RE = re.compile(r"^[a-zA-Z_:][a-zA-Z0-9_:]*$")
_LABEL_NAME_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")


@dataclass(frozen=True)
class PromSample:
    """Single Prometheus metric sample with optional labels."""

    name: str
    value: float
    metric_type: str = "gauge"  # "gauge", "counter"
    help_text: str = ""
    labels: Dict[str, str] = field(default_factory=dict)


def _escape_label_value(raw: str) -> str:
    """Escape backslash, newline, and double-quote characters for Prometheus."""
    return raw.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _escape_help_text(raw: str) -> str:
    """Escape backslash and newline characters in HELP comment lines."""
    return raw.replace("\\", "\\\\").replace("\n", "\\n")


def _format_labels(labels: Mapping[str, str]) -> str:
    """Format sorted Prometheus label selector block."""
    if not labels:
        return ""
    parts: List[str] = []
    for key in sorted(labels):
        if not _LABEL_NAME_RE.match(key):
            raise ValueError(f"Invalid Prometheus label name: '{key}'")
        parts.append(f'{key}="{_escape_label_value(str(labels[key]))}"')
    return "{" + ",".join(parts) + "}"


def _format_value(value: float) -> str:
    """Format numeric value matching Prometheus exposition rules."""
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "+Inf" if value > 0 else "-Inf"
    return f"{value:.6g}"


def render_prometheus_metrics(samples: Sequence[PromSample]) -> str:
    """Serialize a sequence of PromSample objects into Prometheus text format."""
    grouped: Dict[str, List[PromSample]] = {}
    for sample in samples:
        if not _METRIC_NAME_RE.match(sample.name):
            raise ValueError(f"Invalid Prometheus metric name: '{sample.name}'")
        if sample.metric_type not in ("gauge", "counter"):
            raise ValueError(f"Unsupported metric_type '{sample.metric_type}'")
        grouped.setdefault(sample.name, []).append(sample)

    lines: List[str] = []
    for name in sorted(grouped):
        items = grouped[name]
        first = items[0]
        if first.help_text:
            lines.append(f"# HELP {name} {_escape_help_text(first.help_text)}")
        lines.append(f"# TYPE {name} {first.metric_type}")
        for sample in items:
            label_block = _format_labels(sample.labels)
            lines.append(f"{name}{label_block} {_format_value(sample.value)}")
    return "\n".join(lines) + ("\n" if lines else "")


def build_model_metrics_samples(
    model_name: str,
    version: str,
    rmse: float,
    latency_p95_ms: float,
    request_count: int,
    drift_psi: float,
) -> List[PromSample]:
    """Build standard Prometheus samples for a deployed prediction model."""
    labels = {"model": model_name, "version": version}
    return [
        PromSample("bpe_model_rmse", rmse, "gauge", "Latest evaluation RMSE", labels),
        PromSample("bpe_inference_latency_p95_ms", latency_p95_ms, "gauge", "P95 inference latency (ms)", labels),
        PromSample("bpe_predictions_total", float(request_count), "counter", "Total predictions served", labels),
        PromSample("bpe_feature_drift_psi_max", drift_psi, "gauge", "Maximum feature PSI drift score", labels),
    ]
