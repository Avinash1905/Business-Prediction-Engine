"""Export format descriptors and registry helpers for bpe artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class ExporterSpec:
    """Metadata describing a supported export serializer."""

    name: str
    media_type: str
    extension: str
    module: str
    entrypoint: str
    description: str


EXPORTER_REGISTRY: Dict[str, ExporterSpec] = {
    "json": ExporterSpec(
        name="json",
        media_type="application/json",
        extension=".json",
        module="bpe.exporters.json_export",
        entrypoint="export_json",
        description="Canonical JSON serializer supporting dataclasses, dates, and decimals.",
    ),
    "csv": ExporterSpec(
        name="csv",
        media_type="text/csv",
        extension=".csv",
        module="bpe.exporters.csv_export",
        entrypoint="export_csv_rows",
        description="RFC 4180 CSV exporter with schema ordering and formula-injection escaping.",
    ),
    "markdown": ExporterSpec(
        name="markdown",
        media_type="text/markdown",
        extension=".md",
        module="bpe.exporters.markdown_report",
        entrypoint="render_markdown_report",
        description="Structured Markdown executive forecast report builder.",
    ),
    "html": ExporterSpec(
        name="html",
        media_type="text/html",
        extension=".html",
        module="bpe.exporters.html_brief",
        entrypoint="render_html_brief",
        description="Self-contained HTML executive brief with inline CSS and KPI cards.",
    ),
    "model_card": ExporterSpec(
        name="model_card",
        media_type="text/markdown",
        extension=".md",
        module="bpe.exporters.model_card_md",
        entrypoint="render_model_card_md",
        description="Governance-compliant Markdown model card renderer.",
    ),
    "prometheus": ExporterSpec(
        name="prometheus",
        media_type="text/plain; version=0.0.4",
        extension=".prom",
        module="bpe.exporters.metrics_prom",
        entrypoint="render_prometheus_metrics",
        description="Prometheus text exposition format serializer for metrics scraping.",
    ),
    "pmml_lite": ExporterSpec(
        name="pmml_lite",
        media_type="application/xml",
        extension=".pmml",
        module="bpe.exporters.pmml_lite",
        entrypoint="export_linear_pmml_lite",
        description="Lightweight PMML XML exporter for linear and logistic models.",
    ),
}


def list_exporters() -> List[ExporterSpec]:
    """Return all registered exporters sorted by format name."""
    return [EXPORTER_REGISTRY[key] for key in sorted(EXPORTER_REGISTRY)]


def get_exporter_spec(name: str) -> ExporterSpec:
    """Look up an exporter descriptor by short format name."""
    key = name.strip().lower()
    if key not in EXPORTER_REGISTRY:
        raise KeyError(f"Unknown exporter '{name}'. Supported: {', '.join(sorted(EXPORTER_REGISTRY))}")
    return EXPORTER_REGISTRY[key]


def suggested_filename(stem: str, format_name: str) -> str:
    """Build a target output filename with the exporter's canonical extension."""
    spec = get_exporter_spec(format_name)
    safe_stem = stem.strip().rstrip(".") or "output"
    return f"{safe_stem}{spec.extension}"


__all__ = [
    "EXPORTER_REGISTRY",
    "ExporterSpec",
    "get_exporter_spec",
    "list_exporters",
    "suggested_filename",
]
