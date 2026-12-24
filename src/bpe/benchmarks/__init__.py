"""Shared benchmark result types, formatters, and regression helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Sequence


@dataclass(frozen=True)
class BenchmarkEntry:
    """Single benchmark measurement for a forecasting or ML baseline."""

    suite: str
    model_name: str
    dataset: str
    primary_metric: str
    metric_value: float
    secondary_metric: str
    secondary_value: float
    runtime_ms: float

    def to_dict(self) -> Dict[str, object]:
        """Serialize entry into a plain JSON-friendly dictionary."""
        return asdict(self)


def compare_against_baseline(
    current: Sequence[BenchmarkEntry],
    baseline: Sequence[BenchmarkEntry],
    regression_tolerance_pct: float = 0.05,
    lower_is_better: bool = True,
) -> List[Dict[str, object]]:
    """Compare benchmark runs by (suite, model_name, dataset) and flag regressions."""
    base_map = {(e.suite, e.model_name, e.dataset): e for e in baseline}
    comparisons: List[Dict[str, object]] = []

    for entry in current:
        key = (entry.suite, entry.model_name, entry.dataset)
        ref = base_map.get(key)
        if ref is None:
            comparisons.append(
                {
                    "model_name": entry.model_name,
                    "dataset": entry.dataset,
                    "status": "new",
                    "delta_pct": 0.0,
                }
            )
            continue
        denom = max(abs(ref.metric_value), 1e-9)
        delta_pct = (entry.metric_value - ref.metric_value) / denom
        regressed = (
            delta_pct > regression_tolerance_pct
            if lower_is_better
            else delta_pct < -regression_tolerance_pct
        )
        comparisons.append(
            {
                "model_name": entry.model_name,
                "dataset": entry.dataset,
                "baseline_value": ref.metric_value,
                "current_value": entry.metric_value,
                "delta_pct": round(delta_pct * 100.0, 2),
                "status": "regression" if regressed else "ok",
            }
        )
    return comparisons


def format_benchmark_table(entries: Sequence[BenchmarkEntry]) -> str:
    """Format benchmark entries as an aligned plain-text table."""
    if not entries:
        return "No benchmark entries."
    header = f"{'Suite':<12} {'Model':<22} {'Dataset':<18} {'Metric':<10} {'Value':>10} {'Time(ms)':>10}"
    divider = "-" * len(header)
    rows = [
        f"{e.suite:<12} {e.model_name:<22} {e.dataset:<18} {e.primary_metric:<10} "
        f"{e.metric_value:>10.4f} {e.runtime_ms:>10.2f}"
        for e in entries
    ]
    return "\n".join([header, divider, *rows])


__all__ = [
    "BenchmarkEntry",
    "compare_against_baseline",
    "format_benchmark_table",
]
