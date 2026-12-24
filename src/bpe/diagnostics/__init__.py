"""Diagnostic check descriptors and severity helpers for bpe."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


_SEVERITY_ORDER: Dict[str, int] = {"ok": 0, "info": 0, "warning": 1, "error": 2, "critical": 3}


@dataclass(frozen=True)
class DiagnosticFinding:
    """Single diagnostic finding produced by any audit module."""

    check: str
    severity: str
    subject: str
    message: str
    value: float | None = None


@dataclass
class DiagnosticBundle:
    """Container aggregating findings across multiple diagnostic modules."""

    run_id: str
    findings: List[DiagnosticFinding] = field(default_factory=list)

    @property
    def worst_severity(self) -> str:
        """Return the highest severity level across all recorded findings."""
        if not self.findings:
            return "ok"
        return max(self.findings, key=lambda f: _SEVERITY_ORDER.get(f.severity, 0)).severity

    @property
    def is_healthy(self) -> bool:
        """Return True when no finding is 'error' or 'critical'."""
        return _SEVERITY_ORDER.get(self.worst_severity, 0) < _SEVERITY_ORDER["error"]

    def count_by_severity(self) -> Dict[str, int]:
        """Count findings grouped by severity label."""
        counts: Dict[str, int] = {}
        for item in self.findings:
            counts[item.severity] = counts.get(item.severity, 0) + 1
        return counts


DIAGNOSTIC_MODULES: Dict[str, str] = {
    "health_checks": "bpe.diagnostics.health_checks",
    "stationarity_report": "bpe.diagnostics.stationarity_report",
    "collinearity_check": "bpe.diagnostics.collinearity_check",
    "missingness_audit": "bpe.diagnostics.missingness_audit",
    "skew_kurtosis": "bpe.diagnostics.skew_kurtosis",
    "latency_profiler": "bpe.diagnostics.latency_profiler",
    "env_report": "bpe.diagnostics.env_report",
}


def list_diagnostics() -> List[str]:
    """Return sorted list of available diagnostic module keys."""
    return sorted(DIAGNOSTIC_MODULES)


__all__ = [
    "DIAGNOSTIC_MODULES",
    "DiagnosticBundle",
    "DiagnosticFinding",
    "list_diagnostics",
]
