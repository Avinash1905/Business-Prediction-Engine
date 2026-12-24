"""Runtime liveness and readiness health check framework for bpe services."""

from __future__ import annotations

import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class HealthCheckResult:
    """Result returned by a single health probe."""

    name: str
    status: str  # "pass", "warn", "fail"
    latency_ms: float
    detail: str = ""


@dataclass
class HealthReport:
    """Aggregated readiness report across all registered probes."""

    overall_status: str
    checks: List[HealthCheckResult] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        """Serialize report into a JSON-ready HTTP health response body."""
        return {
            "status": self.overall_status,
            "checks": [
                {
                    "name": c.name,
                    "status": c.status,
                    "latency_ms": round(c.latency_ms, 3),
                    "detail": c.detail,
                }
                for c in self.checks
            ],
        }


ProbeFn = Callable[[], Tuple[str, str]]


def run_health_checks(probes: Sequence[Tuple[str, ProbeFn]]) -> HealthReport:
    """Execute named health probe callables and aggregate overall status."""
    results: List[HealthCheckResult] = []
    has_fail = False
    has_warn = False

    for name, fn in probes:
        start = time.perf_counter()
        try:
            status, detail = fn()
        except Exception as exc:  # noqa: BLE001 - health check must capture probe failures
            status, detail = "fail", f"{type(exc).__name__}: {exc}"
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        if status == "fail":
            has_fail = True
        elif status == "warn":
            has_warn = True
        results.append(HealthCheckResult(name=name, status=status, latency_ms=elapsed_ms, detail=detail))

    overall = "unhealthy" if has_fail else ("degraded" if has_warn else "healthy")
    return HealthReport(overall_status=overall, checks=results)


def make_disk_space_probe(path: str | Path, min_free_mb: float = 256.0) -> ProbeFn:
    """Create a probe verifying free disk space exceeds min_free_mb."""

    def _probe() -> Tuple[str, str]:
        usage = shutil.disk_usage(Path(path))
        free_mb = usage.free / (1024.0 * 1024.0)
        if free_mb < min_free_mb:
            return "fail", f"Free disk {free_mb:.1f}MB below {min_free_mb:.1f}MB"
        if free_mb < min_free_mb * 2.0:
            return "warn", f"Low disk headroom: {free_mb:.1f}MB free"
        return "pass", f"{free_mb:.1f}MB free"

    return _probe


def make_directory_writable_probe(path: str | Path) -> ProbeFn:
    """Create a probe checking that a runtime directory exists and is writable."""

    def _probe() -> Tuple[str, str]:
        target = Path(path)
        if not target.exists():
            return "fail", f"Directory does not exist: {target}"
        if not target.is_dir():
            return "fail", f"Path is not a directory: {target}"
        if not os.access(target, os.W_OK):
            return "fail", f"Directory is not writable: {target}"
        return "pass", f"Writable: {target}"

    return _probe


def make_env_var_probe(required_vars: Sequence[str]) -> ProbeFn:
    """Create a probe ensuring required environment variables are populated."""

    def _probe() -> Tuple[str, str]:
        missing = [var for var in required_vars if not os.environ.get(var)]
        if missing:
            return "fail", f"Missing env vars: {', '.join(missing)}"
        return "pass", f"All {len(required_vars)} env vars set"

    return _probe
