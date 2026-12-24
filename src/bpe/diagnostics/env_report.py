"""Runtime environment snapshot builder for reproducible bug reports."""

from __future__ import annotations

import importlib.metadata
import os
import platform
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Sequence


_DEFAULT_PACKAGES: tuple[str, ...] = (
    "numpy",
    "pandas",
    "scikit-learn",
    "scipy",
    "pytest",
    "pydantic",
)

_SECRET_SUBSTRINGS: tuple[str, ...] = ("KEY", "SECRET", "TOKEN", "PASSWORD", "CREDENTIAL")


@dataclass(frozen=True)
class EnvironmentReport:
    """Safe, sanitized runtime snapshot suitable for logs and issue reports."""

    timestamp_utc: str
    python_version: str
    python_implementation: str
    platform_system: str
    platform_release: str
    architecture: str
    cpu_count: int
    cwd: str
    package_versions: Dict[str, str] = field(default_factory=dict)
    selected_env: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        """Convert report to a JSON-serializable dictionary."""
        return asdict(self)


def _lookup_package_version(name: str) -> str:
    """Return installed distribution version or 'not_installed'."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not_installed"


def _mask_if_sensitive(key: str, value: str) -> str:
    """Redact environment values whose key looks credential-related."""
    upper = key.upper()
    if any(token in upper for token in _SECRET_SUBSTRINGS):
        return "***REDACTED***"
    return value


def collect_env_report(
    packages: Sequence[str] = _DEFAULT_PACKAGES,
    env_prefixes: Sequence[str] = ("BPE_", "PYTHON", "TZ"),
) -> EnvironmentReport:
    """Collect a sanitized snapshot of interpreter, OS, packages, and env flags."""
    pkg_versions = {name: _lookup_package_version(name) for name in sorted(packages)}
    filtered_env: Dict[str, str] = {}
    for key in sorted(os.environ):
        if any(key.startswith(prefix) for prefix in env_prefixes):
            filtered_env[key] = _mask_if_sensitive(key, os.environ[key])

    return EnvironmentReport(
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        python_version=sys.version.split()[0],
        python_implementation=platform.python_implementation(),
        platform_system=platform.system(),
        platform_release=platform.release(),
        architecture=platform.machine(),
        cpu_count=os.cpu_count() or 1,
        cwd=os.getcwd(),
        package_versions=pkg_versions,
        selected_env=filtered_env,
    )


def format_env_report_text(report: EnvironmentReport) -> str:
    """Render an EnvironmentReport into readable plain text for console logs."""
    lines: List[str] = [
        f"Timestamp: {report.timestamp_utc}",
        f"Python: {report.python_version} ({report.python_implementation})",
        f"OS: {report.platform_system} {report.platform_release} ({report.architecture})",
        f"CPUs: {report.cpu_count}",
        f"CWD: {report.cwd}",
        "Packages:",
    ]
    for pkg, ver in report.package_versions.items():
        lines.append(f"  - {pkg}: {ver}")
    if report.selected_env:
        lines.append("Environment:")
        for key, val in report.selected_env.items():
            lines.append(f"  - {key}={val}")
    return "\n".join(lines) + "\n"
