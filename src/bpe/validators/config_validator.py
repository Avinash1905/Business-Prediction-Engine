"""Validator for bpe pipeline and serving runtime configuration dicts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping


_VALID_ENVS = frozenset({"dev", "staging", "prod"})
_VALID_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR"})


@dataclass(frozen=True)
class ConfigIssue:
    """Single configuration error or warning."""

    key: str
    code: str
    severity: str
    message: str


@dataclass
class ConfigValidationResult:
    """Validation result paired with normalized config defaults."""

    ok: bool
    normalized: Dict[str, Any]
    issues: List[ConfigIssue] = field(default_factory=list)


def _check_positive_int(cfg: Mapping[str, Any], key: str, default: int, issues: List[ConfigIssue]) -> int:
    """Validate integer field > 0, returning default when absent."""
    if key not in cfg:
        return default
    val = cfg[key]
    if not isinstance(val, int) or isinstance(val, bool) or val <= 0:
        issues.append(ConfigIssue(key, "INVALID_INT", "error", f"{key} must be a positive integer"))
        return default
    return val


def validate_config(config: Mapping[str, Any]) -> ConfigValidationResult:
    """Validate runtime configuration and return normalized settings."""
    issues: List[ConfigIssue] = []
    normalized: Dict[str, Any] = dict(config)

    env = str(config.get("env", "dev")).lower()
    if env not in _VALID_ENVS:
        issues.append(ConfigIssue("env", "INVALID_ENV", "error", f"env must be one of {sorted(_VALID_ENVS)}"))
    normalized["env"] = env

    log_level = str(config.get("log_level", "INFO")).upper()
    if log_level not in _VALID_LOG_LEVELS:
        issues.append(ConfigIssue("log_level", "INVALID_LOG_LEVEL", "error", f"Invalid log_level '{log_level}'"))
    normalized["log_level"] = log_level

    normalized["batch_size"] = _check_positive_int(config, "batch_size", 64, issues)
    normalized["request_timeout_s"] = _check_positive_int(config, "request_timeout_s", 30, issues)
    normalized["max_retries"] = _check_positive_int(config, "max_retries", 3, issues)

    artifact_dir = config.get("artifact_dir", "artifacts")
    if not isinstance(artifact_dir, str) or not artifact_dir.strip():
        issues.append(ConfigIssue("artifact_dir", "INVALID_PATH", "error", "artifact_dir must be a non-empty string"))
    normalized["artifact_dir"] = str(artifact_dir)

    drift_threshold = config.get("drift_psi_threshold", 0.20)
    if not isinstance(drift_threshold, (int, float)) or isinstance(drift_threshold, bool) or not (0.01 <= drift_threshold <= 2.0):
        issues.append(ConfigIssue("drift_psi_threshold", "INVALID_THRESHOLD", "error", "drift_psi_threshold must be in [0.01, 2.0]"))
    else:
        normalized["drift_psi_threshold"] = float(drift_threshold)

    random_seed = config.get("random_seed", 42)
    if not isinstance(random_seed, int) or isinstance(random_seed, bool) or random_seed < 0:
        issues.append(ConfigIssue("random_seed", "INVALID_SEED", "error", "random_seed must be a non-negative integer"))
    normalized["random_seed"] = random_seed

    if env == "prod" and log_level == "DEBUG":
        issues.append(ConfigIssue("log_level", "PROD_DEBUG_LOGGING", "warning", "DEBUG logging is noisy in production"))
    if env == "prod" and not config.get("enable_metrics", True):
        issues.append(ConfigIssue("enable_metrics", "METRICS_DISABLED", "warning", "Metrics should stay enabled in prod"))
    if env == "prod" and config.get("allow_unsigned_models", False):
        issues.append(ConfigIssue("allow_unsigned_models", "UNSIGNED_MODELS_PROD", "error", "Unsigned models blocked in prod"))

    has_error = any(item.severity == "error" for item in issues)
    return ConfigValidationResult(ok=not has_error, normalized=normalized, issues=issues)
