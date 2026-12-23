"""Strongly typed configuration management for the Business Prediction Engine.

Supports loading immutable, validated configuration objects from defaults,
JSON configuration files, ``.env`` files, and ``BPE_*`` environment variables.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Mapping

ENV_PREFIX = "BPE_"
_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})


class Environment(str, Enum):
    """Deployment environment classification."""

    DEVELOPMENT = "development"
    TESTING = "testing"
    STAGING = "staging"
    PRODUCTION = "production"

    @classmethod
    def parse(cls, value: str | Environment) -> Environment:
        """Parse an environment string case-insensitively."""
        if isinstance(value, cls):
            return value
        normalized = value.strip().lower()
        aliases = {
            "dev": cls.DEVELOPMENT,
            "local": cls.DEVELOPMENT,
            "test": cls.TESTING,
            "stage": cls.STAGING,
            "prod": cls.PRODUCTION,
        }
        if normalized in aliases:
            return aliases[normalized]
        try:
            return cls(normalized)
        except ValueError as exc:
            valid = ", ".join(item.value for item in cls)
            raise ValueError(f"Invalid environment {value!r}; expected one of: {valid}") from exc


def _parse_bool(raw: str | bool, name: str) -> bool:
    if isinstance(raw, bool):
        return raw
    lowered = raw.strip().lower()
    if lowered in _TRUE_VALUES:
        return True
    if lowered in _FALSE_VALUES:
        return False
    raise ValueError(f"Invalid boolean value for {name}: {raw!r}")


def _parse_int(raw: str | int, name: str, *, minimum: int | None = None) -> int:
    value = int(raw)
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _parse_float(
    raw: str | float,
    name: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    value = float(raw)
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {value}")
    return value


@dataclass(frozen=True, slots=True)
class LoggingConfig:
    """Logging format and verbosity settings."""

    level: str = "INFO"
    json_format: bool = True
    include_caller: bool = False
    redact_keys: tuple[str, ...] = ("password", "secret", "token", "api_key")

    def __post_init__(self) -> None:
        valid_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = self.level.upper()
        if upper not in valid_levels:
            raise ValueError(f"Invalid log level {self.level!r}; expected one of {valid_levels}")
        object.__setattr__(self, "level", upper)


@dataclass(frozen=True, slots=True)
class CacheConfig:
    """In-memory and artifact cache parameters."""

    enabled: bool = True
    max_entries: int = 512
    ttl_seconds: float = 300.0
    namespace: str = "bpe"

    def __post_init__(self) -> None:
        if self.max_entries < 1:
            raise ValueError(f"cache.max_entries must be >= 1, got {self.max_entries}")
        if self.ttl_seconds < 0:
            raise ValueError(f"cache.ttl_seconds must be >= 0, got {self.ttl_seconds}")


@dataclass(frozen=True, slots=True)
class DataConfig:
    """Data ingestion and quality-gate defaults."""

    data_dir: str = "./data"
    default_date_column: str = "date"
    default_target_column: str = "value"
    max_missing_ratio: float = 0.25
    strict_schema: bool = True
    encoding: str = "utf-8"

    def __post_init__(self) -> None:
        if not 0.0 <= self.max_missing_ratio <= 1.0:
            raise ValueError(
                f"data.max_missing_ratio must be in [0, 1], got {self.max_missing_ratio}"
            )
        if not self.default_date_column:
            raise ValueError("data.default_date_column must not be empty")
        if not self.default_target_column:
            raise ValueError("data.default_target_column must not be empty")


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """Forecasting model training and inference defaults."""

    default_horizon: int = 12
    confidence_level: float = 0.95
    random_seed: int = 42
    max_train_rows: int = 250_000
    artifact_dir: str = "./artifacts"
    enable_telemetry: bool = True

    def __post_init__(self) -> None:
        if self.default_horizon < 1:
            raise ValueError(f"model.default_horizon must be >= 1, got {self.default_horizon}")
        if not 0.5 <= self.confidence_level < 1.0:
            raise ValueError(
                f"model.confidence_level must be in [0.5, 1.0), got {self.confidence_level}"
            )
        if self.max_train_rows < 10:
            raise ValueError(f"model.max_train_rows must be >= 10, got {self.max_train_rows}")


@dataclass(frozen=True, slots=True)
class APIConfig:
    """HTTP service binding and operational limits."""

    host: str = "127.0.0.1"
    port: int = 8000
    workers: int = 1
    request_timeout_seconds: float = 30.0
    api_key: str | None = None
    cors_origins: tuple[str, ...] = ("http://localhost:3000",)

    def __post_init__(self) -> None:
        if not 1 <= self.port <= 65535:
            raise ValueError(f"api.port must be in [1, 65535], got {self.port}")
        if self.workers < 1:
            raise ValueError(f"api.workers must be >= 1, got {self.workers}")
        if self.request_timeout_seconds <= 0:
            raise ValueError("api.request_timeout_seconds must be > 0")


@dataclass(frozen=True, slots=True)
class Settings:
    """Top-level immutable configuration container for ``bpe``."""

    app_name: str = "bpe"
    env: Environment = Environment.DEVELOPMENT
    debug: bool = False
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    api: APIConfig = field(default_factory=APIConfig)

    def to_dict(self, *, redact_secrets: bool = True) -> dict[str, Any]:
        """Serialize settings to a plain JSON-compatible dictionary."""
        raw = asdict(self)
        raw["env"] = self.env.value
        if redact_secrets and raw["api"]["api_key"]:
            raw["api"]["api_key"] = "***REDACTED***"
        return raw

    def ensure_directories(self) -> None:
        """Create configured data and model artifact directories if missing."""
        Path(self.data.data_dir).mkdir(parents=True, exist_ok=True)
        Path(self.model.artifact_dir).mkdir(parents=True, exist_ok=True)

    @property
    def is_production(self) -> bool:
        """Return True when running in the production environment."""
        return self.env is Environment.PRODUCTION


def parse_dotenv(path: str | Path) -> dict[str, str]:
    """Parse a simple ``KEY=VALUE`` ``.env`` file without third-party packages."""
    values: dict[str, str] = {}
    file_path = Path(path)
    if not file_path.exists():
        return values
    for line in file_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        if stripped.startswith("export "):
            stripped = stripped[7:].strip()
        key, val = stripped.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
            val = val[1:-1]
        if key:
            values[key] = val
    return values


def load_settings(
    *,
    config_file: str | Path | None = None,
    dotenv_file: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
    prefix: str = ENV_PREFIX,
) -> Settings:
    """Build ``Settings`` from defaults, optional JSON file, ``.env``, and environment.

    Precedence (lowest to highest): defaults < JSON file < ``.env`` < ``environ``.
    """
    file_data: dict[str, Any] = {}
    if config_file is not None:
        cfg_path = Path(config_file)
        if not cfg_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {cfg_path}")
        loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError("Configuration JSON root must be an object")
        file_data = loaded

    merged_env: dict[str, str] = {}
    if dotenv_file is not None:
        merged_env.update(parse_dotenv(dotenv_file))
    merged_env.update(dict(os.environ if environ is None else environ))

    def _get(env_suffix: str, section: str | None, key: str, default: Any) -> Any:
        env_key = f"{prefix}{env_suffix}"
        if env_key in merged_env:
            return merged_env[env_key]
        if section is not None:
            sec = file_data.get(section, {})
            if isinstance(sec, dict) and key in sec:
                return sec[key]
        elif key in file_data:
            return file_data[key]
        return default

    env = Environment.parse(_get("ENV", None, "env", Environment.DEVELOPMENT))
    debug = _parse_bool(_get("DEBUG", None, "debug", env is Environment.DEVELOPMENT), "DEBUG")

    logging_cfg = LoggingConfig(
        level=str(_get("LOG_LEVEL", "logging", "level", "INFO")),
        json_format=_parse_bool(
            _get("LOG_JSON", "logging", "json_format", True), "LOG_JSON"
        ),
        include_caller=_parse_bool(
            _get("LOG_CALLER", "logging", "include_caller", False), "LOG_CALLER"
        ),
    )
    cache_cfg = CacheConfig(
        enabled=_parse_bool(_get("CACHE_ENABLED", "cache", "enabled", True), "CACHE_ENABLED"),
        max_entries=_parse_int(
            _get("CACHE_MAX_ENTRIES", "cache", "max_entries", 512),
            "CACHE_MAX_ENTRIES",
            minimum=1,
        ),
        ttl_seconds=_parse_float(
            _get("CACHE_TTL_SECONDS", "cache", "ttl_seconds", 300.0),
            "CACHE_TTL_SECONDS",
            minimum=0.0,
        ),
        namespace=str(_get("CACHE_NAMESPACE", "cache", "namespace", "bpe")),
    )
    data_cfg = DataConfig(
        data_dir=str(_get("DATA_DIR", "data", "data_dir", "./data")),
        default_date_column=str(
            _get("DATE_COLUMN", "data", "default_date_column", "date")
        ),
        default_target_column=str(
            _get("TARGET_COLUMN", "data", "default_target_column", "value")
        ),
        max_missing_ratio=_parse_float(
            _get("MAX_MISSING_RATIO", "data", "max_missing_ratio", 0.25),
            "MAX_MISSING_RATIO",
            minimum=0.0,
            maximum=1.0,
        ),
        strict_schema=_parse_bool(
            _get("STRICT_SCHEMA", "data", "strict_schema", True), "STRICT_SCHEMA"
        ),
        encoding=str(_get("DATA_ENCODING", "data", "encoding", "utf-8")),
    )
    model_cfg = ModelConfig(
        default_horizon=_parse_int(
            _get("DEFAULT_HORIZON", "model", "default_horizon", 12),
            "DEFAULT_HORIZON",
            minimum=1,
        ),
        confidence_level=_parse_float(
            _get("CONFIDENCE_LEVEL", "model", "confidence_level", 0.95),
            "CONFIDENCE_LEVEL",
            minimum=0.5,
            maximum=0.9999,
        ),
        random_seed=_parse_int(
            _get("RANDOM_SEED", "model", "random_seed", 42), "RANDOM_SEED"
        ),
        max_train_rows=_parse_int(
            _get("MAX_TRAIN_ROWS", "model", "max_train_rows", 250_000),
            "MAX_TRAIN_ROWS",
            minimum=10,
        ),
        artifact_dir=str(_get("ARTIFACT_DIR", "model", "artifact_dir", "./artifacts")),
        enable_telemetry=_parse_bool(
            _get("ENABLE_TELEMETRY", "model", "enable_telemetry", True),
            "ENABLE_TELEMETRY",
        ),
    )

    raw_origins = _get("API_CORS_ORIGINS", "api", "cors_origins", ("http://localhost:3000",))
    if isinstance(raw_origins, str):
        cors_origins = tuple(item.strip() for item in raw_origins.split(",") if item.strip())
    else:
        cors_origins = tuple(str(item) for item in raw_origins)

    api_cfg = APIConfig(
        host=str(_get("API_HOST", "api", "host", "127.0.0.1")),
        port=_parse_int(_get("API_PORT", "api", "port", 8000), "API_PORT", minimum=1),
        workers=_parse_int(_get("API_WORKERS", "api", "workers", 1), "API_WORKERS", minimum=1),
        request_timeout_seconds=_parse_float(
            _get("API_TIMEOUT_SECONDS", "api", "request_timeout_seconds", 30.0),
            "API_TIMEOUT_SECONDS",
            minimum=0.001,
        ),
        api_key=_get("API_KEY", "api", "api_key", None),
        cors_origins=cors_origins,
    )

    return Settings(
        app_name=str(_get("APP_NAME", None, "app_name", "bpe")),
        env=env,
        debug=debug,
        logging=logging_cfg,
        cache=cache_cfg,
        data=data_cfg,
        model=model_cfg,
        api=api_cfg,
    )
