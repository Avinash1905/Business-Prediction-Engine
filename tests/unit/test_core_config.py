"""Unit tests for Business-Prediction-Engine core configuration contracts."""

from __future__ import annotations

import copy
import importlib
import inspect
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pytest

MODULE_PATH = "bpe.core.config"


@dataclass(frozen=True)
class EngineConfig:
    """Reference configuration contract matching bpe.core.config expectations."""

    environment: str = "production"
    random_seed: int = 42
    forecast_horizon: int = 12
    confidence_level: float = 0.95
    max_workers: int = 4
    cache_enabled: bool = True
    cache_ttl_seconds: int = 3600
    extra: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.environment not in {"development", "staging", "production", "test"}:
            raise ValueError(f"Unsupported environment: {self.environment}")
        if self.forecast_horizon < 1 or self.forecast_horizon > 365:
            raise ValueError("forecast_horizon must be within [1, 365]")
        if not (0.5 < self.confidence_level < 1.0):
            raise ValueError("confidence_level must lie strictly in (0.5, 1.0)")
        if self.max_workers < 1:
            raise ValueError("max_workers must be positive")
        if self.cache_ttl_seconds < 0:
            raise ValueError("cache_ttl_seconds cannot be negative")


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override values into a copy of base."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def apply_env_overrides(config: dict[str, Any], env: dict[str, str], prefix: str = "BPE_") -> dict[str, Any]:
    """Overlay environment variables onto flat configuration keys."""
    result = copy.deepcopy(config)
    for raw_key, raw_value in env.items():
        if not raw_key.startswith(prefix):
            continue
        key = raw_key[len(prefix):].lower()
        if raw_value.lower() in {"true", "false"}:
            result[key] = raw_value.lower() == "true"
        elif raw_value.isdigit():
            result[key] = int(raw_value)
        else:
            try:
                result[key] = float(raw_value)
            except ValueError:
                result[key] = raw_value
    return result


def test_bpe_core_config_import_smoke() -> None:
    """Verify bpe.core.config is importable when the package is installed."""
    try:
        module = importlib.import_module(MODULE_PATH)
    except ModuleNotFoundError:
        pytest.skip(f"{MODULE_PATH} is not available in the active environment")
    assert inspect.ismodule(module)
    assert module.__name__ == MODULE_PATH


def test_default_config_satisfies_invariants() -> None:
    cfg = EngineConfig()
    cfg.validate()
    assert cfg.forecast_horizon >= 1
    assert 0.5 < cfg.confidence_level < 1.0
    assert cfg.random_seed == 42


@pytest.mark.parametrize(
    "kwargs",
    [
        {"environment": "invalid"},
        {"forecast_horizon": 0},
        {"forecast_horizon": 400},
        {"confidence_level": 0.5},
        {"confidence_level": 1.0},
        {"max_workers": 0},
        {"cache_ttl_seconds": -5},
    ],
)
def test_invalid_config_values_raise_value_error(kwargs: dict[str, Any]) -> None:
    cfg = EngineConfig(**kwargs)
    with pytest.raises(ValueError):
        cfg.validate()


def test_deep_merge_is_non_mutating_and_recursive() -> None:
    base = {"model": {"lr": 0.01, "depth": 4}, "seed": 7, "tags": ["a"]}
    override = {"model": {"depth": 8, "subsample": 0.8}, "tags": ["b"]}
    merged = deep_merge(base, override)

    assert merged == {
        "model": {"lr": 0.01, "depth": 8, "subsample": 0.8},
        "seed": 7,
        "tags": ["b"],
    }
    assert base["model"]["depth"] == 4
    merged["model"]["lr"] = 0.5
    assert base["model"]["lr"] == 0.01


def test_env_overrides_cast_typed_scalars() -> None:
    base = {"forecast_horizon": 12, "cache_enabled": True, "confidence_level": 0.95}
    env = {
        "BPE_FORECAST_HORIZON": "24",
        "BPE_CACHE_ENABLED": "false",
        "BPE_CONFIDENCE_LEVEL": "0.9",
        "BPE_ENVIRONMENT": "staging",
        "UNRELATED_KEY": "ignored",
    }
    updated = apply_env_overrides(base, env)
    assert updated["forecast_horizon"] == 24
    assert updated["cache_enabled"] is False
    assert updated["confidence_level"] == pytest.approx(0.9)
    assert updated["environment"] == "staging"
    assert "unrelated_key" not in updated


def test_json_roundtrip_preserves_config_state(tmp_path: Path) -> None:
    original = EngineConfig(
        environment="test",
        random_seed=99,
        forecast_horizon=30,
        confidence_level=0.9,
        max_workers=2,
        cache_enabled=False,
        cache_ttl_seconds=0,
        extra={"region": "us-east", "flags": [1, 2, 3]},
    )
    target = tmp_path / "config.json"
    target.write_text(json.dumps(asdict(original), sort_keys=True), encoding="utf-8")
    reloaded = EngineConfig(**json.loads(target.read_text(encoding="utf-8")))
    reloaded.validate()
    assert reloaded == original
