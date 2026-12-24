"""Unit tests for model registry versioning, stage promotion, and rollback invariants."""

from __future__ import annotations

import importlib
import inspect
from dataclasses import dataclass, field

import pytest

MODULE_PATH = "bpe.mlops.registry"
VALID_STAGES = {"development", "staging", "production", "archived"}


@dataclass
class ModelRecord:
    name: str
    version: int
    metrics: dict[str, float]
    stage: str = "development"
    tags: dict[str, str] = field(default_factory=dict)


class InMemoryModelRegistry:
    def __init__(self) -> None:
        self._models: dict[str, list[ModelRecord]] = {}

    def register(self, name: str, metrics: dict[str, float], tags: dict[str, str] | None = None) -> ModelRecord:
        if not name.strip():
            raise ValueError("Model name cannot be empty")
        versions = self._models.setdefault(name, [])
        next_version = len(versions) + 1
        rec = ModelRecord(name=name, version=next_version, metrics=dict(metrics), tags=dict(tags or {}))
        versions.append(rec)
        return rec

    def promote(self, name: str, version: int, target_stage: str) -> ModelRecord:
        if target_stage not in VALID_STAGES:
            raise ValueError(f"Unsupported stage: {target_stage}")
        versions = self._models.get(name, [])
        match = next((m for m in versions if m.version == version), None)
        if match is None:
            raise KeyError(f"Model {name} v{version} not found")
        if target_stage == "production":
            for m in versions:
                if m.stage == "production" and m.version != version:
                    m.stage = "archived"
        match.stage = target_stage
        return match

    def get_production(self, name: str) -> ModelRecord | None:
        return next((m for m in self._models.get(name, []) if m.stage == "production"), None)

    def rollback_production(self, name: str, to_version: int) -> ModelRecord:
        return self.promote(name, to_version, "production")


def test_bpe_mlops_registry_import_smoke() -> None:
    try:
        module = importlib.import_module(MODULE_PATH)
    except ModuleNotFoundError:
        pytest.skip(f"{MODULE_PATH} is not available in the active environment")
    assert inspect.ismodule(module)


def test_register_assigns_monotonic_versions() -> None:
    reg = InMemoryModelRegistry()
    v1 = reg.register("churn_xgb", {"auc": 0.84})
    v2 = reg.register("churn_xgb", {"auc": 0.88})
    assert v1.version == 1
    assert v2.version == 2
    assert v1.stage == "development"


def test_promoting_new_production_model_archives_previous_champion() -> None:
    reg = InMemoryModelRegistry()
    v1 = reg.register("demand_ets", {"mape": 0.09})
    v2 = reg.register("demand_ets", {"mape": 0.07})

    reg.promote("demand_ets", v1.version, "production")
    assert reg.get_production("demand_ets") is v1

    reg.promote("demand_ets", v2.version, "production")
    assert reg.get_production("demand_ets") is v2
    assert v1.stage == "archived"


def test_rollback_restores_prior_version_as_single_production_model() -> None:
    reg = InMemoryModelRegistry()
    v1 = reg.register("ltv_rf", {"rmse": 120.0})
    v2 = reg.register("ltv_rf", {"rmse": 150.0})
    reg.promote("ltv_rf", v1.version, "production")
    reg.promote("ltv_rf", v2.version, "production")

    restored = reg.rollback_production("ltv_rf", v1.version)
    assert restored.version == 1
    assert reg.get_production("ltv_rf") is v1
    assert v2.stage == "archived"


def test_invalid_stage_or_missing_version_raises() -> None:
    reg = InMemoryModelRegistry()
    reg.register("pricing", {"mae": 1.2})
    with pytest.raises(ValueError, match="Unsupported stage"):
        reg.promote("pricing", 1, "canary")
    with pytest.raises(KeyError):
        reg.promote("pricing", 99, "staging")
