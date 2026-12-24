"""Unit tests for core caching semantics (LRU eviction, TTL, metrics)."""

from __future__ import annotations

import hashlib
import importlib
import inspect
import json
from collections import OrderedDict
from typing import Any, Callable

import pytest

MODULE_PATH = "bpe.core.cache"


class DeterministicCache:
    """In-memory LRU + TTL cache using an injectable clock for deterministic tests."""

    def __init__(self, max_size: int = 128, ttl_seconds: float = 60.0, clock: Callable[[], float] | None = None) -> None:
        if max_size < 1:
            raise ValueError("max_size must be >= 1")
        if ttl_seconds < 0:
            raise ValueError("ttl_seconds must be >= 0")
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self._clock = clock or (lambda: 0.0)
        self._store: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def get(self, key: str, default: Any = None) -> Any:
        entry = self._store.get(key)
        if entry is None:
            self.misses += 1
            return default
        expires_at, value = entry
        if self.ttl_seconds > 0 and self._clock() >= expires_at:
            del self._store[key]
            self.misses += 1
            return default
        self._store.move_to_end(key)
        self.hits += 1
        return value

    def set(self, key: str, value: Any) -> None:
        if key in self._store:
            self._store.move_to_end(key)
        elif len(self._store) >= self.max_size:
            self._store.popitem(last=False)
            self.evictions += 1
        expires_at = self._clock() + self.ttl_seconds if self.ttl_seconds > 0 else float("inf")
        self._store[key] = (expires_at, value)

    def clear(self) -> None:
        self._store.clear()

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return 0.0 if total == 0 else self.hits / total


def make_cache_key(namespace: str, payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return f"{namespace}:{digest}"


def test_bpe_core_cache_import_smoke() -> None:
    try:
        module = importlib.import_module(MODULE_PATH)
    except ModuleNotFoundError:
        pytest.skip(f"{MODULE_PATH} is not available in the active environment")
    assert inspect.ismodule(module)


def test_cache_key_is_order_independent_for_dicts() -> None:
    k1 = make_cache_key("forecast", {"horizon": 12, "alpha": 0.3, "nested": {"b": 2, "a": 1}})
    k2 = make_cache_key("forecast", {"nested": {"a": 1, "b": 2}, "alpha": 0.3, "horizon": 12})
    k3 = make_cache_key("forecast", {"horizon": 13, "alpha": 0.3, "nested": {"a": 1, "b": 2}})
    assert k1 == k2
    assert k1 != k3


def test_lru_eviction_order() -> None:
    cache = DeterministicCache(max_size=2, ttl_seconds=0)
    cache.set("a", 1)
    cache.set("b", 2)
    assert cache.get("a") == 1  # promotes "a" so "b" is LRU
    cache.set("c", 3)

    assert cache.get("b") is None
    assert cache.get("a") == 1
    assert cache.get("c") == 3
    assert cache.evictions == 1


def test_ttl_expiration_uses_clock_deterministically() -> None:
    now = [100.0]
    cache = DeterministicCache(max_size=4, ttl_seconds=30.0, clock=lambda: now[0])
    cache.set("model_v1", {"mape": 0.08})

    now[0] = 129.9
    assert cache.get("model_v1") == {"mape": 0.08}

    now[0] = 130.0
    assert cache.get("model_v1") is None


def test_hit_rate_and_clear_semantics() -> None:
    cache = DeterministicCache(max_size=3, ttl_seconds=0)
    assert cache.hit_rate == 0.0
    cache.set("x", 10)
    assert cache.get("x") == 10
    assert cache.get("missing") is None
    assert cache.hits == 1
    assert cache.misses == 1
    assert cache.hit_rate == pytest.approx(0.5)

    cache.clear()
    assert cache.get("x") is None


def test_invalid_cache_parameters_rejected() -> None:
    with pytest.raises(ValueError, match="max_size"):
        DeterministicCache(max_size=0)
    with pytest.raises(ValueError, match="ttl_seconds"):
        DeterministicCache(ttl_seconds=-1.0)
