"""Thread-safe LRU/TTL cache and deterministic content hashing utilities."""

from __future__ import annotations

import functools
import hashlib
import json
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Generic, TypeVar

K = TypeVar("K")
V = TypeVar("V")
F = TypeVar("F", bound=Callable[..., Any])


@dataclass(slots=True)
class CacheStats:
    """Operational telemetry snapshot for an ``LRUTTLCache`` instance."""

    hits: int = 0
    misses: int = 0
    evictions: int = 0
    expirations: int = 0
    size: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


@dataclass(slots=True)
class _Entry(Generic[V]):
    value: V
    expires_at: float | None


class LRUTTLCache(Generic[K, V]):
    """Bounded least-recently-used cache with optional per-entry TTL expiration."""

    def __init__(
        self,
        max_size: int = 512,
        *,
        default_ttl: float | None = 300.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_size < 1:
            raise ValueError(f"max_size must be >= 1, got {max_size}")
        if default_ttl is not None and default_ttl < 0:
            raise ValueError(f"default_ttl must be >= 0, got {default_ttl}")
        self._max_size = max_size
        self._default_ttl = default_ttl
        self._clock = clock
        self._lock = threading.RLock()
        self._data: OrderedDict[K, _Entry[V]] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._expirations = 0

    def _is_expired(self, entry: _Entry[V], now: float) -> bool:
        return entry.expires_at is not None and now >= entry.expires_at

    def get(self, key: K, default: V | None = None) -> V | None:
        """Retrieve ``key`` if present and unexpired, refreshing its LRU position."""
        now = self._clock()
        with self._lock:
            entry = self._data.get(key)
            if entry is None:
                self._misses += 1
                return default
            if self._is_expired(entry, now):
                self._data.pop(key, None)
                self._expirations += 1
                self._misses += 1
                return default
            self._data.move_to_end(key)
            self._hits += 1
            return entry.value

    def set(self, key: K, value: V, *, ttl: float | None = None) -> None:
        """Insert or update ``key`` with an optional TTL override in seconds."""
        effective_ttl = self._default_ttl if ttl is None else ttl
        if effective_ttl is not None and effective_ttl < 0:
            raise ValueError(f"ttl must be >= 0, got {effective_ttl}")
        expires_at = None if effective_ttl is None or effective_ttl == 0 else self._clock() + effective_ttl
        with self._lock:
            if key in self._data:
                self._data[key] = _Entry(value=value, expires_at=expires_at)
                self._data.move_to_end(key)
                return
            self._prune_expired_locked(self._clock())
            while len(self._data) >= self._max_size:
                self._data.popitem(last=False)
                self._evictions += 1
            self._data[key] = _Entry(value=value, expires_at=expires_at)

    def get_or_set(self, key: K, factory: Callable[[], V], *, ttl: float | None = None) -> V:
        """Fetch ``key`` or compute and store ``factory()`` on cache miss."""
        sentinel = object()
        existing = self.get(key, default=sentinel)  # type: ignore[arg-type]
        if existing is not sentinel:
            return existing  # type: ignore[return-value]
        value = factory()
        self.set(key, value, ttl=ttl)
        return value

    def delete(self, key: K) -> bool:
        with self._lock:
            return self._data.pop(key, None) is not None

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def _prune_expired_locked(self, now: float) -> int:
        expired_keys = [k for k, entry in self._data.items() if self._is_expired(entry, now)]
        for key in expired_keys:
            self._data.pop(key, None)
        self._expirations += len(expired_keys)
        return len(expired_keys)

    def prune_expired(self) -> int:
        """Eagerly remove all expired entries and return the number purged."""
        with self._lock:
            return self._prune_expired_locked(self._clock())

    def stats(self) -> CacheStats:
        with self._lock:
            return CacheStats(
                hits=self._hits,
                misses=self._misses,
                evictions=self._evictions,
                expirations=self._expirations,
                size=len(self._data),
            )

    def __contains__(self, key: object) -> bool:
        with self._lock:
            entry = self._data.get(key)  # type: ignore[arg-type]
            if entry is None:
                return False
            if self._is_expired(entry, self._clock()):
                self._data.pop(key, None)  # type: ignore[arg-type]
                self._expirations += 1
                return False
            return True

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)


def stable_json_dumps(value: Any) -> str:
    """Serialize arbitrary Python structures deterministically for hashing."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=repr, ensure_ascii=True)


def compute_content_hash(payload: Any, *, algorithm: str = "sha256", truncate: int | None = None) -> str:
    """Compute a deterministic hex digest for bytes, strings, or JSON-like objects."""
    if isinstance(payload, bytes):
        raw = payload
    elif isinstance(payload, str):
        raw = payload.encode("utf-8")
    else:
        raw = stable_json_dumps(payload).encode("utf-8")
    digest = hashlib.new(algorithm, raw).hexdigest()
    return digest[:truncate] if truncate is not None else digest


def hash_file(path: str | Path, *, algorithm: str = "sha256", chunk_size: int = 65536) -> str:
    """Stream a file in fixed chunks and return its cryptographic hex digest."""
    hasher = hashlib.new(algorithm)
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


class FileHashIndex:
    """Lightweight manifest detecting changed or stale input data files."""

    def __init__(self) -> None:
        self._hashes: dict[str, str] = {}

    def record(self, path: str | Path) -> str:
        resolved = str(Path(path).resolve())
        digest = hash_file(resolved)
        self._hashes[resolved] = digest
        return digest

    def has_changed(self, path: str | Path) -> bool:
        resolved = str(Path(path).resolve())
        previous = self._hashes.get(resolved)
        if previous is None:
            return True
        return hash_file(resolved) != previous

    def entries(self) -> dict[str, str]:
        return dict(self._hashes)


def cached(
    cache: LRUTTLCache[str, Any],
    *,
    ttl: float | None = None,
    key_fn: Callable[..., str] | None = None,
) -> Callable[[F], F]:
    """Memoize function calls inside ``cache`` using deterministic content-hash keys."""

    def decorator(func: F) -> F:
        prefix = f"{func.__module__}.{func.__qualname__}"

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            key = key_fn(*args, **kwargs) if key_fn else compute_content_hash([prefix, args, kwargs])
            sentinel = object()
            hit = cache.get(key, default=sentinel)
            if hit is not sentinel:
                return hit
            result = func(*args, **kwargs)
            cache.set(key, result, ttl=ttl)
            return result

        return wrapper  # type: ignore[return-value]

    return decorator


__all__ = [
    "CacheStats",
    "FileHashIndex",
    "LRUTTLCache",
    "cached",
    "compute_content_hash",
    "hash_file",
    "stable_json_dumps",
]
