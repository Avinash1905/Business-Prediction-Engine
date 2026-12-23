"""Generic plugin registry and dependency-injection container for ``bpe``."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Generic, Iterator, Sequence, TypeVar

from bpe.core.exceptions import RegistryError

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class PluginSpec(Generic[T]):
    """Metadata descriptor stored alongside each registered plugin factory."""

    name: str
    target: T
    description: str = ""
    version: str = "1.0.0"
    aliases: tuple[str, ...] = ()
    tags: frozenset[str] = field(default_factory=frozenset)


class PluginRegistry(Generic[T]):
    """Thread-safe registry mapping canonical names and aliases to plugins."""

    def __init__(self, namespace: str) -> None:
        self.namespace = namespace
        self._lock = threading.RLock()
        self._entries: dict[str, PluginSpec[T]] = {}
        self._aliases: dict[str, str] = {}

    def register(
        self,
        name: str,
        target: T | None = None,
        *,
        description: str = "",
        version: str = "1.0.0",
        aliases: Sequence[str] = (),
        tags: Sequence[str] = (),
        override: bool = False,
    ) -> Any:
        """Register a plugin directly or as a decorator.

        Usage::

            @registry.register("ets", aliases=("holt_winters",))
            class ETSForecaster: ...
        """
        canonical = name.strip().lower()
        if not canonical:
            raise RegistryError(f"[{self.namespace}] Plugin name must not be empty")

        def _commit(obj: T) -> T:
            norm_aliases = tuple(a.strip().lower() for a in aliases if a.strip())
            doc_lines = (getattr(obj, "__doc__", "") or "").strip().splitlines()
            resolved_desc = description or (doc_lines[0] if doc_lines else "")
            spec = PluginSpec(
                name=canonical,
                target=obj,
                description=resolved_desc,
                version=version,
                aliases=norm_aliases,
                tags=frozenset(t.strip().lower() for t in tags if t.strip()),
            )
            with self._lock:
                if canonical in self._entries and not override:
                    raise RegistryError(
                        f"[{self.namespace}] Plugin {canonical!r} is already registered",
                        context={"namespace": self.namespace, "name": canonical},
                    )
                for alias in norm_aliases:
                    existing = self._aliases.get(alias)
                    if existing and existing != canonical and not override:
                        raise RegistryError(
                            f"[{self.namespace}] Alias {alias!r} already bound to {existing!r}",
                            context={"namespace": self.namespace, "alias": alias},
                        )
                    self._aliases[alias] = canonical
                self._entries[canonical] = spec
            return obj

        if target is not None:
            return _commit(target)
        return _commit

    def resolve_name(self, name: str) -> str:
        """Resolve a plugin name or alias to its canonical registered key."""
        key = name.strip().lower()
        with self._lock:
            if key in self._entries:
                return key
            if key in self._aliases:
                return self._aliases[key]
        raise RegistryError(
            f"[{self.namespace}] Unknown plugin: {name!r}",
            context={"namespace": self.namespace, "name": name, "available": self.names()},
        )

    def get_spec(self, name: str) -> PluginSpec[T]:
        canonical = self.resolve_name(name)
        with self._lock:
            return self._entries[canonical]

    def get(self, name: str) -> T:
        return self.get_spec(name).target

    def create(self, name: str, *args: Any, **kwargs: Any) -> Any:
        """Instantiate or invoke a registered plugin factory."""
        factory = self.get(name)
        if not callable(factory):
            raise RegistryError(
                f"[{self.namespace}] Plugin {name!r} is not callable",
                context={"namespace": self.namespace, "name": name},
            )
        return factory(*args, **kwargs)

    def unregister(self, name: str) -> None:
        key = name.strip().lower()
        with self._lock:
            spec = self._entries.pop(key, None)
            if spec is not None:
                for alias in spec.aliases:
                    if self._aliases.get(alias) == key:
                        self._aliases.pop(alias, None)

    def names(self, *, tag: str | None = None) -> list[str]:
        with self._lock:
            if tag is None:
                return sorted(self._entries.keys())
            norm_tag = tag.strip().lower()
            return sorted(k for k, spec in self._entries.items() if norm_tag in spec.tags)

    def specs(self) -> list[PluginSpec[T]]:
        with self._lock:
            return [self._entries[k] for k in sorted(self._entries.keys())]

    def __contains__(self, name: object) -> bool:
        if not isinstance(name, str):
            return False
        key = name.strip().lower()
        with self._lock:
            return key in self._entries or key in self._aliases

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def __iter__(self) -> Iterator[str]:
        return iter(self.names())


class ServiceContainer:
    """Lightweight dependency-injection container supporting singletons and factories."""

    def __init__(self, *, parent: ServiceContainer | None = None) -> None:
        self._parent = parent
        self._lock = threading.RLock()
        self._instances: dict[Any, Any] = {}
        self._singletons: dict[Any, Callable[[ServiceContainer], Any]] = {}
        self._transients: dict[Any, Callable[[ServiceContainer], Any]] = {}

    def register_instance(self, key: Any, instance: Any) -> ServiceContainer:
        with self._lock:
            self._instances[key] = instance
            self._singletons.pop(key, None)
            self._transients.pop(key, None)
        return self

    def register_singleton(
        self,
        key: Any,
        factory: Callable[[ServiceContainer], Any],
    ) -> ServiceContainer:
        with self._lock:
            self._singletons[key] = factory
            self._instances.pop(key, None)
            self._transients.pop(key, None)
        return self

    def register_transient(
        self,
        key: Any,
        factory: Callable[[ServiceContainer], Any],
    ) -> ServiceContainer:
        with self._lock:
            self._transients[key] = factory
            self._instances.pop(key, None)
            self._singletons.pop(key, None)
        return self

    def resolve(self, key: Any) -> Any:
        with self._lock:
            if key in self._instances:
                return self._instances[key]
            if key in self._singletons:
                instance = self._singletons[key](self)
                self._instances[key] = instance
                return instance
            if key in self._transients:
                return self._transients[key](self)
        if self._parent is not None:
            return self._parent.resolve(key)
        raise RegistryError(f"Service not registered: {key!r}", context={"service": str(key)})

    def try_resolve(self, key: Any, default: Any = None) -> Any:
        try:
            return self.resolve(key)
        except RegistryError:
            return default

    def create_scope(self) -> ServiceContainer:
        """Create a child container inheriting parent registrations."""
        return ServiceContainer(parent=self)

    def has(self, key: Any) -> bool:
        with self._lock:
            if key in self._instances or key in self._singletons or key in self._transients:
                return True
        return self._parent.has(key) if self._parent is not None else False


model_registry: PluginRegistry[type[Any]] = PluginRegistry("models")
connector_registry: PluginRegistry[type[Any]] = PluginRegistry("connectors")
metric_registry: PluginRegistry[Callable[..., float]] = PluginRegistry("metrics")

__all__ = [
    "PluginRegistry",
    "PluginSpec",
    "ServiceContainer",
    "connector_registry",
    "metric_registry",
    "model_registry",
]
