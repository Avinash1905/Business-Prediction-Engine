"""Structured logging and async-safe correlation context for ``bpe``."""

from __future__ import annotations

import json
import logging
import sys
import time
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any, Iterator, Mapping
from uuid import uuid4

_correlation_id: ContextVar[str | None] = ContextVar("bpe_correlation_id", default=None)
_context_fields: ContextVar[dict[str, Any] | None] = ContextVar("bpe_context_fields", default=None)

_STANDARD_ATTRS = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "thread",
        "threadName",
        "taskName",
    }
)


def get_correlation_id() -> str | None:
    """Return the active correlation ID for the current execution context."""
    return _correlation_id.get()


def get_log_context() -> dict[str, Any]:
    """Return a copy of structured fields bound to the current context."""
    current = _context_fields.get()
    return dict(current) if current else {}


@contextmanager
def correlation_scope(
    correlation_id: str | None = None,
    **fields: Any,
) -> Iterator[str]:
    """Bind a correlation ID and optional structured fields for the duration of a block."""
    cid = correlation_id or get_correlation_id() or uuid4().hex[:16]
    token_id = _correlation_id.set(cid)
    merged = get_log_context()
    merged.update(fields)
    token_fields = _context_fields.set(merged)
    try:
        yield cid
    finally:
        _correlation_id.reset(token_id)
        _context_fields.reset(token_fields)


def _redact_mapping(data: Mapping[str, Any], sensitive_keys: frozenset[str]) -> dict[str, Any]:
    sanitized: dict[str, Any] = {}
    for key, value in data.items():
        if key.lower() in sensitive_keys:
            sanitized[key] = "***REDACTED***"
        elif isinstance(value, Mapping):
            sanitized[key] = _redact_mapping(value, sensitive_keys)
        else:
            sanitized[key] = value
    return sanitized


class RedactFilter(logging.Filter):
    """Logging filter that injects correlation context and masks sensitive keys."""

    def __init__(self, sensitive_keys: tuple[str, ...] = ("password", "secret", "token", "api_key")) -> None:
        super().__init__()
        self._sensitive = frozenset(k.lower() for k in sensitive_keys)

    def filter(self, record: logging.LogRecord) -> bool:
        cid = get_correlation_id()
        if cid and not hasattr(record, "correlation_id"):
            record.correlation_id = cid
        ctx = get_log_context()
        if ctx:
            redacted = _redact_mapping(ctx, self._sensitive)
            for key, value in redacted.items():
                if not hasattr(record, key):
                    setattr(record, key, value)
        for key in list(record.__dict__.keys()):
            if key.lower() in self._sensitive:
                setattr(record, key, "***REDACTED***")
        return True


def _extract_extras(record: logging.LogRecord) -> dict[str, Any]:
    extras: dict[str, Any] = {}
    for key, value in record.__dict__.items():
        if key in _STANDARD_ATTRS or key.startswith("_"):
            continue
        extras[key] = value
    return extras


class JSONFormatter(logging.Formatter):
    """Emit structured single-line JSON log records."""

    def __init__(self, *, include_caller: bool = False) -> None:
        super().__init__()
        self.include_caller = include_caller

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if self.include_caller:
            payload["caller"] = f"{record.module}.{record.funcName}:{record.lineno}"
        extras = _extract_extras(record)
        if extras:
            payload["fields"] = extras
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        if record.stack_info:
            payload["stack_info"] = self.formatStack(record.stack_info)
        return json.dumps(payload, default=str, ensure_ascii=False)


class KeyValueFormatter(logging.Formatter):
    """Emit human-readable ``key=value`` log lines suitable for local consoles."""

    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.fromtimestamp(record.created, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        base = f"{ts} level={record.levelname} logger={record.name} msg={record.getMessage()!r}"
        extras = _extract_extras(record)
        if extras:
            pairs = " ".join(f"{k}={v!r}" for k, v in sorted(extras.items()))
            base = f"{base} {pairs}"
        if record.exc_info:
            base = f"{base}\n{self.formatException(record.exc_info)}"
        return base


class StructuredLogger:
    """Thin wrapper around ``logging.Logger`` accepting structured keyword fields."""

    def __init__(self, logger: logging.Logger) -> None:
        self._logger = logger

    def _log(self, level: int, msg: str, fields: dict[str, Any], exc_info: Any = None) -> None:
        if self._logger.isEnabledFor(level):
            self._logger.log(level, msg, extra=fields, exc_info=exc_info)

    def debug(self, msg: str, **fields: Any) -> None:
        self._log(logging.DEBUG, msg, fields)

    def info(self, msg: str, **fields: Any) -> None:
        self._log(logging.INFO, msg, fields)

    def warning(self, msg: str, **fields: Any) -> None:
        self._log(logging.WARNING, msg, fields)

    def error(self, msg: str, exc_info: Any = None, **fields: Any) -> None:
        self._log(logging.ERROR, msg, fields, exc_info=exc_info)

    def exception(self, msg: str, **fields: Any) -> None:
        self._log(logging.ERROR, msg, fields, exc_info=True)


def configure_logging(
    *,
    level: str = "INFO",
    json_format: bool = True,
    include_caller: bool = False,
    redact_keys: tuple[str, ...] = ("password", "secret", "token", "api_key"),
    stream: Any = None,
) -> logging.Logger:
    """Configure the root ``bpe`` logger with structured formatting and redaction."""
    logger = logging.getLogger("bpe")
    logger.setLevel(level.upper())
    logger.handlers.clear()
    handler = logging.StreamHandler(stream if stream is not None else sys.stdout)
    handler.setLevel(level.upper())
    handler.addFilter(RedactFilter(redact_keys))
    formatter: logging.Formatter = (
        JSONFormatter(include_caller=include_caller) if json_format else KeyValueFormatter()
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.propagate = False
    return logger


def get_logger(name: str = "bpe") -> StructuredLogger:
    """Return a ``StructuredLogger`` scoped under the ``bpe`` namespace."""
    qualified = name if name == "bpe" or name.startswith("bpe.") else f"bpe.{name}"
    return StructuredLogger(logging.getLogger(qualified))


@contextmanager
def log_duration(
    logger: StructuredLogger,
    operation: str,
    **fields: Any,
) -> Iterator[None]:
    """Log the wall-clock duration and outcome of a named operation."""
    start = time.perf_counter()
    try:
        yield
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        logger.error(
            f"{operation} failed",
            operation=operation,
            duration_ms=round(elapsed_ms, 3),
            error_type=type(exc).__name__,
            **fields,
        )
        raise
    else:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        logger.info(
            f"{operation} completed",
            operation=operation,
            duration_ms=round(elapsed_ms, 3),
            **fields,
        )


__all__ = [
    "JSONFormatter",
    "KeyValueFormatter",
    "RedactFilter",
    "StructuredLogger",
    "configure_logging",
    "correlation_scope",
    "get_correlation_id",
    "get_log_context",
    "get_logger",
    "log_duration",
]
