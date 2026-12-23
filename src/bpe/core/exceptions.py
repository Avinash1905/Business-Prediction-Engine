"""Structured exception hierarchy and machine-readable error codes for ``bpe``."""

from __future__ import annotations

from enum import Enum
from typing import Any, Mapping


class ErrorCode(str, Enum):
    """Canonical error codes emitted by Business Prediction Engine components."""

    UNKNOWN = "BPE_0000"
    CONFIG_INVALID = "BPE_1001"
    VALIDATION_FAILED = "BPE_1002"
    SCHEMA_MISMATCH = "BPE_1003"
    RESOURCE_NOT_FOUND = "BPE_1004"
    TIMEOUT = "BPE_1005"

    DATA_INGESTION_FAILED = "BPE_2001"
    DATA_QUALITY_FAILED = "BPE_2002"
    DATA_EMPTY = "BPE_2003"
    TRANSFORM_FAILED = "BPE_2004"
    NOT_FITTED = "BPE_2005"

    MODEL_ERROR = "BPE_3001"
    TRAINING_FAILED = "BPE_3002"
    PREDICTION_FAILED = "BPE_3003"
    CONVERGENCE_ERROR = "BPE_3004"

    REGISTRY_ERROR = "BPE_4001"
    CACHE_ERROR = "BPE_4002"
    STORAGE_ERROR = "BPE_4003"

    @property
    def http_status(self) -> int:
        """Return the recommended HTTP status code for API error responses."""
        return _HTTP_STATUS_BY_CODE.get(self, 500)


_HTTP_STATUS_BY_CODE: dict[ErrorCode, int] = {
    ErrorCode.CONFIG_INVALID: 500,
    ErrorCode.VALIDATION_FAILED: 422,
    ErrorCode.SCHEMA_MISMATCH: 422,
    ErrorCode.RESOURCE_NOT_FOUND: 404,
    ErrorCode.TIMEOUT: 504,
    ErrorCode.DATA_INGESTION_FAILED: 502,
    ErrorCode.DATA_QUALITY_FAILED: 422,
    ErrorCode.DATA_EMPTY: 400,
    ErrorCode.TRANSFORM_FAILED: 422,
    ErrorCode.NOT_FITTED: 409,
    ErrorCode.MODEL_ERROR: 500,
    ErrorCode.TRAINING_FAILED: 500,
    ErrorCode.PREDICTION_FAILED: 500,
    ErrorCode.CONVERGENCE_ERROR: 500,
    ErrorCode.REGISTRY_ERROR: 400,
    ErrorCode.CACHE_ERROR: 503,
    ErrorCode.STORAGE_ERROR: 503,
}


class BPEError(Exception):
    """Base exception for all Business Prediction Engine errors.

    Attributes:
        message: Human-readable description of the failure.
        code: Machine-readable ``ErrorCode`` value.
        context: Optional structured key/value metadata aiding debugging.
        retryable: Whether callers may reasonably retry the failed operation.
        cause: Optional underlying exception that triggered this error.
    """

    default_code: ErrorCode = ErrorCode.UNKNOWN
    default_retryable: bool = False

    def __init__(
        self,
        message: str,
        *,
        code: ErrorCode | None = None,
        context: Mapping[str, Any] | None = None,
        retryable: bool | None = None,
        cause: BaseException | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = self.default_code if code is None else code
        self.context: dict[str, Any] = dict(context) if context else {}
        self.retryable = self.default_retryable if retryable is None else retryable
        self.cause = cause

    @property
    def http_status(self) -> int:
        """Recommended HTTP status code corresponding to ``self.code``."""
        return self.code.http_status

    def to_dict(self, *, include_cause: bool = False) -> dict[str, Any]:
        """Serialize this error to a structured JSON-friendly payload."""
        payload: dict[str, Any] = {
            "error": type(self).__name__,
            "code": self.code.value,
            "message": self.message,
            "retryable": self.retryable,
            "http_status": self.http_status,
        }
        if self.context:
            payload["context"] = dict(self.context)
        if include_cause and self.cause is not None:
            payload["cause"] = f"{type(self.cause).__name__}: {self.cause}"
        return payload

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(message={self.message!r}, "
            f"code={self.code.value!r}, retryable={self.retryable!r})"
        )


class ConfigError(BPEError):
    """Raised when configuration values are missing, malformed, or invalid."""

    default_code = ErrorCode.CONFIG_INVALID


class ValidationError(BPEError):
    """Raised when inputs fail structural or semantic validation."""

    default_code = ErrorCode.VALIDATION_FAILED


class SchemaError(ValidationError):
    """Raised when dataset columns or types violate an expected schema."""

    default_code = ErrorCode.SCHEMA_MISMATCH


class DataIngestionError(BPEError):
    """Raised when reading or parsing an external data source fails."""

    default_code = ErrorCode.DATA_INGESTION_FAILED
    default_retryable = True


class DataQualityError(ValidationError):
    """Raised when a dataset fails configured quality-gate thresholds."""

    default_code = ErrorCode.DATA_QUALITY_FAILED


class EmptyDatasetError(ValidationError):
    """Raised when an operation requires rows or observations but receives none."""

    default_code = ErrorCode.DATA_EMPTY


class TransformError(BPEError):
    """Raised when preprocessing or feature transformation fails."""

    default_code = ErrorCode.TRANSFORM_FAILED


class NotFittedError(TransformError):
    """Raised when ``transform`` or ``predict`` is called prior to ``fit``."""

    default_code = ErrorCode.NOT_FITTED


class ModelError(BPEError):
    """Base error for forecasting model lifecycle failures."""

    default_code = ErrorCode.MODEL_ERROR


class TrainingError(ModelError):
    """Raised when model fitting fails due to data or algorithmic issues."""

    default_code = ErrorCode.TRAINING_FAILED


class PredictionError(ModelError):
    """Raised when generating forecasts or intervals fails."""

    default_code = ErrorCode.PREDICTION_FAILED


class ConvergenceError(TrainingError):
    """Raised when an iterative optimizer fails to converge."""

    default_code = ErrorCode.CONVERGENCE_ERROR


class RegistryError(BPEError):
    """Raised when plugin or dependency registration/lookup fails."""

    default_code = ErrorCode.REGISTRY_ERROR


class CacheError(BPEError):
    """Raised when cache operations fail unexpectedly."""

    default_code = ErrorCode.CACHE_ERROR
    default_retryable = True


class ResourceNotFoundError(BPEError):
    """Raised when a requested dataset, model, job, or artifact does not exist."""

    default_code = ErrorCode.RESOURCE_NOT_FOUND


class BPETimeoutError(BPEError):
    """Raised when an operation exceeds its allocated wall-clock deadline."""

    default_code = ErrorCode.TIMEOUT
    default_retryable = True


class StorageError(BPEError):
    """Raised when persistence or retrieval from storage fails."""

    default_code = ErrorCode.STORAGE_ERROR
    default_retryable = True


def wrap_exception(
    exc: BaseException,
    *,
    error_cls: type[BPEError] = BPEError,
    message: str | None = None,
    code: ErrorCode | None = None,
    context: Mapping[str, Any] | None = None,
) -> BPEError:
    """Normalize an arbitrary exception into a ``BPEError`` instance.

    If ``exc`` is already an instance of ``error_cls``, it is returned directly
    (with any additional context merged).
    """
    if isinstance(exc, error_cls):
        if context:
            exc.context.update(context)
        return exc
    resolved_msg = message or f"{type(exc).__name__}: {exc}"
    return error_cls(
        resolved_msg,
        code=code,
        context=context,
        cause=exc,
    )


def format_error_chain(exc: BaseException) -> list[str]:
    """Return a human-readable list of exception descriptions along the chain."""
    chain: list[str] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, BPEError):
            chain.append(f"[{current.code.value}] {type(current).__name__}: {current.message}")
            current = current.cause or current.__cause__
        else:
            chain.append(f"{type(current).__name__}: {current}")
            current = current.__cause__
    return chain


__all__ = [
    "BPEError",
    "BPETimeoutError",
    "CacheError",
    "ConfigError",
    "ConvergenceError",
    "DataIngestionError",
    "DataQualityError",
    "EmptyDatasetError",
    "ErrorCode",
    "ModelError",
    "NotFittedError",
    "PredictionError",
    "RegistryError",
    "ResourceNotFoundError",
    "SchemaError",
    "StorageError",
    "TrainingError",
    "TransformError",
    "ValidationError",
    "format_error_chain",
    "wrap_exception",
]
