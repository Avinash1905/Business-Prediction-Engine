"""Typed request/response schemas with Pydantic v2 and pure-Python fallbacks."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Literal, Optional

try:
    from pydantic import BaseModel, Field

    PYDANTIC_AVAILABLE = True
except ImportError:  # pragma: no cover - minimal runtime fallback
    PYDANTIC_AVAILABLE = False
    BaseModel = object  # type: ignore[misc,assignment]

    def Field(default: Any = None, **kwargs: Any) -> Any:  # type: ignore[no-redef]
        if "default_factory" in kwargs:
            return field(default_factory=kwargs["default_factory"])
        return default


class _FallbackModel:
    """Minimal subset of Pydantic's API for dataclass fallback schemas."""

    def model_dump(self) -> Dict[str, Any]:
        return asdict(self)  # type: ignore[arg-type]

    def dict(self) -> Dict[str, Any]:
        return self.model_dump()

    @classmethod
    def model_validate(cls, data: Dict[str, Any]) -> Any:
        return cls(**data)


if PYDANTIC_AVAILABLE:

    class ErrorResponse(BaseModel):
        error: str
        message: str
        request_id: Optional[str] = None
        details: Dict[str, Any] = Field(default_factory=dict)

    class HealthResponse(BaseModel):
        status: Literal["ok", "degraded"] = "ok"
        service: str = "bpe-api"
        version: str = "0.1.0"
        environment: str = "development"
        uptime_seconds: float = 0.0

    class ProfileRequest(BaseModel):
        dataset_name: str = "dataset"
        rows: List[Dict[str, Any]] = Field(default_factory=list)
        sample_size: Optional[int] = Field(default=None, ge=1)

    class ColumnProfile(BaseModel):
        name: str
        dtype: str
        null_count: int = 0
        null_ratio: float = 0.0
        unique_count: int = 0
        mean: Optional[float] = None
        std: Optional[float] = None
        min_value: Optional[float] = None
        max_value: Optional[float] = None

    class ProfileResponse(BaseModel):
        dataset_name: str
        row_count: int
        column_count: int
        duplicate_rows: int = 0
        columns: List[ColumnProfile] = Field(default_factory=list)

    class FeatureRequest(BaseModel):
        rows: List[Dict[str, Any]] = Field(default_factory=list)
        target_column: Optional[str] = None
        numeric_columns: List[str] = Field(default_factory=list)
        lags: List[int] = Field(default_factory=lambda: [1, 7])
        rolling_windows: List[int] = Field(default_factory=lambda: [3, 7])
        normalize: bool = False

    class FeatureResponse(BaseModel):
        row_count: int
        generated_features: List[str] = Field(default_factory=list)
        rows: List[Dict[str, Any]] = Field(default_factory=list)

    class ForecastRequest(BaseModel):
        series: List[float] = Field(min_length=2)
        horizon: int = Field(default=12, ge=1, le=365)
        method: Literal["ets", "naive", "seasonal_naive", "moving_average", "holt"] = "ets"
        alpha: float = Field(default=0.3, gt=0.0, lt=1.0)
        beta: float = Field(default=0.1, ge=0.0, lt=1.0)
        confidence_level: float = Field(default=0.95, gt=0.5, lt=1.0)
        season_length: int = Field(default=7, ge=2, le=366)

    class ForecastPoint(BaseModel):
        step: int
        point: float
        lower: float
        upper: float

    class ForecastResponse(BaseModel):
        method: str
        horizon: int
        confidence_level: float
        points: List[ForecastPoint] = Field(default_factory=list)
        residuals_std: float = 0.0

    class PredictRequest(BaseModel):
        features: List[List[float]]
        weights: List[float]
        intercept: float = 0.0
        task: Literal["regression", "classification"] = "regression"
        threshold: float = Field(default=0.5, gt=0.0, lt=1.0)

    class PredictResponse(BaseModel):
        task: str
        predictions: List[float] = Field(default_factory=list)
        probabilities: Optional[List[float]] = None

    class ScenarioRequest(BaseModel):
        base_revenue: float = Field(gt=0.0)
        growth_mean: float = 0.05
        growth_std: float = Field(default=0.02, ge=0.0)
        churn_rate: float = Field(default=0.03, ge=0.0, lt=1.0)
        periods: int = Field(default=12, ge=1, le=120)
        simulations: int = Field(default=500, ge=10, le=20000)
        seed: int = 42

    class ScenarioSummary(BaseModel):
        p10: float
        p50: float
        p90: float
        mean: float
        periods: int
        simulations: int

    class DriftRequest(BaseModel):
        feature_name: str = "metric"
        reference: List[float] = Field(min_length=5)
        current: List[float] = Field(min_length=5)
        bins: int = Field(default=10, ge=2, le=100)
        psi_threshold: float = Field(default=0.2, gt=0.0)

    class DriftResponse(BaseModel):
        feature_name: str
        psi: float
        ks_statistic: float
        mean_shift: float
        drifted: bool
        severity: Literal["none", "moderate", "high"]

    class ModelRecord(BaseModel):
        name: str
        version: str
        stage: Literal["development", "staging", "production", "archived"] = "development"
        framework: str = "bpe"
        metrics: Dict[str, float] = Field(default_factory=dict)
        tags: Dict[str, str] = Field(default_factory=dict)
        created_at: str = ""

    class ExperimentRecord(BaseModel):
        experiment_id: str
        name: str
        status: Literal["running", "completed", "failed"] = "completed"
        params: Dict[str, Any] = Field(default_factory=dict)
        metrics: Dict[str, float] = Field(default_factory=dict)
        created_at: str = ""

else:

    @dataclass
    class ErrorResponse(_FallbackModel):
        error: str
        message: str
        request_id: Optional[str] = None
        details: Dict[str, Any] = field(default_factory=dict)

    @dataclass
    class HealthResponse(_FallbackModel):
        status: str = "ok"
        service: str = "bpe-api"
        version: str = "0.1.0"
        environment: str = "development"
        uptime_seconds: float = 0.0

    @dataclass
    class ProfileRequest(_FallbackModel):
        dataset_name: str = "dataset"
        rows: List[Dict[str, Any]] = field(default_factory=list)
        sample_size: Optional[int] = None

    @dataclass
    class ColumnProfile(_FallbackModel):
        name: str
        dtype: str
        null_count: int = 0
        null_ratio: float = 0.0
        unique_count: int = 0
        mean: Optional[float] = None
        std: Optional[float] = None
        min_value: Optional[float] = None
        max_value: Optional[float] = None

    @dataclass
    class ProfileResponse(_FallbackModel):
        dataset_name: str
        row_count: int
        column_count: int
        duplicate_rows: int = 0
        columns: List[ColumnProfile] = field(default_factory=list)

    @dataclass
    class FeatureRequest(_FallbackModel):
        rows: List[Dict[str, Any]] = field(default_factory=list)
        target_column: Optional[str] = None
        numeric_columns: List[str] = field(default_factory=list)
        lags: List[int] = field(default_factory=lambda: [1, 7])
        rolling_windows: List[int] = field(default_factory=lambda: [3, 7])
        normalize: bool = False

    @dataclass
    class FeatureResponse(_FallbackModel):
        row_count: int
        generated_features: List[str] = field(default_factory=list)
        rows: List[Dict[str, Any]] = field(default_factory=list)

    @dataclass
    class ForecastRequest(_FallbackModel):
        series: List[float]
        horizon: int = 12
        method: str = "ets"
        alpha: float = 0.3
        beta: float = 0.1
        confidence_level: float = 0.95
        season_length: int = 7

    @dataclass
    class ForecastPoint(_FallbackModel):
        step: int
        point: float
        lower: float
        upper: float

    @dataclass
    class ForecastResponse(_FallbackModel):
        method: str
        horizon: int
        confidence_level: float
        points: List[ForecastPoint] = field(default_factory=list)
        residuals_std: float = 0.0

    @dataclass
    class PredictRequest(_FallbackModel):
        features: List[List[float]]
        weights: List[float]
        intercept: float = 0.0
        task: str = "regression"
        threshold: float = 0.5

    @dataclass
    class PredictResponse(_FallbackModel):
        task: str
        predictions: List[float] = field(default_factory=list)
        probabilities: Optional[List[float]] = None

    @dataclass
    class ScenarioRequest(_FallbackModel):
        base_revenue: float
        growth_mean: float = 0.05
        growth_std: float = 0.02
        churn_rate: float = 0.03
        periods: int = 12
        simulations: int = 500
        seed: int = 42

    @dataclass
    class ScenarioSummary(_FallbackModel):
        p10: float
        p50: float
        p90: float
        mean: float
        periods: int
        simulations: int

    @dataclass
    class DriftRequest(_FallbackModel):
        feature_name: str
        reference: List[float]
        current: List[float]
        bins: int = 10
        psi_threshold: float = 0.2

    @dataclass
    class DriftResponse(_FallbackModel):
        feature_name: str
        psi: float
        ks_statistic: float
        mean_shift: float
        drifted: bool
        severity: str = "none"

    @dataclass
    class ModelRecord(_FallbackModel):
        name: str
        version: str
        stage: str = "development"
        framework: str = "bpe"
        metrics: Dict[str, float] = field(default_factory=dict)
        tags: Dict[str, str] = field(default_factory=dict)
        created_at: str = ""

    @dataclass
    class ExperimentRecord(_FallbackModel):
        experiment_id: str
        name: str
        status: str = "completed"
        params: Dict[str, Any] = field(default_factory=dict)
        metrics: Dict[str, float] = field(default_factory=dict)
        created_at: str = ""


__all__ = [
    "PYDANTIC_AVAILABLE",
    "ColumnProfile",
    "DriftRequest",
    "DriftResponse",
    "ErrorResponse",
    "ExperimentRecord",
    "FeatureRequest",
    "FeatureResponse",
    "ForecastPoint",
    "ForecastRequest",
    "ForecastResponse",
    "HealthResponse",
    "ModelRecord",
    "PredictRequest",
    "PredictResponse",
    "ProfileRequest",
    "ProfileResponse",
    "ScenarioRequest",
    "ScenarioSummary",
]
