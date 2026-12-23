"""Expanding and sliding rolling-origin time-series backtesting."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from statistics import mean, pstdev
from typing import Any, Callable, Dict, Generic, List, Optional, Sequence, Tuple, TypeVar

from .regression_metrics import (
    mean_absolute_error,
    mean_bias_error,
    root_mean_squared_error,
)

T = TypeVar("T")


@dataclass(frozen=True)
class BacktestSplit:
    """Index boundaries for a single rolling-origin train/test fold."""

    fold: int
    train_start: int
    train_end: int  # exclusive
    test_start: int
    test_end: int  # exclusive

    @property
    def train_size(self) -> int:
        return self.train_end - self.train_start

    @property
    def test_size(self) -> int:
        return self.test_end - self.test_start

    def slice_series(self, series: Sequence[T]) -> Tuple[List[T], List[T]]:
        return (
            list(series[self.train_start : self.train_end]),
            list(series[self.test_start : self.test_end]),
        )


@dataclass(frozen=True)
class FoldResult:
    """Evaluation outcome for a single backtest fold."""

    split: BacktestSplit
    y_true: List[float]
    y_pred: List[float]
    mae: float
    rmse: float
    bias: float
    metrics: Dict[str, float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "fold": self.split.fold,
            "train_start": self.split.train_start,
            "train_end": self.split.train_end,
            "test_start": self.split.test_start,
            "test_end": self.split.test_end,
            "mae": self.mae,
            "rmse": self.rmse,
            "bias": self.bias,
            "metrics": dict(self.metrics),
        }


@dataclass(frozen=True)
class BacktestReport:
    """Aggregated summary across all executed rolling-origin folds."""

    window_type: str
    n_folds: int
    horizon: int
    step_size: int
    gap: int
    mean_mae: float
    std_mae: float
    mean_rmse: float
    std_rmse: float
    pooled_mae: float
    pooled_rmse: float
    pooled_bias: float
    horizon_mae: Dict[int, float]
    extra_metric_means: Dict[str, float]
    folds: List[FoldResult]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "window_type": self.window_type,
            "n_folds": self.n_folds,
            "horizon": self.horizon,
            "step_size": self.step_size,
            "gap": self.gap,
            "mean_mae": self.mean_mae,
            "std_mae": self.std_mae,
            "mean_rmse": self.mean_rmse,
            "std_rmse": self.std_rmse,
            "pooled_mae": self.pooled_mae,
            "pooled_rmse": self.pooled_rmse,
            "pooled_bias": self.pooled_bias,
            "horizon_mae": dict(self.horizon_mae),
            "extra_metric_means": dict(self.extra_metric_means),
            "folds": [f.to_dict() for f in self.folds],
        }


def generate_rolling_splits(
    n_samples: int,
    initial_train_size: int,
    horizon: int = 1,
    step_size: Optional[int] = None,
    gap: int = 0,
    window_type: str = "expanding",
    max_splits: Optional[int] = None,
) -> List[BacktestSplit]:
    """Generate leak-free expanding or sliding window splits."""
    if window_type not in ("expanding", "sliding"):
        raise ValueError("window_type must be 'expanding' or 'sliding'.")
    if initial_train_size < 1:
        raise ValueError("initial_train_size must be >= 1.")
    if horizon < 1:
        raise ValueError("horizon must be >= 1.")
    if gap < 0:
        raise ValueError("gap must be >= 0.")
    step = horizon if step_size is None else step_size
    if step < 1:
        raise ValueError("step_size must be >= 1.")
    if n_samples < initial_train_size + gap + horizon:
        raise ValueError(
            "Series is too short for the requested initial_train_size, gap, and horizon."
        )

    splits: List[BacktestSplit] = []
    train_end = initial_train_size
    fold_idx = 0

    while train_end + gap + horizon <= n_samples:
        train_start = 0 if window_type == "expanding" else train_end - initial_train_size
        test_start = train_end + gap
        test_end = test_start + horizon
        splits.append(
            BacktestSplit(
                fold=fold_idx,
                train_start=train_start,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
            )
        )
        fold_idx += 1
        train_end += step

    if max_splits is not None:
        if max_splits < 1:
            raise ValueError("max_splits must be >= 1 when specified.")
        splits = splits[-max_splits:]
        splits = [
            BacktestSplit(
                fold=i,
                train_start=s.train_start,
                train_end=s.train_end,
                test_start=s.test_start,
                test_end=s.test_end,
            )
            for i, s in enumerate(splits)
        ]
    return splits


MetricFn = Callable[[Sequence[float], Sequence[float]], float]
ForecastFn = Callable[[Sequence[float], int, Optional[Sequence[Any]]], Sequence[float]]


class RollingBacktester:
    """Executes rolling-origin backtests for arbitrary forecasting callables."""

    def __init__(
        self,
        initial_train_size: int,
        horizon: int = 1,
        step_size: Optional[int] = None,
        gap: int = 0,
        window_type: str = "expanding",
        max_splits: Optional[int] = None,
        extra_metrics: Optional[Dict[str, MetricFn]] = None,
    ) -> None:
        self.initial_train_size = initial_train_size
        self.horizon = horizon
        self.step_size = horizon if step_size is None else step_size
        self.gap = gap
        self.window_type = window_type
        self.max_splits = max_splits
        self.extra_metrics = dict(extra_metrics or {})

    def run(
        self,
        series: Sequence[float],
        forecast_fn: ForecastFn,
        exog: Optional[Sequence[Any]] = None,
    ) -> BacktestReport:
        """Run all rolling folds and return aggregated accuracy diagnostics."""
        values = [float(v) for v in series]
        if any(not math.isfinite(v) for v in values):
            raise ValueError("series must contain only finite values.")
        if exog is not None and len(exog) != len(values):
            raise ValueError("exog length must match series length.")

        splits = generate_rolling_splits(
            n_samples=len(values),
            initial_train_size=self.initial_train_size,
            horizon=self.horizon,
            step_size=self.step_size,
            gap=self.gap,
            window_type=self.window_type,
            max_splits=self.max_splits,
        )

        folds: List[FoldResult] = []
        pooled_true: List[float] = []
        pooled_pred: List[float] = []
        horizon_errors: Dict[int, List[float]] = {h: [] for h in range(1, self.horizon + 1)}

        for split in splits:
            y_train, y_test = split.slice_series(values)
            exog_slice = (
                list(exog[split.train_start : split.test_end])
                if exog is not None
                else None
            )
            preds_raw = forecast_fn(y_train, split.test_size, exog_slice)
            y_pred = [float(p) for p in preds_raw]
            if len(y_pred) != split.test_size:
                raise ValueError(
                    f"forecast_fn returned {len(y_pred)} values, expected {split.test_size}."
                )

            extra = {
                name: float(fn(y_test, y_pred))
                for name, fn in self.extra_metrics.items()
            }
            fold_res = FoldResult(
                split=split,
                y_true=y_test,
                y_pred=y_pred,
                mae=mean_absolute_error(y_test, y_pred),
                rmse=root_mean_squared_error(y_test, y_pred),
                bias=mean_bias_error(y_test, y_pred),
                metrics=extra,
            )
            folds.append(fold_res)
            pooled_true.extend(y_test)
            pooled_pred.extend(y_pred)
            for h_idx, (yt, yp) in enumerate(zip(y_test, y_pred), start=1):
                horizon_errors[h_idx].append(abs(yt - yp))

        maes = [f.mae for f in folds]
        rmses = [f.rmse for f in folds]
        extra_means = {
            name: mean(f.metrics[name] for f in folds) for name in self.extra_metrics
        }

        return BacktestReport(
            window_type=self.window_type,
            n_folds=len(folds),
            horizon=self.horizon,
            step_size=self.step_size,
            gap=self.gap,
            mean_mae=mean(maes),
            std_mae=pstdev(maes) if len(maes) > 1 else 0.0,
            mean_rmse=mean(rmses),
            std_rmse=pstdev(rmses) if len(rmses) > 1 else 0.0,
            pooled_mae=mean_absolute_error(pooled_true, pooled_pred),
            pooled_rmse=root_mean_squared_error(pooled_true, pooled_pred),
            pooled_bias=mean_bias_error(pooled_true, pooled_pred),
            horizon_mae={h: mean(errs) for h, errs in horizon_errors.items()},
            extra_metric_means=extra_means,
            folds=folds,
        )
