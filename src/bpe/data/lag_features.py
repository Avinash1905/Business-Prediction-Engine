"""Leakage-safe lag, difference, rolling-window, and EMA feature generation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

from bpe.core.linalg import mean, median, std
from bpe.core.models import Dataset
from bpe.data.base import BaseTransformer


def _linear_slope(values: Sequence[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    x_mean = (n - 1) / 2.0
    y_mean = mean(values)
    num = math.fsum((i - x_mean) * (y - y_mean) for i, y in enumerate(values))
    den = math.fsum((i - x_mean) ** 2 for i in range(n))
    return num / den if den > 0.0 else 0.0


def _compute_ema(values: Sequence[float | None], span: int) -> list[float | None]:
    if span < 1:
        raise ValueError(f"EMA span must be >= 1, got {span}")
    alpha = 2.0 / (span + 1.0)
    out: list[float | None] = []
    state: float | None = None
    for val in values:
        if val is None:
            out.append(state)
            continue
        num = float(val)
        state = num if state is None else (alpha * num + (1.0 - alpha) * state)
        out.append(state)
    return out


@dataclass(frozen=True, slots=True)
class LagConfig:
    """Configuration for causal lag and rolling feature extraction."""

    target_column: str = "value"
    lags: tuple[int, ...] = (1, 7, 14)
    diffs: tuple[int, ...] = (1,)
    pct_changes: tuple[int, ...] = ()
    rolling_windows: tuple[int, ...] = (7, 14)
    rolling_stats: tuple[str, ...] = ("mean", "std", "min", "max")
    ema_spans: tuple[int, ...] = ()
    include_expanding: bool = False
    include_ratio_to_mean: bool = False
    drop_na_rows: bool = False
    shift: int = 1


class LagFeatureBuilder(BaseTransformer):
    """Build strictly causal lag, diff, rolling, expanding, and EMA features.

    By default ``shift=1`` so rolling/expanding/EMA features at row ``t`` only
    consume observations from ``<= t - 1``, preventing target leakage.
    """

    def __init__(self, config: LagConfig | None = None, **kwargs: Any) -> None:
        super().__init__(name="LagFeatureBuilder")
        self.config = config if config is not None else LagConfig(**kwargs)
        self._is_fitted = True

    def fit(self, dataset: Dataset) -> LagFeatureBuilder:
        if self.config.target_column not in dataset.columns:
            raise KeyError(f"Target column {self.config.target_column!r} not found in dataset")
        self._is_fitted = True
        return self

    def transform(self, dataset: Dataset) -> Dataset:
        cfg = self.config
        if cfg.target_column not in dataset.columns:
            raise KeyError(f"Target column {cfg.target_column!r} not found in dataset")

        prefix = f"{cfg.target_column}_"
        raw_series: list[float | None] = [
            None if v is None else float(v) for v in dataset.column(cfg.target_column)
        ]
        n = len(raw_series)
        new_feature_cols: dict[str, list[float | None]] = {}

        # Explicit lag features
        for lag in cfg.lags:
            if lag < 1:
                raise ValueError(f"Lag must be >= 1, got {lag}")
            new_feature_cols[f"{prefix}lag_{lag}"] = [
                raw_series[i - lag] if i >= lag else None for i in range(n)
            ]

        # Differences
        for order in cfg.diffs:
            if order < 1:
                raise ValueError(f"Diff order must be >= 1, got {order}")
            col: list[float | None] = []
            for i in range(n):
                if i < order or raw_series[i - order] is None:
                    col.append(None)
                elif cfg.shift > 0:
                    prev_idx = i - cfg.shift
                    base_idx = prev_idx - order
                    if base_idx < 0 or raw_series[prev_idx] is None or raw_series[base_idx] is None:
                        col.append(None)
                    else:
                        col.append(raw_series[prev_idx] - raw_series[base_idx])  # type: ignore[operator]
                else:
                    if raw_series[i] is None:
                        col.append(None)
                    else:
                        col.append(raw_series[i] - raw_series[i - order])  # type: ignore[operator]
            new_feature_cols[f"{prefix}diff_{order}"] = col

        # Percentage changes (causal)
        for period in cfg.pct_changes:
            if period < 1:
                raise ValueError(f"pct_change period must be >= 1, got {period}")
            pct_col: list[float | None] = []
            for i in range(n):
                cur_idx = i - cfg.shift
                prev_idx = cur_idx - period
                if prev_idx < 0:
                    pct_col.append(None)
                    continue
                cur = raw_series[cur_idx]
                prev = raw_series[prev_idx]
                if cur is None or prev is None or prev == 0.0:
                    pct_col.append(None)
                else:
                    pct_col.append((cur - prev) / abs(prev))
            new_feature_cols[f"{prefix}pct_change_{period}"] = pct_col

        # Shifted series for rolling, expanding, and EMA calculations
        shifted: list[float | None] = [
            raw_series[i - cfg.shift] if i >= cfg.shift else None for i in range(n)
        ]

        for window in cfg.rolling_windows:
            if window < 1:
                raise ValueError(f"Rolling window must be >= 1, got {window}")
            stat_lists: dict[str, list[float | None]] = {
                s: [] for s in cfg.rolling_stats
            }
            for i in range(n):
                lo = max(0, i - window + 1)
                slice_vals = [v for v in shifted[lo : i + 1] if v is not None]
                has_window = len(slice_vals) >= min(window, 1) and len(slice_vals) == window
                for stat_name in cfg.rolling_stats:
                    if not has_window:
                        stat_lists[stat_name].append(None)
                    elif stat_name == "mean":
                        stat_lists[stat_name].append(mean(slice_vals))
                    elif stat_name == "std":
                        stat_lists[stat_name].append(std(slice_vals, ddof=1) if len(slice_vals) > 1 else 0.0)
                    elif stat_name == "min":
                        stat_lists[stat_name].append(min(slice_vals))
                    elif stat_name == "max":
                        stat_lists[stat_name].append(max(slice_vals))
                    elif stat_name == "median":
                        stat_lists[stat_name].append(median(slice_vals))
                    elif stat_name == "sum":
                        stat_lists[stat_name].append(math.fsum(slice_vals))
                    elif stat_name == "slope":
                        stat_lists[stat_name].append(_linear_slope(slice_vals))
                    else:
                        raise ValueError(f"Unsupported rolling stat: {stat_name!r}")
            for stat_name, vals in stat_lists.items():
                new_feature_cols[f"{prefix}roll_{window}_{stat_name}"] = vals

            if cfg.include_ratio_to_mean and "mean" in stat_lists:
                lag1 = [raw_series[i - 1] if i >= 1 else None for i in range(n)]
                ratios: list[float | None] = []
                for lval, rmean in zip(lag1, stat_lists["mean"]):
                    if lval is None or rmean is None or rmean == 0.0:
                        ratios.append(None)
                    else:
                        ratios.append(lval / rmean)
                new_feature_cols[f"{prefix}ratio_to_roll_{window}_mean"] = ratios

        for span in cfg.ema_spans:
            new_feature_cols[f"{prefix}ema_{span}"] = _compute_ema(shifted, span)

        if cfg.include_expanding:
            exp_mean: list[float | None] = []
            exp_std: list[float | None] = []
            running: list[float] = []
            for val in shifted:
                if val is not None:
                    running.append(val)
                if not running:
                    exp_mean.append(None)
                    exp_std.append(None)
                else:
                    exp_mean.append(mean(running))
                    exp_std.append(std(running, ddof=1) if len(running) > 1 else 0.0)
            new_feature_cols[f"{prefix}expanding_mean"] = exp_mean
            new_feature_cols[f"{prefix}expanding_std"] = exp_std

        feature_names = list(new_feature_cols.keys())
        out_cols = list(dataset.columns) + [c for c in feature_names if c not in dataset.columns]
        out_rows: list[dict[str, Any]] = []
        for i, row in enumerate(dataset.rows):
            copied = dict(row)
            has_null = False
            for fname in feature_names:
                val = new_feature_cols[fname][i]
                if val is None:
                    has_null = True
                copied[fname] = val
            if cfg.drop_na_rows and has_null:
                continue
            out_rows.append(copied)

        return Dataset(
            columns=out_cols,
            rows=out_rows,
            name=dataset.name,
            metadata=dict(dataset.metadata),
        )


def build_lag_features(
    dataset: Dataset,
    *,
    target_column: str = "value",
    lags: Sequence[int] = (1, 7, 14),
    rolling_windows: Sequence[int] = (7, 14),
    drop_na_rows: bool = False,
) -> Dataset:
    """Convenience wrapper building default lag and rolling features."""
    cfg = LagConfig(
        target_column=target_column,
        lags=tuple(lags),
        rolling_windows=tuple(rolling_windows),
        drop_na_rows=drop_na_rows,
    )
    return LagFeatureBuilder(cfg).transform(dataset)


__all__ = [
    "LagConfig",
    "LagFeatureBuilder",
    "build_lag_features",
]
