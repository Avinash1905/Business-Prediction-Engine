"""Holt linear trend and Holt-Winters triple exponential smoothing forecasters."""

from __future__ import annotations

import math
from typing import Literal, Sequence

from bpe.forecasting.baselines import (
    BaseForecaster,
    ForecastResult,
    validate_horizon,
    validate_series,
)

SeasonalMode = Literal["add", "mul"]


def _damping_sum(phi: float, steps: int) -> float:
    """Return phi + phi^2 + ... + phi^steps."""
    if abs(phi - 1.0) < 1e-12:
        return float(steps)
    return phi * (1.0 - phi**steps) / (1.0 - phi)


class HoltLinearForecaster(BaseForecaster):
    """Holt's double exponential smoothing with optional trend damping."""

    def __init__(
        self,
        alpha: float | None = None,
        beta: float | None = None,
        damped: bool = False,
        phi: float | None = None,
    ) -> None:
        super().__init__()
        if alpha is not None and not (0.0 < alpha <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        if beta is not None and not (0.0 <= beta <= 1.0):
            raise ValueError(f"beta must be in [0, 1], got {beta}")
        if phi is not None and not (0.5 <= phi <= 1.0):
            raise ValueError(f"phi must be in [0.5, 1.0], got {phi}")
        self.alpha = alpha
        self.beta = beta
        self.damped = damped
        self.phi = phi
        self.params_: dict[str, float] = {}
        self._level = 0.0
        self._trend = 0.0

    @property
    def name(self) -> str:
        return "holt_damped" if self.damped else "holt_linear"

    @staticmethod
    def _run_holt(
        values: Sequence[float], alpha: float, beta: float, phi: float
    ) -> tuple[list[float], float, float, float]:
        level = values[0]
        trend = values[1] - values[0]
        fitted = [level]
        sse = 0.0
        for idx in range(1, len(values)):
            pred = level + phi * trend
            fitted.append(pred)
            err = values[idx] - pred
            sse += err * err
            prev_level = level
            level = alpha * values[idx] + (1.0 - alpha) * pred
            trend = beta * (level - prev_level) + (1.0 - beta) * phi * trend
        return fitted, level, trend, sse

    def _optimize_params(self, values: Sequence[float]) -> tuple[float, float, float]:
        alpha_grid = [self.alpha] if self.alpha is not None else [0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
        beta_grid = [self.beta] if self.beta is not None else [0.05, 0.1, 0.2, 0.4, 0.6]
        if self.damped:
            phi_grid = [self.phi] if self.phi is not None else [0.8, 0.88, 0.94, 0.98]
        else:
            phi_grid = [1.0]

        best = (alpha_grid[0], beta_grid[0], phi_grid[0])
        best_sse = math.inf
        for a in alpha_grid:
            for b in beta_grid:
                for p in phi_grid:
                    _, _, _, sse = self._run_holt(values, a, b, p)
                    if sse < best_sse:
                        best_sse = sse
                        best = (a, b, p)

        # Local refinement step around coarse optimum.
        a0, b0, p0 = best
        for step in (0.05, 0.01):
            improved = True
            while improved:
                improved = False
                a_cands = [a0] if self.alpha is not None else [a0 - step, a0, a0 + step]
                b_cands = [b0] if self.beta is not None else [b0 - step, b0, b0 + step]
                p_cands = (
                    [p0] if (not self.damped or self.phi is not None) else [p0 - step, p0, p0 + step]
                )
                for a in a_cands:
                    if not (0.01 <= a <= 0.99):
                        continue
                    for b in b_cands:
                        if not (0.0 <= b <= 0.99):
                            continue
                        for p in p_cands:
                            if not (0.5 <= p <= 1.0):
                                continue
                            _, _, _, sse = self._run_holt(values, a, b, p)
                            if sse + 1e-12 < best_sse:
                                best_sse = sse
                                a0, b0, p0 = a, b, p
                                improved = True
        return a0, b0, p0

    def fit(self, series: Sequence[float]) -> HoltLinearForecaster:
        values = validate_series(series, min_length=3)
        self._history = values
        alpha, beta, phi = self._optimize_params(values)
        fitted, level, trend, sse = self._run_holt(values, alpha, beta, phi)
        self.params_ = {"alpha": alpha, "beta": beta, "phi": phi}
        self._fitted_values = fitted
        self._level = level
        self._trend = trend
        self._sse = sse
        self._fitted = True
        return self

    def predict(self, horizon: int) -> ForecastResult:
        self._require_fitted()
        h = validate_horizon(horizon)
        phi = self.params_["phi"]
        point = [self._level + _damping_sum(phi, step + 1) * self._trend for step in range(h)]
        return ForecastResult(
            point=point,
            horizon=h,
            model_name=self.name,
            fitted=list(self._fitted_values),
            metadata={
                **self.params_,
                "level": self._level,
                "trend": self._trend,
                "sse": self._sse,
            },
        )


class HoltWintersForecaster(BaseForecaster):
    """Triple exponential smoothing supporting additive and multiplicative seasonality."""

    def __init__(
        self,
        season_length: int,
        seasonal: SeasonalMode = "add",
        damped: bool = False,
        alpha: float | None = None,
        beta: float | None = None,
        gamma: float | None = None,
        phi: float | None = None,
    ) -> None:
        super().__init__()
        if season_length < 2:
            raise ValueError(f"season_length must be >= 2, got {season_length}")
        if seasonal not in ("add", "mul"):
            raise ValueError(f"seasonal must be 'add' or 'mul', got {seasonal!r}")
        for label, val in (("alpha", alpha), ("beta", beta), ("gamma", gamma)):
            if val is not None and not (0.0 <= val <= 1.0):
                raise ValueError(f"{label} must be in [0, 1], got {val}")
        if phi is not None and not (0.5 <= phi <= 1.0):
            raise ValueError(f"phi must be in [0.5, 1.0], got {phi}")

        self.season_length = season_length
        self.seasonal: SeasonalMode = seasonal
        self.damped = damped
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.phi = phi
        self.params_: dict[str, float] = {}
        self._level = 0.0
        self._trend = 0.0
        self._seasonals: list[float] = []

    @property
    def name(self) -> str:
        suffix = "_damped" if self.damped else ""
        return f"holt_winters_{self.seasonal}{suffix}(m={self.season_length})"

    def _initialize_components(self, values: Sequence[float]) -> tuple[float, float, list[float]]:
        m = self.season_length
        first_mean = math.fsum(values[:m]) / m
        second_mean = math.fsum(values[m : 2 * m]) / m
        trend = (second_mean - first_mean) / m

        n_cycles = len(values) // m
        if self.seasonal == "add":
            seasonals = []
            for j in range(m):
                offsets = [
                    values[c * m + j] - (math.fsum(values[c * m : (c + 1) * m]) / m)
                    for c in range(n_cycles)
                ]
                seasonals.append(math.fsum(offsets) / len(offsets))
            mean_offset = math.fsum(seasonals) / m
            seasonals = [s - mean_offset for s in seasonals]
        else:
            if any(v <= 0.0 for v in values):
                raise ValueError("multiplicative Holt-Winters requires strictly positive values")
            seasonals = []
            for j in range(m):
                ratios = [
                    values[c * m + j] / (math.fsum(values[c * m : (c + 1) * m]) / m)
                    for c in range(n_cycles)
                ]
                seasonals.append(math.fsum(ratios) / len(ratios))
            mean_ratio = math.fsum(seasonals) / m
            seasonals = [s / mean_ratio for s in seasonals]

        return first_mean, trend, seasonals

    def _run_hw(
        self, values: Sequence[float], alpha: float, beta: float, gamma: float, phi: float
    ) -> tuple[list[float], float, float, list[float], float]:
        m = self.season_length
        level, trend, seasonals = self._initialize_components(values)
        fitted: list[float] = []
        sse = 0.0
        for idx, y in enumerate(values):
            s_idx = idx % m
            s_old = seasonals[s_idx]
            if self.seasonal == "add":
                pred = level + phi * trend + s_old
                fitted.append(pred)
                err = y - pred
                sse += err * err
                prev_level = level
                level = alpha * (y - s_old) + (1.0 - alpha) * (level + phi * trend)
                trend = beta * (level - prev_level) + (1.0 - beta) * phi * trend
                seasonals[s_idx] = gamma * (y - level) + (1.0 - gamma) * s_old
            else:
                safe_s = s_old if abs(s_old) > 1e-12 else 1e-12
                pred = (level + phi * trend) * s_old
                fitted.append(pred)
                err = y - pred
                sse += err * err
                prev_level = level
                level = alpha * (y / safe_s) + (1.0 - alpha) * (level + phi * trend)
                trend = beta * (level - prev_level) + (1.0 - beta) * phi * trend
                safe_l = level if abs(level) > 1e-12 else 1e-12
                seasonals[s_idx] = gamma * (y / safe_l) + (1.0 - gamma) * s_old
        return fitted, level, trend, seasonals, sse

    def _optimize_params(self, values: Sequence[float]) -> tuple[float, float, float, float]:
        a_grid = [self.alpha] if self.alpha is not None else [0.1, 0.3, 0.5, 0.7]
        b_grid = [self.beta] if self.beta is not None else [0.01, 0.05, 0.15, 0.3]
        g_grid = [self.gamma] if self.gamma is not None else [0.05, 0.15, 0.3, 0.5]
        p_grid = (
            [self.phi] if (self.damped and self.phi is not None) else ([0.85, 0.95] if self.damped else [1.0])
        )

        best = (a_grid[0], b_grid[0], g_grid[0], p_grid[0])
        best_sse = math.inf
        for a in a_grid:
            for b in b_grid:
                for g in g_grid:
                    for p in p_grid:
                        _, _, _, _, sse = self._run_hw(values, a, b, g, p)
                        if sse < best_sse:
                            best_sse = sse
                            best = (a, b, g, p)
        return best

    def fit(self, series: Sequence[float]) -> HoltWintersForecaster:
        values = validate_series(series, min_length=2 * self.season_length)
        self._history = values
        alpha, beta, gamma, phi = self._optimize_params(values)
        fitted, level, trend, seasonals, sse = self._run_hw(values, alpha, beta, gamma, phi)
        self.params_ = {"alpha": alpha, "beta": beta, "gamma": gamma, "phi": phi}
        self._fitted_values = fitted
        self._level = level
        self._trend = trend
        self._seasonals = seasonals
        self._sse = sse
        self._fitted = True
        return self

    def predict(self, horizon: int) -> ForecastResult:
        self._require_fitted()
        h = validate_horizon(horizon)
        n = len(self._history)
        m = self.season_length
        phi = self.params_["phi"]
        point: list[float] = []
        for step in range(h):
            s_val = self._seasonals[(n + step) % m]
            base = self._level + _damping_sum(phi, step + 1) * self._trend
            point.append(base + s_val if self.seasonal == "add" else base * s_val)
        return ForecastResult(
            point=point,
            horizon=h,
            model_name=self.name,
            fitted=list(self._fitted_values),
            metadata={
                **self.params_,
                "level": self._level,
                "trend": self._trend,
                "seasonals": list(self._seasonals),
                "sse": self._sse,
            },
        )
