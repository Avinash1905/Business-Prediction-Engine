"""Seasonal ARIMA (SARIMA) forecaster and AIC/BIC order selection."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Literal, Sequence

from bpe.forecasting.arima import difference, undifference
from bpe.forecasting.baselines import (
    BaseForecaster,
    ForecastResult,
    validate_horizon,
    validate_series,
)


def seasonal_difference(
    series: Sequence[float], period: int, order: int = 1
) -> tuple[list[float], list[list[float]]]:
    """Apply lag-``period`` differencing ``order`` times, keeping tail buffers."""
    if period < 1 or order < 0:
        raise ValueError("period must be >= 1 and order must be >= 0")
    work = [float(x) for x in series]
    tails: list[list[float]] = []
    for _ in range(order):
        if len(work) <= period:
            raise ValueError("series too short for seasonal differencing")
        tails.append(work[-period:])
        work = [work[i] - work[i - period] for i in range(period, len(work))]
    return work, tails


def seasonal_undifference(
    diffs: Sequence[float], tails: Sequence[Sequence[float]]
) -> list[float]:
    """Invert ``seasonal_difference`` for multi-step forecasts."""
    out = [float(x) for x in diffs]
    for tail in reversed(tails):
        period = len(tail)
        buf = list(tail)
        rebuilt: list[float] = []
        for d in out:
            val = d + buf[-period]
            buf.append(val)
            rebuilt.append(val)
        out = rebuilt
    return out


class SARIMAForecaster(BaseForecaster):
    """SARIMA(p,d,q)(P,D,Q,m) model trained via conditional sum of squares."""

    def __init__(
        self,
        order: tuple[int, int, int] = (1, 0, 0),
        seasonal_order: tuple[int, int, int, int] = (1, 0, 0, 12),
        learning_rate: float = 0.04,
        max_iter: int = 200,
        l2_penalty: float = 2e-3,
    ) -> None:
        super().__init__()
        p, d, q = order
        P, D, Q, m = seasonal_order
        if any(v < 0 for v in (p, d, q, P, D, Q)) or m < 1:
            raise ValueError("SARIMA orders must be non-negative and period m >= 1")
        self.order = (p, d, q)
        self.seasonal_order = (P, D, Q, m)
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.l2_penalty = l2_penalty

        self.ar_params_: list[float] = []
        self.ma_params_: list[float] = []
        self.sar_params_: list[float] = []
        self.sma_params_: list[float] = []
        self.intercept_: float = 0.0
        self.sigma2_: float = 0.0
        self.aic_: float = math.inf
        self.bic_: float = math.inf

        self._stationary: list[float] = []
        self._residuals_buf: list[float] = []
        self._d_tails: list[float] = []
        self._sd_tails: list[list[float]] = []

    @property
    def name(self) -> str:
        p, d, q = self.order
        P, D, Q, m = self.seasonal_order
        return f"sarima({p},{d},{q})({P},{D},{Q},{m})"

    def _expand_lags(
        self, ar: Sequence[float], sar: Sequence[float], m: int
    ) -> dict[int, float]:
        """Multiply (1 - phi(B))(1 - Phi(B^m)) into combined lag coefficients."""
        coeffs: dict[int, float] = {}
        for i, a in enumerate(ar, start=1):
            coeffs[i] = coeffs.get(i, 0.0) + a
        for j, s in enumerate(sar, start=1):
            lag = j * m
            coeffs[lag] = coeffs.get(lag, 0.0) + s
        for i, a in enumerate(ar, start=1):
            for j, s in enumerate(sar, start=1):
                lag = i + j * m
                coeffs[lag] = coeffs.get(lag, 0.0) - a * s
        return coeffs

    def _expand_ma_lags(
        self, ma: Sequence[float], sma: Sequence[float], m: int
    ) -> dict[int, float]:
        """Multiply (1 + theta(B))(1 + Theta(B^m)) into combined MA lag coefficients."""
        coeffs: dict[int, float] = {}
        for i, a in enumerate(ma, start=1):
            coeffs[i] = coeffs.get(i, 0.0) + a
        for j, s in enumerate(sma, start=1):
            lag = j * m
            coeffs[lag] = coeffs.get(lag, 0.0) + s
        for i, a in enumerate(ma, start=1):
            for j, s in enumerate(sma, start=1):
                lag = i + j * m
                coeffs[lag] = coeffs.get(lag, 0.0) + a * s
        return coeffs

    def _residuals(
        self,
        y: Sequence[float],
        mean: float,
        ar: Sequence[float],
        ma: Sequence[float],
        sar: Sequence[float],
        sma: Sequence[float],
    ) -> list[float]:
        m = self.seasonal_order[3]
        ar_lags = self._expand_lags(ar, sar, m)
        ma_lags = self._expand_ma_lags(ma, sma, m)
        n = len(y)
        res = [0.0] * n
        for t in range(n):
            pred = mean
            for lag, coef in ar_lags.items():
                if t >= lag:
                    pred += coef * (y[t - lag] - mean)
            for lag, coef in ma_lags.items():
                if t >= lag:
                    pred += coef * res[t - lag]
            res[t] = y[t] - pred
        return res

    def fit(self, series: Sequence[float]) -> SARIMAForecaster:
        p, d, q = self.order
        P, D, Q, m = self.seasonal_order
        min_len = d + D * m + max(p + P * m, q + Q * m, 1) + 2
        values = validate_series(series, min_length=min_len)
        self._history = values

        step1, sd_tails = seasonal_difference(values, m, D)
        stationary, d_tails = difference(step1, d)
        self._sd_tails = sd_tails
        self._d_tails = d_tails
        self._stationary = stationary

        mean = math.fsum(stationary) / len(stationary)
        total_params = p + q + P + Q
        params = [0.0] * total_params
        burn = max(p + P * m, q + Q * m)

        def unpack(vec: Sequence[float]) -> tuple[list[float], list[float], list[float], list[float]]:
            i1 = p
            i2 = i1 + q
            i3 = i2 + P
            return list(vec[:i1]), list(vec[i1:i2]), list(vec[i2:i3]), list(vec[i3:])

        def loss(vec: Sequence[float]) -> float:
            ar, ma, sar, sma = unpack(vec)
            r = self._residuals(stationary, mean, ar, ma, sar, sma)
            eff = r[burn:] if burn < len(r) else r
            mse = math.fsum(e * e for e in eff) / max(1, len(eff))
            return mse + self.l2_penalty * math.fsum(v * v for v in vec)

        if total_params > 0:
            lr = self.learning_rate
            eps = 1e-5
            prev_loss = loss(params)
            for _ in range(self.max_iter):
                grads = [0.0] * total_params
                for idx in range(total_params):
                    pp = list(params)
                    pm = list(params)
                    pp[idx] += eps
                    pm[idx] -= eps
                    grads[idx] = (loss(pp) - loss(pm)) / (2.0 * eps)
                cand = [max(-0.92, min(0.92, v - lr * g)) for v, g in zip(params, grads)]
                cand_loss = loss(cand)
                if cand_loss <= prev_loss:
                    delta = prev_loss - cand_loss
                    params = cand
                    prev_loss = cand_loss
                    lr = min(0.2, lr * 1.05)
                    if delta < 1e-7:
                        break
                else:
                    lr *= 0.5
                    if lr < 1e-6:
                        break

        ar, ma, sar, sma = unpack(params)
        self.ar_params_ = ar
        self.ma_params_ = ma
        self.sar_params_ = sar
        self.sma_params_ = sma
        self.intercept_ = mean

        res = self._residuals(stationary, mean, ar, ma, sar, sma)
        self._residuals_buf = res
        eff = res[burn:] if burn < len(res) else res
        n_eff = max(1, len(eff))
        sigma2 = max(1e-12, math.fsum(e * e for e in eff) / n_eff)
        self.sigma2_ = sigma2
        k = total_params + 1
        ll = -0.5 * n_eff * (math.log(2.0 * math.pi * sigma2) + 1.0)
        self.aic_ = 2.0 * k - 2.0 * ll
        self.bic_ = k * math.log(max(2, n_eff)) - 2.0 * ll
        self._fitted_values = []
        self._fitted = True
        return self

    def predict(self, horizon: int) -> ForecastResult:
        self._require_fitted()
        h = validate_horizon(horizon)
        m = self.seasonal_order[3]
        ar_lags = self._expand_lags(self.ar_params_, self.sar_params_, m)
        ma_lags = self._expand_ma_lags(self.ma_params_, self.sma_params_, m)

        y_buf = list(self._stationary)
        r_buf = list(self._residuals_buf)
        mean = self.intercept_
        preds: list[float] = []

        for _ in range(h):
            val = mean
            for lag, coef in ar_lags.items():
                if len(y_buf) >= lag:
                    val += coef * (y_buf[-lag] - mean)
            for lag, coef in ma_lags.items():
                if len(r_buf) >= lag:
                    val += coef * r_buf[-lag]
            preds.append(val)
            y_buf.append(val)
            r_buf.append(0.0)

        step1 = undifference(preds, self._d_tails) if self.order[1] > 0 else preds
        point = (
            seasonal_undifference(step1, self._sd_tails)
            if self.seasonal_order[1] > 0
            else step1
        )
        return ForecastResult(
            point=point,
            horizon=h,
            model_name=self.name,
            metadata={
                "order": self.order,
                "seasonal_order": self.seasonal_order,
                "ar_params": list(self.ar_params_),
                "ma_params": list(self.ma_params_),
                "sar_params": list(self.sar_params_),
                "sma_params": list(self.sma_params_),
                "sigma2": self.sigma2_,
                "aic": self.aic_,
                "bic": self.bic_,
            },
        )


@dataclass(frozen=True)
class SarimaSearchResult:
    """Summary of an AIC/BIC grid search over SARIMA candidate orders."""

    best_model: SARIMAForecaster
    criterion: str
    best_score: float
    leaderboard: list[tuple[tuple[int, int, int], tuple[int, int, int, int], float]]


def auto_sarima(
    series: Sequence[float],
    period: int,
    p_values: Sequence[int] = (0, 1),
    d_values: Sequence[int] = (0, 1),
    q_values: Sequence[int] = (0, 1),
    P_values: Sequence[int] = (0, 1),
    D_values: Sequence[int] = (0, 1),
    Q_values: Sequence[int] = (0,),
    criterion: Literal["aic", "bic"] = "aic",
    max_iter: int = 120,
) -> SarimaSearchResult:
    """Grid-search SARIMA orders minimizing AIC or BIC."""
    if criterion not in ("aic", "bic"):
        raise ValueError(f"criterion must be 'aic' or 'bic', got {criterion!r}")
    values = validate_series(series, min_length=period + 3)

    best_model: SARIMAForecaster | None = None
    best_score = math.inf
    leaderboard: list[tuple[tuple[int, int, int], tuple[int, int, int, int], float]] = []

    for p, d, q, P, D, Q in itertools.product(
        p_values, d_values, q_values, P_values, D_values, Q_values
    ):
        order = (p, d, q)
        s_order = (P, D, Q, period)
        model = SARIMAForecaster(order=order, seasonal_order=s_order, max_iter=max_iter)
        try:
            model.fit(values)
        except ValueError:
            continue
        score = model.aic_ if criterion == "aic" else model.bic_
        if math.isfinite(score):
            leaderboard.append((order, s_order, score))
            if score < best_score:
                best_score = score
                best_model = model

    if best_model is None:
        raise ValueError("No valid SARIMA candidate order could be fitted to the series")

    leaderboard.sort(key=lambda item: item[2])
    return SarimaSearchResult(
        best_model=best_model,
        criterion=criterion,
        best_score=best_score,
        leaderboard=leaderboard,
    )
