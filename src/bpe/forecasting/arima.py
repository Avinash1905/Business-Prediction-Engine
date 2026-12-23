"""AR, MA, and ARIMA(p, d, q) forecasting with Yule-Walker and gradient descent."""

from __future__ import annotations

import math
from typing import Sequence

from bpe.forecasting.baselines import (
    BaseForecaster,
    ForecastResult,
    validate_horizon,
    validate_series,
)


def difference(series: Sequence[float], order: int = 1) -> tuple[list[float], list[float]]:
    """Apply forward differencing ``order`` times and return tail seeds for inversion."""
    if order < 0:
        raise ValueError(f"order must be >= 0, got {order}")
    work = [float(x) for x in series]
    tails: list[float] = []
    for _ in range(order):
        if len(work) < 2:
            raise ValueError("series too short for requested differencing order")
        tails.append(work[-1])
        work = [work[i] - work[i - 1] for i in range(1, len(work))]
    return work, tails


def undifference(diffs: Sequence[float], tails: Sequence[float]) -> list[float]:
    """Invert ``difference`` to recover multi-step forecasts on the original scale."""
    out = [float(x) for x in diffs]
    for last_val in reversed(tails):
        rebuilt: list[float] = []
        acc = last_val
        for d in out:
            acc += d
            rebuilt.append(acc)
        out = rebuilt
    return out


def autocovariance(series: Sequence[float], max_lag: int) -> list[float]:
    """Compute biased sample autocovariance for lags 0..max_lag."""
    n = len(series)
    mean = math.fsum(series) / n
    centered = [x - mean for x in series]
    acov: list[float] = []
    for lag in range(max_lag + 1):
        s = math.fsum(centered[i] * centered[i - lag] for i in range(lag, n))
        acov.append(s / n)
    return acov


def yule_walker(series: Sequence[float], order: int) -> list[float]:
    """Estimate AR(p) coefficients using Levinson-Durbin recursion."""
    if order <= 0:
        return []
    acov = autocovariance(series, order)
    if acov[0] <= 1e-12:
        return [0.0] * order

    phi = [0.0] * order
    error = acov[0]
    for k in range(1, order + 1):
        num = acov[k] - math.fsum(phi[j] * acov[k - 1 - j] for j in range(k - 1))
        kappa = num / error if abs(error) > 1e-12 else 0.0
        kappa = max(-0.98, min(0.98, kappa))
        prev = list(phi)
        phi[k - 1] = kappa
        for j in range(k - 1):
            phi[j] = prev[j] - kappa * prev[k - 2 - j]
        error *= max(1e-9, 1.0 - kappa * kappa)
    return phi


class ARIMAForecaster(BaseForecaster):
    """ARIMA(p, d, q) model fitted via Yule-Walker (AR) or conditional sum-of-squares GD."""

    def __init__(
        self,
        order: tuple[int, int, int] = (1, 0, 0),
        learning_rate: float = 0.05,
        max_iter: int = 300,
        tol: float = 1e-7,
        l2_penalty: float = 1e-3,
    ) -> None:
        super().__init__()
        p, d, q = order
        if p < 0 or d < 0 or q < 0:
            raise ValueError(f"ARIMA orders must be non-negative, got {order}")
        self.order = (p, d, q)
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol
        self.l2_penalty = l2_penalty

        self.ar_params_: list[float] = []
        self.ma_params_: list[float] = []
        self.intercept_: float = 0.0
        self.sigma2_: float = 0.0
        self.aic_: float = math.inf
        self.bic_: float = math.inf
        self._diff_series: list[float] = []
        self._diff_tails: list[float] = []
        self._diff_residuals: list[float] = []

    @property
    def name(self) -> str:
        p, d, q = self.order
        return f"arima({p},{d},{q})"

    @staticmethod
    def _compute_residuals(
        y: Sequence[float],
        mean: float,
        ar: Sequence[float],
        ma: Sequence[float],
    ) -> list[float]:
        p, q = len(ar), len(ma)
        n = len(y)
        res = [0.0] * n
        for t in range(n):
            pred = mean
            for i in range(p):
                if t - 1 - i >= 0:
                    pred += ar[i] * (y[t - 1 - i] - mean)
            for j in range(q):
                if t - 1 - j >= 0:
                    pred += ma[j] * res[t - 1 - j]
            res[t] = y[t] - pred
        return res

    def _fit_css_gd(
        self, y: Sequence[float], init_ar: list[float], init_ma: list[float]
    ) -> tuple[list[float], list[float], float, list[float]]:
        p, q = len(init_ar), len(init_ma)
        n = len(y)
        ar = list(init_ar)
        ma = list(init_ma)
        mean = math.fsum(y) / n

        def loss(params: list[float]) -> float:
            a, m = params[:p], params[p:]
            r = self._compute_residuals(y, mean, a, m)
            start = max(p, q)
            eff = r[start:] if start < n else r
            mse = math.fsum(e * e for e in eff) / max(1, len(eff))
            reg = self.l2_penalty * math.fsum(v * v for v in params)
            return mse + reg

        params = ar + ma
        if not params:
            res = self._compute_residuals(y, mean, ar, ma)
            return ar, ma, mean, res

        eps = 1e-5
        lr = self.learning_rate
        prev_loss = loss(params)
        for _ in range(self.max_iter):
            grads = [0.0] * len(params)
            for idx in range(len(params)):
                p_plus = list(params)
                p_minus = list(params)
                p_plus[idx] += eps
                p_minus[idx] -= eps
                grads[idx] = (loss(p_plus) - loss(p_minus)) / (2.0 * eps)

            cand = [max(-0.95, min(0.95, v - lr * g)) for v, g in zip(params, grads)]
            cand_loss = loss(cand)
            if cand_loss <= prev_loss:
                delta = prev_loss - cand_loss
                params = cand
                prev_loss = cand_loss
                lr = min(self.learning_rate * 2.0, lr * 1.05)
                if delta < self.tol:
                    break
            else:
                lr *= 0.5
                if lr < 1e-6:
                    break

        ar = params[:p]
        ma = params[p:]
        res = self._compute_residuals(y, mean, ar, ma)
        return ar, ma, mean, res

    def fit(self, series: Sequence[float]) -> ARIMAForecaster:
        p, d, q = self.order
        min_len = max(p, q, 1) + d + 2
        values = validate_series(series, min_length=min_len)
        self._history = values

        diff_y, tails = difference(values, d)
        self._diff_series = diff_y
        self._diff_tails = tails

        init_ar = yule_walker(diff_y, p) if p > 0 else []
        init_ma = [0.0] * q

        if q == 0:
            mean = math.fsum(diff_y) / len(diff_y)
            ar, ma = init_ar, []
            res = self._compute_residuals(diff_y, mean, ar, ma)
        else:
            ar, ma, mean, res = self._fit_css_gd(diff_y, init_ar, init_ma)

        self.ar_params_ = ar
        self.ma_params_ = ma
        self.intercept_ = mean
        self._diff_residuals = res

        start = max(p, q)
        eff = res[start:] if start < len(res) else res
        n_eff = max(1, len(eff))
        sse = math.fsum(e * e for e in eff)
        sigma2 = max(1e-12, sse / n_eff)
        self.sigma2_ = sigma2

        k = p + q + 1
        log_lik = -0.5 * n_eff * (math.log(2.0 * math.pi * sigma2) + 1.0)
        self.aic_ = 2.0 * k - 2.0 * log_lik
        self.bic_ = k * math.log(max(2, n_eff)) - 2.0 * log_lik

        # Build aligned in-sample fitted values on original scale when possible.
        fitted_diff = [y_i - r_i for y_i, r_i in zip(diff_y, res)]
        if d == 0:
            self._fitted_values = fitted_diff
        else:
            self._fitted_values = [math.nan] * len(values)
            if d == 1:
                for i in range(1, len(values)):
                    self._fitted_values[i] = values[i - 1] + fitted_diff[i - 1]
        self._fitted = True
        return self

    def predict(self, horizon: int) -> ForecastResult:
        self._require_fitted()
        h = validate_horizon(horizon)
        p, d, q = self.order

        y_buf = list(self._diff_series)
        r_buf = list(self._diff_residuals)
        mean = self.intercept_
        diff_preds: list[float] = []

        for _ in range(h):
            pred = mean
            for i in range(p):
                if len(y_buf) - 1 - i >= 0:
                    pred += self.ar_params_[i] * (y_buf[-1 - i] - mean)
            for j in range(q):
                if len(r_buf) - 1 - j >= 0:
                    pred += self.ma_params_[j] * r_buf[-1 - j]
            diff_preds.append(pred)
            y_buf.append(pred)
            r_buf.append(0.0)

        point = undifference(diff_preds, self._diff_tails) if d > 0 else diff_preds
        return ForecastResult(
            point=point,
            horizon=h,
            model_name=self.name,
            fitted=list(self._fitted_values),
            metadata={
                "order": self.order,
                "ar_params": list(self.ar_params_),
                "ma_params": list(self.ma_params_),
                "intercept": self.intercept_,
                "sigma2": self.sigma2_,
                "aic": self.aic_,
                "bic": self.bic_,
            },
        )
