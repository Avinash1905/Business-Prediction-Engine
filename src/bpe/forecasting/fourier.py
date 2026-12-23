"""Fourier harmonic seasonality and polynomial trend regression forecaster."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from bpe.forecasting.baselines import (
    BaseForecaster,
    ForecastResult,
    validate_horizon,
    validate_series,
)


@dataclass(frozen=True)
class SeasonalTerm:
    """Defines a periodic component approximated by ``harmonics`` sin/cos pairs."""

    period: float
    harmonics: int

    def __post_init__(self) -> None:
        if self.period <= 1.0:
            raise ValueError(f"period must be > 1, got {self.period}")
        if self.harmonics < 1:
            raise ValueError(f"harmonics must be >= 1, got {self.harmonics}")
        if 2 * self.harmonics > self.period:
            raise ValueError(
                f"harmonics={self.harmonics} exceeds Nyquist limit for period={self.period}"
            )


def _solve_linear_system(a: list[list[float]], b: list[float]) -> list[float]:
    """Solve ``A x = b`` via Gaussian elimination with partial pivoting."""
    n = len(b)
    mat = [row[:] + [b[i]] for i, row in enumerate(a)]

    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(mat[r][col]))
        if abs(mat[pivot][col]) < 1e-12:
            mat[pivot][col] = 1e-12
        if pivot != col:
            mat[col], mat[pivot] = mat[pivot], mat[col]
        diag = mat[col][col]
        for j in range(col, n + 1):
            mat[col][j] /= diag
        for r in range(n):
            if r == col:
                continue
            factor = mat[r][col]
            if factor == 0.0:
                continue
            for j in range(col, n + 1):
                mat[r][j] -= factor * mat[col][j]

    return [mat[i][n] for i in range(n)]


def fourier_features(t: float, terms: Sequence[SeasonalTerm]) -> list[float]:
    """Generate sine and cosine harmonic features at time index ``t``."""
    feats: list[float] = []
    two_pi = 2.0 * math.pi
    for term in terms:
        omega = two_pi / term.period
        for k in range(1, term.harmonics + 1):
            angle = omega * k * t
            feats.append(math.sin(angle))
            feats.append(math.cos(angle))
    return feats


class FourierTrendForecaster(BaseForecaster):
    """Linear/polynomial trend combined with multi-period Fourier harmonics."""

    def __init__(
        self,
        seasonal_terms: Sequence[SeasonalTerm] | None = None,
        period: float | None = None,
        harmonics: int = 3,
        trend_degree: int = 1,
        ridge_alpha: float = 1e-4,
    ) -> None:
        super().__init__()
        if seasonal_terms is not None:
            self.seasonal_terms = list(seasonal_terms)
        elif period is not None:
            self.seasonal_terms = [SeasonalTerm(period=period, harmonics=harmonics)]
        else:
            raise ValueError("Provide either seasonal_terms or period")
        if trend_degree < 0:
            raise ValueError(f"trend_degree must be >= 0, got {trend_degree}")
        if ridge_alpha < 0.0:
            raise ValueError(f"ridge_alpha must be >= 0, got {ridge_alpha}")

        self.trend_degree = trend_degree
        self.ridge_alpha = ridge_alpha
        self.coefficients_: list[float] = []
        self._n_obs = 0
        self._scale_t = 1.0

    @property
    def name(self) -> str:
        desc = ",".join(f"{t.period:g}:{t.harmonics}" for t in self.seasonal_terms)
        return f"fourier(deg={self.trend_degree},terms=[{desc}])"

    def _design_row(self, t: int) -> list[float]:
        # Scale polynomial time coordinates to avoid ill-conditioning.
        scaled = t / self._scale_t
        row = [1.0]
        for deg in range(1, self.trend_degree + 1):
            row.append(scaled**deg)
        row.extend(fourier_features(float(t), self.seasonal_terms))
        return row

    def fit(self, series: Sequence[float]) -> FourierTrendForecaster:
        n_features = 1 + self.trend_degree + 2 * sum(t.harmonics for t in self.seasonal_terms)
        values = validate_series(series, min_length=max(2, n_features))
        n = len(values)
        self._history = values
        self._n_obs = n
        self._scale_t = float(max(1, n - 1))

        design = [self._design_row(t) for t in range(n)]
        p = len(design[0])

        xtx = [[0.0] * p for _ in range(p)]
        xty = [0.0] * p
        for row, y in zip(design, values):
            for i in range(p):
                ri = row[i]
                xty[i] += ri * y
                for j in range(i, p):
                    xtx[i][j] += ri * row[j]

        for i in range(p):
            for j in range(i):
                xtx[i][j] = xtx[j][i]
            # Do not penalize the intercept term.
            if i > 0:
                xtx[i][i] += self.ridge_alpha

        self.coefficients_ = _solve_linear_system(xtx, xty)
        self._fitted_values = [
            math.fsum(c * x for c, x in zip(self.coefficients_, row)) for row in design
        ]
        self._fitted = True
        return self

    def predict(self, horizon: int) -> ForecastResult:
        self._require_fitted()
        h = validate_horizon(horizon)
        point: list[float] = []
        for step in range(h):
            t = self._n_obs + step
            row = self._design_row(t)
            point.append(math.fsum(c * x for c, x in zip(self.coefficients_, row)))
        res = self.residuals
        rmse = math.sqrt(math.fsum(e * e for e in res) / len(res)) if res else 0.0
        return ForecastResult(
            point=point,
            horizon=h,
            model_name=self.name,
            fitted=list(self._fitted_values),
            metadata={
                "coefficients": list(self.coefficients_),
                "trend_degree": self.trend_degree,
                "ridge_alpha": self.ridge_alpha,
                "in_sample_rmse": rmse,
            },
        )
