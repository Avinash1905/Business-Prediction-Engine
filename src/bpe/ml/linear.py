"""Linear, Ridge, Lasso, and ElasticNet regression estimators."""

from __future__ import annotations

import math
from typing import Sequence

from bpe.ml.base import BaseEstimator, Matrix, ModelMetadata, r2_score, validate_x, validate_xy


def _solve_system(a: Matrix, b: list[float]) -> list[float]:
    n = len(b)
    aug = [a[i][:] + [b[i]] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            aug[pivot][col] = 1e-12
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
        diag = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= diag
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor == 0.0:
                continue
            for j in range(col, n + 1):
                aug[r][j] -= factor * aug[col][j]
    return [aug[i][n] for i in range(n)]


def _soft_threshold(rho: float, threshold: float) -> float:
    if rho < -threshold:
        return rho + threshold
    if rho > threshold:
        return rho - threshold
    return 0.0


def _fit_closed_form(x_mat: Matrix, y: list[float], alpha: float, fit_intercept: bool) -> tuple[list[float], float]:
    n = len(x_mat)
    p = len(x_mat[0])
    if fit_intercept:
        x_mean = [math.fsum(row[j] for row in x_mat) / n for j in range(p)]
        y_mean = math.fsum(y) / n
        xc = [[row[j] - x_mean[j] for j in range(p)] for row in x_mat]
        yc = [yi - y_mean for yi in y]
    else:
        x_mean = [0.0] * p
        y_mean = 0.0
        xc = x_mat
        yc = y

    xtx = [[0.0] * p for _ in range(p)]
    xty = [0.0] * p
    for row, yi in zip(xc, yc):
        for i in range(p):
            ri = row[i]
            xty[i] += ri * yi
            for j in range(i, p):
                xtx[i][j] += ri * row[j]

    for i in range(p):
        for j in range(i):
            xtx[i][j] = xtx[j][i]
        xtx[i][i] += alpha

    coef = _solve_system(xtx, xty)
    intercept = y_mean - math.fsum(c * m for c, m in zip(coef, x_mean)) if fit_intercept else 0.0
    return coef, intercept


class LinearRegression(BaseEstimator):
    """Ordinary least squares linear regression."""

    def __init__(self, fit_intercept: bool = True) -> None:
        super().__init__()
        self.fit_intercept = fit_intercept
        self.coef_: list[float] = []
        self.intercept_: float = 0.0

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> LinearRegression:
        x_mat, y_vec = validate_xy(X, y, numeric_target=True)
        self.coef_, self.intercept_ = _fit_closed_form(
            x_mat, y_vec, alpha=1e-10, fit_intercept=self.fit_intercept
        )
        self.n_features_in_ = len(x_mat[0])
        self.metadata_ = ModelMetadata(
            model_name="LinearRegression",
            task="regression",
            n_samples=len(x_mat),
            n_features=self.n_features_in_,
            params=self.get_params(),
        )
        self._fitted = True
        return self

    def predict(self, X: Sequence[Sequence[float]]) -> list[float]:
        self._require_fitted()
        x_mat = validate_x(X, expected_features=self.n_features_in_)
        return [
            self.intercept_ + math.fsum(c * v for c, v in zip(self.coef_, row))
            for row in x_mat
        ]

    def score(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> float:
        return r2_score(y, self.predict(X))


class RidgeRegression(LinearRegression):
    """L2-regularized linear regression (Tikhonov regularization)."""

    def __init__(self, alpha: float = 1.0, fit_intercept: bool = True) -> None:
        super().__init__(fit_intercept=fit_intercept)
        if alpha < 0.0:
            raise ValueError(f"alpha must be >= 0, got {alpha}")
        self.alpha = alpha

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> RidgeRegression:
        x_mat, y_vec = validate_xy(X, y, numeric_target=True)
        self.coef_, self.intercept_ = _fit_closed_form(
            x_mat, y_vec, alpha=self.alpha, fit_intercept=self.fit_intercept
        )
        self.n_features_in_ = len(x_mat[0])
        self.metadata_ = ModelMetadata(
            model_name="RidgeRegression",
            task="regression",
            n_samples=len(x_mat),
            n_features=self.n_features_in_,
            params=self.get_params(),
        )
        self._fitted = True
        return self


class ElasticNetRegression(BaseEstimator):
    """Linear regression with combined L1 and L2 penalties via coordinate descent."""

    def __init__(
        self,
        alpha: float = 1.0,
        l1_ratio: float = 0.5,
        fit_intercept: bool = True,
        max_iter: int = 1000,
        tol: float = 1e-6,
    ) -> None:
        super().__init__()
        if alpha < 0.0:
            raise ValueError(f"alpha must be >= 0, got {alpha}")
        if not (0.0 <= l1_ratio <= 1.0):
            raise ValueError(f"l1_ratio must be in [0, 1], got {l1_ratio}")
        if max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {max_iter}")
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.fit_intercept = fit_intercept
        self.max_iter = max_iter
        self.tol = tol
        self.coef_: list[float] = []
        self.intercept_: float = 0.0
        self.n_iter_: int = 0

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> ElasticNetRegression:
        x_mat, y_vec = validate_xy(X, y, numeric_target=True)
        n = len(x_mat)
        p = len(x_mat[0])

        if self.fit_intercept:
            x_mean = [math.fsum(row[j] for row in x_mat) / n for j in range(p)]
            y_mean = math.fsum(y_vec) / n
            xc = [[row[j] - x_mean[j] for j in range(p)] for row in x_mat]
            yc = [yi - y_mean for yi in y_vec]
        else:
            x_mean = [0.0] * p
            y_mean = 0.0
            xc = [row[:] for row in x_mat]
            yc = list(y_vec)

        l1_pen = self.alpha * self.l1_ratio
        l2_pen = self.alpha * (1.0 - self.l1_ratio)
        col_norm = [math.fsum(xc[i][j] ** 2 for i in range(n)) / n for j in range(p)]

        weights = [0.0] * p
        residuals = list(yc)
        it = 0
        for it in range(1, self.max_iter + 1):
            max_delta = 0.0
            for j in range(p):
                denom = col_norm[j] + l2_pen
                if denom <= 1e-12:
                    continue
                old_w = weights[j]
                rho = math.fsum(xc[i][j] * (residuals[i] + old_w * xc[i][j]) for i in range(n)) / n
                new_w = _soft_threshold(rho, l1_pen) / denom
                delta = new_w - old_w
                if delta != 0.0:
                    for i in range(n):
                        residuals[i] -= delta * xc[i][j]
                    weights[j] = new_w
                    max_delta = max(max_delta, abs(delta))
            if max_delta < self.tol:
                break

        self.coef_ = weights
        self.intercept_ = (
            y_mean - math.fsum(c * m for c, m in zip(weights, x_mean)) if self.fit_intercept else 0.0
        )
        self.n_iter_ = it
        self.n_features_in_ = p
        self.metadata_ = ModelMetadata(
            model_name=self.__class__.__name__,
            task="regression",
            n_samples=n,
            n_features=p,
            params=self.get_params(),
            extra={"n_iter": it},
        )
        self._fitted = True
        return self

    def predict(self, X: Sequence[Sequence[float]]) -> list[float]:
        self._require_fitted()
        x_mat = validate_x(X, expected_features=self.n_features_in_)
        return [
            self.intercept_ + math.fsum(c * v for c, v in zip(self.coef_, row))
            for row in x_mat
        ]

    def score(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> float:
        return r2_score(y, self.predict(X))


class LassoRegression(ElasticNetRegression):
    """L1-regularized linear regression promoting sparse feature weights."""

    def __init__(
        self,
        alpha: float = 1.0,
        fit_intercept: bool = True,
        max_iter: int = 1000,
        tol: float = 1e-6,
    ) -> None:
        super().__init__(
            alpha=alpha,
            l1_ratio=1.0,
            fit_intercept=fit_intercept,
            max_iter=max_iter,
            tol=tol,
        )
