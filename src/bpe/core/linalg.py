"""Pure-Python vector, matrix, and statistical utilities for ``bpe``."""

from __future__ import annotations

import math
from typing import Sequence

Vector = Sequence[float]
Matrix = Sequence[Sequence[float]]


def _require_same_length(a: Vector, b: Vector) -> None:
    if len(a) != len(b):
        raise ValueError(f"Vector length mismatch: {len(a)} != {len(b)}")


def dot(a: Vector, b: Vector) -> float:
    """Compute the Euclidean inner product of two vectors."""
    _require_same_length(a, b)
    return math.fsum(x * y for x, y in zip(a, b))


def norm(a: Vector, p: float = 2.0) -> float:
    """Compute the Lp vector norm (supports p=1, p=2, or general positive p)."""
    if not a:
        return 0.0
    if p <= 0:
        raise ValueError(f"Norm order p must be > 0, got {p}")
    if math.isinf(p):
        return max(abs(x) for x in a)
    if p == 1.0:
        return math.fsum(abs(x) for x in a)
    if p == 2.0:
        return math.sqrt(math.fsum(x * x for x in a))
    return math.fsum(abs(x) ** p for x in a) ** (1.0 / p)


def vec_add(a: Vector, b: Vector) -> list[float]:
    """Element-wise vector addition."""
    _require_same_length(a, b)
    return [x + y for x, y in zip(a, b)]


def vec_sub(a: Vector, b: Vector) -> list[float]:
    """Element-wise vector subtraction."""
    _require_same_length(a, b)
    return [x - y for x, y in zip(a, b)]


def vec_scale(a: Vector, scalar: float) -> list[float]:
    """Multiply every vector element by ``scalar``."""
    return [x * scalar for x in a]


def mean(values: Vector) -> float:
    """Return the arithmetic mean of ``values``."""
    if not values:
        raise ValueError("Cannot compute mean of an empty sequence")
    return math.fsum(values) / len(values)


def variance(values: Vector, *, ddof: int = 1) -> float:
    """Compute sample (``ddof=1``) or population (``ddof=0``) variance."""
    n = len(values)
    if n <= ddof:
        raise ValueError(f"Need more than {ddof} observations to compute variance, got {n}")
    mu = mean(values)
    return math.fsum((x - mu) ** 2 for x in values) / (n - ddof)


def std(values: Vector, *, ddof: int = 1) -> float:
    """Compute sample or population standard deviation."""
    return math.sqrt(max(0.0, variance(values, ddof=ddof)))


def quantile(values: Vector, q: float) -> float:
    """Compute linear-interpolated quantile ``q`` in ``[0, 1]``."""
    if not values:
        raise ValueError("Cannot compute quantile of an empty sequence")
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"Quantile q must be in [0, 1], got {q}")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = q * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ordered[lo]
    weight = pos - lo
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight


def median(values: Vector) -> float:
    """Compute the median of ``values``."""
    return quantile(values, 0.5)


def iqr(values: Vector) -> float:
    """Compute the interquartile range (Q3 - Q1)."""
    return quantile(values, 0.75) - quantile(values, 0.25)


def skewness(values: Vector) -> float:
    """Compute Fisher-Pearson sample skewness coefficient."""
    n = len(values)
    if n < 3:
        return 0.0
    mu = mean(values)
    sigma = std(values, ddof=0)
    if sigma == 0.0:
        return 0.0
    m3 = math.fsum(((x - mu) / sigma) ** 3 for x in values) / n
    correction = math.sqrt(n * (n - 1)) / (n - 2)
    return correction * m3


def kurtosis(values: Vector, *, excess: bool = True) -> float:
    """Compute kurtosis (excess kurtosis by default, normal distribution = 0)."""
    n = len(values)
    if n < 4:
        return 0.0
    mu = mean(values)
    sigma = std(values, ddof=0)
    if sigma == 0.0:
        return 0.0
    m4 = math.fsum(((x - mu) / sigma) ** 4 for x in values) / n
    return m4 - 3.0 if excess else m4


def covariance(x: Vector, y: Vector, *, ddof: int = 1) -> float:
    """Compute covariance between paired sequences ``x`` and ``y``."""
    _require_same_length(x, y)
    n = len(x)
    if n <= ddof:
        raise ValueError(f"Need more than {ddof} observations for covariance, got {n}")
    mx = mean(x)
    my = mean(y)
    return math.fsum((a - mx) * (b - my) for a, b in zip(x, y)) / (n - ddof)


def correlation(x: Vector, y: Vector) -> float:
    """Compute Pearson correlation coefficient between ``x`` and ``y``."""
    _require_same_length(x, y)
    if len(x) < 2:
        return 0.0
    sx = std(x, ddof=0)
    sy = std(y, ddof=0)
    if sx == 0.0 or sy == 0.0:
        return 0.0
    return max(-1.0, min(1.0, covariance(x, y, ddof=0) / (sx * sy)))


def autocorrelation(values: Vector, lag: int) -> float:
    """Compute sample autocorrelation at the specified positive ``lag``."""
    n = len(values)
    if lag < 0:
        raise ValueError(f"lag must be >= 0, got {lag}")
    if lag == 0:
        return 1.0
    if lag >= n:
        return 0.0
    mu = mean(values)
    denom = math.fsum((x - mu) ** 2 for x in values)
    if denom == 0.0:
        return 0.0
    num = math.fsum((values[t] - mu) * (values[t - lag] - mu) for t in range(lag, n))
    return num / denom


def weighted_moving_average(values: Vector, weights: Vector) -> float:
    """Compute weighted average of ``values`` with non-negative ``weights``."""
    _require_same_length(values, weights)
    w_sum = math.fsum(weights)
    if w_sum == 0.0:
        raise ValueError("Sum of weights must be non-zero")
    return math.fsum(v * w for v, w in zip(values, weights)) / w_sum


def zscore_list(values: Vector, *, ddof: int = 0) -> list[float]:
    """Standardize a numeric sequence to zero mean and unit variance."""
    if not values:
        return []
    if len(values) <= ddof:
        return [0.0 for _ in values]
    mu = mean(values)
    sigma = std(values, ddof=ddof)
    if sigma == 0.0:
        return [0.0 for _ in values]
    return [(x - mu) / sigma for x in values]


def softmax(values: Vector) -> list[float]:
    """Numerically stable softmax transform."""
    if not values:
        return []
    pivot = max(values)
    exps = [math.exp(x - pivot) for x in values]
    total = math.fsum(exps)
    return [e / total for e in exps]


def identity(size: int) -> list[list[float]]:
    """Construct a ``size x size`` identity matrix."""
    if size < 0:
        raise ValueError(f"Matrix size must be >= 0, got {size}")
    return [[1.0 if i == j else 0.0 for j in range(size)] for i in range(size)]


def transpose(matrix: Matrix) -> list[list[float]]:
    """Return the transpose of a rectangular 2D matrix."""
    if not matrix:
        return []
    cols = len(matrix[0])
    return [[float(row[j]) for row in matrix] for j in range(cols)]


def mat_mul(a: Matrix, b: Matrix) -> list[list[float]]:
    """Multiply matrices ``a`` (m x k) and ``b`` (k x n)."""
    if not a or not b:
        return []
    k = len(a[0])
    if len(b) != k:
        raise ValueError(f"Incompatible matrix dimensions: ({len(a)}x{k}) @ ({len(b)}x{len(b[0])})")
    b_t = transpose(b)
    return [[dot(row, col) for col in b_t] for row in a]


def mat_vec(matrix: Matrix, vector: Vector) -> list[float]:
    """Multiply a 2D matrix by a column vector."""
    return [dot(row, vector) for row in matrix]


def solve_linear_system(a: Matrix, b: Vector) -> list[float]:
    """Solve ``A x = b`` via Gaussian elimination with partial pivoting."""
    n = len(a)
    if n == 0:
        return []
    if len(b) != n:
        raise ValueError(f"Dimension mismatch: A is {n}x{n}, b has length {len(b)}")
    aug = [list(map(float, a[i])) + [float(b[i])] for i in range(n)]

    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot_row][col]) < 1e-12:
            raise ValueError("Matrix is singular or nearly singular")
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        pivot = aug[col][col]
        for row in range(col + 1, n):
            factor = aug[row][col] / pivot
            if factor == 0.0:
                continue
            for j in range(col, n + 1):
                aug[row][j] -= factor * aug[col][j]

    solution = [0.0] * n
    for i in range(n - 1, -1, -1):
        rhs = aug[i][n] - math.fsum(aug[i][j] * solution[j] for j in range(i + 1, n))
        solution[i] = rhs / aug[i][i]
    return solution


def ridge_fit(
    x: Matrix,
    y: Vector,
    *,
    alpha: float = 0.0,
    fit_intercept: bool = True,
) -> tuple[list[float], float]:
    """Fit ordinary or ridge linear regression using normal equations.

    Returns ``(coefficients, intercept)``.
    """
    if not x or len(x) != len(y):
        raise ValueError("Design matrix rows must match target vector length")
    if alpha < 0.0:
        raise ValueError(f"Regularization alpha must be >= 0, got {alpha}")
    p = len(x[0])
    design = [list(map(float, row)) + ([1.0] if fit_intercept else []) for row in x]
    xt = transpose(design)
    xtx = mat_mul(xt, design)
    for i in range(p):
        xtx[i][i] += alpha
    # Tiny jitter protects against exact collinearity when alpha == 0
    if alpha == 0.0:
        for i in range(len(xtx)):
            xtx[i][i] += 1e-10
    xty = mat_vec(xt, y)
    params = solve_linear_system(xtx, xty)
    if fit_intercept:
        return params[:-1], params[-1]
    return params, 0.0


def ols_fit(x: Matrix, y: Vector, *, fit_intercept: bool = True) -> tuple[list[float], float]:
    """Fit ordinary least squares linear regression."""
    return ridge_fit(x, y, alpha=0.0, fit_intercept=fit_intercept)


__all__ = [
    "Matrix",
    "Vector",
    "autocorrelation",
    "correlation",
    "covariance",
    "dot",
    "identity",
    "iqr",
    "kurtosis",
    "mat_mul",
    "mat_vec",
    "mean",
    "median",
    "norm",
    "ols_fit",
    "quantile",
    "ridge_fit",
    "skewness",
    "softmax",
    "solve_linear_system",
    "std",
    "transpose",
    "variance",
    "vec_add",
    "vec_scale",
    "vec_sub",
    "weighted_moving_average",
    "zscore_list",
]
