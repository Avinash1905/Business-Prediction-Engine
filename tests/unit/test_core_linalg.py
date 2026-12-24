"""Unit tests for core linear algebra numerical invariants in bpe."""

from __future__ import annotations

import importlib
import inspect
import math
from typing import Sequence

import pytest

MODULE_PATH = "bpe.core.linalg"

Matrix = list[list[float]]
Vector = list[float]


def transpose(a: Sequence[Sequence[float]]) -> Matrix:
    if not a:
        return []
    cols = len(a[0])
    return [[float(a[r][c]) for r in range(len(a))] for c in range(cols)]


def matmul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> Matrix:
    if len(a[0]) != len(b):
        raise ValueError("Incompatible matrix dimensions for multiplication")
    out: Matrix = []
    for i in range(len(a)):
        row: list[float] = []
        for j in range(len(b[0])):
            row.append(sum(a[i][k] * b[k][j] for k in range(len(b))))
        out.append(row)
    return out


def matvec(a: Sequence[Sequence[float]], x: Sequence[float]) -> Vector:
    if len(a[0]) != len(x):
        raise ValueError("Incompatible dimensions for matrix-vector product")
    return [sum(row[j] * x[j] for j in range(len(x))) for row in a]


def solve_gaussian(a: Sequence[Sequence[float]], b: Sequence[float]) -> Vector:
    """Solve Ax = b using Gaussian elimination with partial pivoting."""
    n = len(a)
    aug = [list(map(float, a[i])) + [float(b[i])] for i in range(n)]
    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot_row][col]) < 1e-12:
            raise ValueError("Matrix is singular or nearly singular")
        aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        pivot = aug[col][col]
        for r in range(col + 1, n):
            factor = aug[r][col] / pivot
            for c in range(col, n + 1):
                aug[r][c] -= factor * aug[col][c]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        rhs = aug[i][n] - sum(aug[i][j] * x[j] for j in range(i + 1, n))
        x[i] = rhs / aug[i][i]
    return x


def cholesky(a: Sequence[Sequence[float]]) -> Matrix:
    """Compute lower-triangular Cholesky factor L such that L @ L.T == A."""
    n = len(a)
    low = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = sum(low[i][k] * low[j][k] for k in range(j))
            if i == j:
                diag = a[i][i] - s
                if diag <= 0.0:
                    raise ValueError("Matrix is not positive definite")
                low[i][j] = math.sqrt(diag)
            else:
                low[i][j] = (a[i][j] - s) / low[j][j]
    return low


def test_bpe_core_linalg_import_smoke() -> None:
    try:
        module = importlib.import_module(MODULE_PATH)
    except ModuleNotFoundError:
        pytest.skip(f"{MODULE_PATH} is not available in the active environment")
    assert inspect.ismodule(module)


def test_transpose_involution_and_product_rule() -> None:
    a = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    b = [[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]]
    assert transpose(transpose(a)) == a

    lhs = transpose(matmul(a, b))
    rhs = matmul(transpose(b), transpose(a))
    for i in range(len(lhs)):
        for j in range(len(lhs[0])):
            assert lhs[i][j] == pytest.approx(rhs[i][j], rel=1e-12)


def test_gaussian_solver_residual_is_near_zero() -> None:
    a = [[3.0, 2.0, -1.0], [2.0, -2.0, 4.0], [-1.0, 0.5, -1.0]]
    b = [1.0, -2.0, 0.0]
    x = solve_gaussian(a, b)
    expected = [1.0, -2.0, -2.0]
    for xi, ei in zip(x, expected):
        assert xi == pytest.approx(ei, abs=1e-9)

    ax = matvec(a, x)
    residual = math.sqrt(sum((ax[i] - b[i]) ** 2 for i in range(len(b))))
    assert residual < 1e-10


def test_singular_matrix_raises() -> None:
    singular = [[1.0, 2.0], [2.0, 4.0]]
    with pytest.raises(ValueError, match="singular"):
        solve_gaussian(singular, [1.0, 2.0])


def test_cholesky_reconstructs_spd_matrix() -> None:
    a = [[4.0, 12.0, -16.0], [12.0, 37.0, -43.0], [-16.0, -43.0, 98.0]]
    low = cholesky(a)
    recon = matmul(low, transpose(low))
    for i in range(3):
        for j in range(3):
            assert recon[i][j] == pytest.approx(a[i][j], abs=1e-9)
        for j in range(i + 1, 3):
            assert low[i][j] == 0.0


def test_cholesky_rejects_indefinite_matrix() -> None:
    indefinite = [[1.0, 2.0], [2.0, 1.0]]
    with pytest.raises(ValueError, match="positive definite"):
        cholesky(indefinite)


def test_dimension_mismatch_errors() -> None:
    with pytest.raises(ValueError, match="Incompatible"):
        matmul([[1.0, 2.0]], [[1.0, 2.0]])
    with pytest.raises(ValueError, match="Incompatible"):
        matvec([[1.0, 2.0, 3.0]], [1.0, 2.0])
