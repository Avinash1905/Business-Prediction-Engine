"""Hierarchical forecast reconciliation: Bottom-Up, Top-Down, and MinT."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Mapping, Sequence

Matrix = list[list[float]]
MintMethod = Literal["ols", "wls_struct", "wls_var", "shrink"]
TopDownMethod = Literal["average_proportions", "proportion_of_averages"]


def _transpose(mat: Matrix) -> Matrix:
    if not mat:
        return []
    rows, cols = len(mat), len(mat[0])
    return [[mat[r][c] for r in range(rows)] for c in range(cols)]


def _matmul(a: Matrix, b: Matrix) -> Matrix:
    rows_a, cols_a = len(a), len(a[0])
    cols_b = len(b[0])
    out = [[0.0] * cols_b for _ in range(rows_a)]
    for i in range(rows_a):
        row_a = a[i]
        for k in range(cols_a):
            aik = row_a[k]
            if aik == 0.0:
                continue
            row_b = b[k]
            for j in range(cols_b):
                out[i][j] += aik * row_b[j]
    return out


def _matvec(a: Matrix, v: Sequence[float]) -> list[float]:
    return [math.fsum(a[i][j] * v[j] for j in range(len(v))) for i in range(len(a))]


def _invert_matrix(mat: Matrix) -> Matrix:
    """Invert a square matrix using Gauss-Jordan elimination with partial pivoting."""
    n = len(mat)
    aug = [mat[i][:] + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            aug[pivot][col] += 1e-9
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
        diag = aug[col][col]
        for j in range(2 * n):
            aug[col][j] /= diag
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor == 0.0:
                continue
            for j in range(2 * n):
                aug[r][j] -= factor * aug[col][j]
    return [row[n:] for row in aug]


@dataclass(frozen=True)
class Hierarchy:
    """Hierarchical structure represented by node names and summing matrix ``S``."""

    node_names: tuple[str, ...]
    bottom_names: tuple[str, ...]
    summing_matrix: Matrix

    def __post_init__(self) -> None:
        n_total = len(self.node_names)
        n_bottom = len(self.bottom_names)
        if n_total == 0 or n_bottom == 0:
            raise ValueError("Hierarchy must have at least one node and one bottom node")
        if len(self.summing_matrix) != n_total:
            raise ValueError("summing_matrix row count must match len(node_names)")
        if any(len(row) != n_bottom for row in self.summing_matrix):
            raise ValueError("summing_matrix column count must match len(bottom_names)")

    @property
    def n_total(self) -> int:
        return len(self.node_names)

    @property
    def n_bottom(self) -> int:
        return len(self.bottom_names)

    def bottom_indices(self) -> list[int]:
        index_map = {name: i for i, name in enumerate(self.node_names)}
        return [index_map[name] for name in self.bottom_names]

    def is_coherent(
        self, forecasts: Mapping[str, Sequence[float]], tol: float = 1e-6
    ) -> bool:
        """Check whether forecasts satisfy ``y_tilde = S @ b_tilde`` within ``tol``."""
        horizon = len(next(iter(forecasts.values())))
        for t in range(horizon):
            bottom_vec = [forecasts[name][t] for name in self.bottom_names]
            implied = _matvec(self.summing_matrix, bottom_vec)
            for idx, name in enumerate(self.node_names):
                if abs(forecasts[name][t] - implied[idx]) > tol:
                    return False
        return True


def _stack_forecasts(
    hierarchy: Hierarchy, base_forecasts: Mapping[str, Sequence[float]]
) -> Matrix:
    missing = [name for name in hierarchy.node_names if name not in base_forecasts]
    if missing:
        raise ValueError(f"Missing forecasts for hierarchy nodes: {missing}")
    horizons = {len(base_forecasts[name]) for name in hierarchy.node_names}
    if len(horizons) != 1 or 0 in horizons:
        raise ValueError("All node forecasts must share the same positive horizon length")
    return [[float(x) for x in base_forecasts[name]] for name in hierarchy.node_names]


def _unstack_forecasts(hierarchy: Hierarchy, matrix: Matrix) -> dict[str, list[float]]:
    return {name: list(matrix[idx]) for idx, name in enumerate(hierarchy.node_names)}


def bottom_up_reconcile(
    hierarchy: Hierarchy,
    base_forecasts: Mapping[str, Sequence[float]],
) -> dict[str, list[float]]:
    """Aggregate bottom-level forecasts upward via the summing matrix."""
    y_hat = _stack_forecasts(hierarchy, base_forecasts)
    b_idxs = hierarchy.bottom_indices()
    bottom_mat = [y_hat[i] for i in b_idxs]
    reconciled = _matmul(hierarchy.summing_matrix, bottom_mat)
    return _unstack_forecasts(hierarchy, reconciled)


def top_down_reconcile(
    hierarchy: Hierarchy,
    base_forecasts: Mapping[str, Sequence[float]],
    history: Mapping[str, Sequence[float]],
    top_node: str | None = None,
    method: TopDownMethod = "proportion_of_averages",
) -> dict[str, list[float]]:
    """Disaggregate the top-level forecast to bottom nodes using historical shares."""
    if method not in ("average_proportions", "proportion_of_averages"):
        raise ValueError(f"Unknown top-down method: {method!r}")
    y_hat = _stack_forecasts(hierarchy, base_forecasts)
    root_name = top_node if top_node is not None else hierarchy.node_names[0]
    root_idx = hierarchy.node_names.index(root_name)
    top_fc = y_hat[root_idx]

    bottom_hist = [[float(x) for x in history[name]] for name in hierarchy.bottom_names]
    lengths = {len(row) for row in bottom_hist}
    if len(lengths) != 1 or 0 in lengths:
        raise ValueError("Historical series for bottom nodes must share equal non-zero length")
    t_len = len(bottom_hist[0])
    n_bottom = hierarchy.n_bottom

    if method == "average_proportions":
        props = [0.0] * n_bottom
        valid_steps = 0
        for t in range(t_len):
            total_t = math.fsum(bottom_hist[i][t] for i in range(n_bottom))
            if abs(total_t) > 1e-12:
                valid_steps += 1
                for i in range(n_bottom):
                    props[i] += bottom_hist[i][t] / total_t
        if valid_steps == 0:
            props = [1.0 / n_bottom] * n_bottom
        else:
            props = [p / valid_steps for p in props]
    else:
        means = [math.fsum(row) / t_len for row in bottom_hist]
        total_mean = math.fsum(means)
        if abs(total_mean) <= 1e-12:
            props = [1.0 / n_bottom] * n_bottom
        else:
            props = [m / total_mean for m in means]

    bottom_mat = [[p * val for val in top_fc] for p in props]
    reconciled = _matmul(hierarchy.summing_matrix, bottom_mat)
    return _unstack_forecasts(hierarchy, reconciled)


def _estimate_error_covariance(
    hierarchy: Hierarchy,
    residuals: Mapping[str, Sequence[float]] | None,
    method: MintMethod,
) -> Matrix:
    n = hierarchy.n_total
    s = hierarchy.summing_matrix

    if method == "ols":
        return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]

    if method == "wls_struct":
        diag = [max(1e-9, math.fsum(row)) for row in s]
        return [[diag[i] if i == j else 0.0 for j in range(n)] for i in range(n)]

    if residuals is None:
        raise ValueError(f"residuals are required for MinT method={method!r}")
    res_mat = [[float(x) for x in residuals[name]] for name in hierarchy.node_names]
    t_len = len(res_mat[0])
    if t_len < 2 or any(len(row) != t_len for row in res_mat):
        raise ValueError("residuals must share equal length >= 2 across all nodes")

    # Sample covariance matrix W_1 = (1/T) * E @ E^T
    cov = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            val = math.fsum(res_mat[i][t] * res_mat[j][t] for t in range(t_len)) / t_len
            cov[i][j] = val
            cov[j][i] = val

    if method == "wls_var":
        return [
            [max(1e-9, cov[i][i]) if i == j else 0.0 for j in range(n)]
            for i in range(n)
        ]

    # Shrinkage toward diagonal variance matrix (MinT-Shrink).
    denom = 0.0
    numer = 0.0
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            r_ij = cov[i][j]
            denom += r_ij * r_ij
            mean_prod = r_ij
            var_est = (
                math.fsum((res_mat[i][t] * res_mat[j][t] - mean_prod) ** 2 for t in range(t_len))
                / max(1, t_len - 1)
            )
            numer += var_est / t_len

    lam = max(0.0, min(1.0, numer / denom)) if denom > 1e-12 else 1.0
    shrunk = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i == j:
                shrunk[i][j] = max(1e-9, cov[i][i])
            else:
                shrunk[i][j] = (1.0 - lam) * cov[i][j]
    return shrunk


def mint_reconcile(
    hierarchy: Hierarchy,
    base_forecasts: Mapping[str, Sequence[float]],
    residuals: Mapping[str, Sequence[float]] | None = None,
    method: MintMethod = "wls_struct",
) -> dict[str, list[float]]:
    """Optimal reconciliation via MinT: ``y_tilde = S (S^T W^-1 S)^-1 S^T W^-1 y_hat``."""
    if method not in ("ols", "wls_struct", "wls_var", "shrink"):
        raise ValueError(f"Unknown MinT method: {method!r}")

    y_hat = _stack_forecasts(hierarchy, base_forecasts)
    s = hierarchy.summing_matrix
    s_t = _transpose(s)
    w = _estimate_error_covariance(hierarchy, residuals, method)
    w_inv = _invert_matrix(w)

    st_winv = _matmul(s_t, w_inv)
    st_winv_s = _matmul(st_winv, s)
    proj = _matmul(_matmul(s, _invert_matrix(st_winv_s)), st_winv)
    reconciled = _matmul(proj, y_hat)
    return _unstack_forecasts(hierarchy, reconciled)
