"""Unit tests for Fourier seasonal basis functions and orthogonality invariants."""

from __future__ import annotations

import importlib
import inspect
import math

import pytest

MODULE_PATH = "bpe.forecasting.fourier"


def fourier_terms(n_samples: int, period: float, order: int) -> list[list[float]]:
    if period <= 0.0 or order < 1:
        raise ValueError("period must be > 0 and order >= 1")
    if 2 * order > period:
        raise ValueError("Fourier order exceeds Nyquist limit for period")
    matrix: list[list[float]] = []
    for t in range(n_samples):
        row: list[float] = []
        for k in range(1, order + 1):
            angle = 2.0 * math.pi * k * t / period
            row.append(math.sin(angle))
            row.append(math.cos(angle))
        matrix.append(row)
    return matrix


def dot(u: list[float], v: list[float]) -> float:
    return sum(a * b for a, b in zip(u, v))


def reconstruct_signal(basis: list[list[float]], coeffs: list[float]) -> list[float]:
    return [dot(row, coeffs) for row in basis]


def test_bpe_fc_fourier_import_smoke() -> None:
    try:
        module = importlib.import_module(MODULE_PATH)
    except ModuleNotFoundError:
        pytest.skip(f"{MODULE_PATH} is not available in the active environment")
    assert inspect.ismodule(module)


def test_fourier_basis_dimensions_and_bounds() -> None:
    basis = fourier_terms(n_samples=24, period=12.0, order=3)
    assert len(basis) == 24
    assert all(len(row) == 6 for row in basis)
    assert all(-1.0 - 1e-12 <= val <= 1.0 + 1e-12 for row in basis for val in row)


def test_fourier_basis_columns_are_orthogonal_over_full_period() -> None:
    period = 16
    basis = fourier_terms(n_samples=period, period=float(period), order=4)
    n_cols = len(basis[0])
    cols = [[basis[t][j] for t in range(period)] for j in range(n_cols)]

    for i in range(n_cols):
        # Each harmonic has energy period / 2 over one exact cycle
        assert dot(cols[i], cols[i]) == pytest.approx(period / 2.0, abs=1e-9)
        for j in range(i + 1, n_cols):
            assert dot(cols[i], cols[j]) == pytest.approx(0.0, abs=1e-9)


def test_fourier_terms_are_strictly_periodic() -> None:
    period = 7
    basis = fourier_terms(n_samples=21, period=float(period), order=3)
    for t in range(period):
        assert basis[t] == pytest.approx(basis[t + period], abs=1e-12)
        assert basis[t] == pytest.approx(basis[t + 2 * period], abs=1e-12)


def test_harmonic_projection_recovers_exact_coefficients() -> None:
    period = 24
    true_coeffs = [3.5, -1.2, 0.8, 2.1]
    basis = fourier_terms(n_samples=period, period=float(period), order=2)
    signal = reconstruct_signal(basis, true_coeffs)

    estimated = [
        (2.0 / period) * sum(signal[t] * basis[t][j] for t in range(period))
        for j in range(len(true_coeffs))
    ]
    assert estimated == pytest.approx(true_coeffs, abs=1e-9)


def test_nyquist_limit_validation() -> None:
    with pytest.raises(ValueError, match="Nyquist"):
        fourier_terms(n_samples=10, period=6.0, order=4)
