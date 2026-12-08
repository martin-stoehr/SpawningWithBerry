"""Torch replacements for SciPy primitives agree with the SciPy references."""

import itertools

import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp
from scipy.linalg import logm, polar
from scipy.optimize import linear_sum_assignment

from aims_berry import backend as B
from aims_berry.core import MatrixSet
from aims_berry.dynamics.hamiltonian import npi_time_derivative
from aims_berry.dynamics.quantum import _midpoint, regularized_metric, rk45_step


def _random_complex(rng, size):
    return rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size))


@pytest.mark.parametrize("size", [1, 2, 3, 5])
def test_polar_matches_scipy(size):
    matrix = _random_complex(np.random.default_rng(size), size)
    unitary, positive = (B.to_numpy(value) for value in B.polar(B.cplx(matrix)))
    reference_unitary, reference_positive = polar(matrix)
    assert np.allclose(unitary, reference_unitary, atol=1e-12)
    assert np.allclose(positive, reference_positive, atol=1e-12)


def test_unitary_logarithm_matches_scipy_including_degenerate_spectra():
    rng = np.random.default_rng(3)
    unitary, _ = polar(_random_complex(rng, 4))
    assert np.allclose(B.to_numpy(B.logm_unitary(B.cplx(unitary))), logm(unitary), atol=1e-11)
    rotation = np.diag(np.exp(1j * np.array([0.3, 0.3, -1.2])))
    basis, _ = polar(_random_complex(rng, 3))
    degenerate = basis @ rotation @ basis.conj().T
    assert np.allclose(B.to_numpy(B.logm_unitary(B.cplx(degenerate))), logm(degenerate), atol=1e-11)


def test_npi_derivative_matches_scipy_reference():
    rng = np.random.default_rng(11)
    overlap = polar(_random_complex(rng, 3))[0] * 0.97
    unitary, _ = polar(overlap)
    derivative = logm(unitary) / 0.25
    expected = 0.5 * (derivative - derivative.conj().T)
    assert np.allclose(B.to_numpy(npi_time_derivative(overlap, 0.25)), expected, atol=1e-11)


@pytest.mark.parametrize("size", [1, 2, 3, 4, 6])
def test_assignment_is_optimal(size):
    rng = np.random.default_rng(size + 20)
    score = np.abs(_random_complex(rng, size))
    permutation = B.to_numpy(B.maximum_assignment(B.real(score)))
    row, col = linear_sum_assignment(-score)
    assert np.isclose(score[np.arange(size), permutation].sum(), score[row, col].sum())
    assert sorted(permutation.tolist()) == list(range(size))


def test_assignment_prefers_identity_on_ties():
    assert B.maximum_assignment(B.real(np.ones((3, 3)))).tolist() == [0, 1, 2]
    assert next(itertools.permutations(range(2))) == (0, 1)


def test_frozen_generator_exponential_matches_dense_runge_kutta():
    rng = np.random.default_rng(5)
    frame = np.eye(3) + 0.1 * rng.normal(size=(3, 3))
    overlap = frame.T @ frame
    hamiltonian = rng.normal(size=(3, 3))
    hamiltonian = 0.5 * (hamiltonian + hamiltonian.T)
    tau = 0.01 * _random_complex(rng, 3)
    matrices = MatrixSet(overlap, hamiltonian, tau)
    coefficients = np.array([1.0, 0.2j, -0.1])
    propagated = B.to_numpy(rk45_step(coefficients, matrices, 0.7))

    midpoint = _midpoint(matrices, None)
    reference = complex(
        np.vdot(coefficients, B.to_numpy(midpoint.hamiltonian) @ coefficients)
        / np.vdot(coefficients, B.to_numpy(midpoint.overlap) @ coefficients)
    ).real
    _, s_minus_half, _ = regularized_metric(midpoint.overlap, 1e-8)
    sinv = B.to_numpy(s_minus_half @ s_minus_half)
    effective = hamiltonian - reference * overlap - 1j * tau
    generator = -1j * sinv @ effective
    solution = solve_ivp(
        lambda _t, y: generator @ y,
        (0.0, 0.7),
        coefficients.astype(complex),
        rtol=1e-12,
        atol=1e-14,
    )
    expected = np.exp(-1j * reference * 0.7) * solution.y[:, -1]
    assert np.allclose(propagated, expected, atol=1e-10)


def test_conversions_keep_dtype_and_device():
    value = B.real([1, 2, 3])
    assert value.dtype == torch.float64 and value.device == B.get_device()
    assert B.cplx(value).dtype == torch.complex128
    with pytest.raises(TypeError):
        B.real(np.array([1j]))
    assert isinstance(B.to_numpy(value), np.ndarray)
