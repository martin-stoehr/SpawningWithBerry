"""Lagrangian propagation of the frozen-Gaussian phases."""

import numpy as np
import pytest
import torch

from aims_berry import backend as B
from aims_berry.core import TrajectoryBasisFunction
from aims_berry.dynamics.gaussian import gaussian_sdot, overlap_matrix
from aims_berry.dynamics.hamiltonian import SaddlePointHamiltonian
from aims_berry.electronic.base import ElectronicStructureResult


def _tbf(x, p, state=0, phase=0.0):
    return TrajectoryBasisFunction(
        positions=[[x, 0.1, -0.2]],
        momenta=[[p, -0.3, 0.2]],
        widths=np.full((1, 3), 4.0),
        masses=np.full((1, 3), 1837.0),
        state=state,
        phase=phase,
    )


def test_lagrangian_rate_cancels_the_effective_hamiltonian_diagonal():
    basis = [_tbf(-0.1, 3.0), _tbf(0.2, -2.0, phase=0.7), _tbf(0.0, 1.0, state=1)]
    energies = np.array([-0.31, -0.12])
    for t in basis:
        t.electronic = ElectronicStructureResult(energies=energies, gradients=np.zeros((2, 1, 3)))
    velocities = [t.momenta / t.masses for t in basis]
    forces = [torch.zeros_like(t.momenta) for t in basis]
    rates = [t.lagrangian_phase_rate(energies[t.state]) for t in basis]
    assembler = SaddlePointHamiltonian("nac")

    def centroid(*_):
        return basis[0].electronic

    frozen = assembler.build(basis, centroid, velocities, forces, 1.0)
    moving = assembler.build(basis, centroid, velocities, forces, 1.0, rates)
    frozen_diag = torch.diagonal(frozen.hamiltonian - 1j * frozen.sdot)
    moving_diag = torch.diagonal(moving.hamiltonian - 1j * moving.sdot)
    assert float(frozen_diag.real.abs().min()) > 1e-3  # stiff without phases
    assert float(moving_diag.abs().max()) < 1e-14  # vanishes with them


def test_tau_with_phase_rates_matches_finite_difference_metric_derivative():
    basis = [_tbf(-0.12, 3.0, phase=0.3), _tbf(0.17, -2.0, phase=-0.4)]
    rdot = [t.momenta / t.masses for t in basis]
    pdot = [B.real([[0.02, 0.0, 0.01]]), B.real([[-0.01, 0.03, 0.0]])]
    gdot = [0.25, -0.6]
    tau = np.array(
        [
            [gaussian_sdot(a, b, rdot[j], pdot[j], gdot[j]) for j, b in enumerate(basis)]
            for a in basis
        ]
    )
    eps = 1e-6
    shifted = []
    for sign in (-1.0, 1.0):
        moved = [
            TrajectoryBasisFunction(
                positions=t.positions + sign * eps * rdot[k],
                momenta=t.momenta + sign * eps * pdot[k],
                widths=t.widths,
                masses=t.masses,
                state=0,
                phase=t.phase + sign * eps * gdot[k],
            )
            for k, t in enumerate(basis)
        ]
        shifted.append(B.to_numpy(overlap_matrix(moved)))
    derivative = (shifted[1] - shifted[0]) / (2 * eps)
    assert np.max(np.abs(derivative - tau - tau.conj().T)) < 1e-9


def test_child_inherits_parent_phase():
    parent = _tbf(0.0, 1.0, phase=1.25)
    assert parent.copy_child(1, parent.momenta).phase == pytest.approx(1.25)


def test_phase_aware_lagrangian_propagation_matches_frozen_propagation():
    from aims_berry.core import MatrixSet
    from aims_berry.dynamics.quantum import GaussianPhases, adaptive_cayley_step

    # Two TBFs on different electronic states, coupled; their diagonal energies
    # differ by 0.3 Eh, which makes the frozen-phase problem stiff over dt = 20.
    def frozen(t):
        overlap = np.eye(2, dtype=complex)
        diagonal = np.array([-11.0 + 0.01 * np.sin(0.1 * t), -11.3 + 0.004 * t])
        coupling = 2e-3 * (1 + 0.05 * t) * np.exp(0.2j * t)
        hamiltonian = np.diag(diagonal).astype(complex)
        hamiltonian[0, 1], hamiltonian[1, 0] = coupling, np.conj(coupling)
        return MatrixSet(overlap, hamiltonian, np.zeros((2, 2), complex)), diagonal

    dt = 20.0
    (start_f, d0), (end_f, d1) = frozen(0.0), frozen(dt)
    c0 = np.array([1.0, 0.0], complex)
    reference = adaptive_cayley_step(
        c0, start_f, end_f, dt, convergence_tolerance=1e-9, min_time_step=dt / 2**16
    )
    # Lagrangian gauge: gamma_dot = -diagonal energy, gamma by the trapezoidal rule.
    rate0, rate1 = -d0, -d1
    gamma0 = np.array([0.3, -1.1])
    gamma1 = gamma0 + 0.5 * dt * (rate0 + rate1)

    def lagrangian(matrices, gamma, rate):
        phi = np.exp(1j * gamma)
        rotate = phi.conj()[:, None] * phi[None, :]
        overlap = B.to_numpy(matrices.overlap) * rotate
        tau = (
            B.to_numpy(matrices.sdot) + 1j * B.to_numpy(matrices.overlap) * rate[None, :]
        ) * rotate
        return MatrixSet(overlap, B.to_numpy(matrices.hamiltonian) * rotate, tau)

    phases = GaussianPhases(B.real(gamma0), B.real(gamma1), B.real(rate0), B.real(rate1))
    moving = adaptive_cayley_step(
        np.exp(-1j * gamma0) * c0,
        lagrangian(start_f, gamma0, rate0),
        lagrangian(end_f, gamma1, rate1),
        dt,
        convergence_tolerance=1e-6,
        min_time_step=dt / 2**16,
        energy_reference="effective",
        phases=phases,
    )
    back = np.exp(1j * gamma1) * B.to_numpy(moving.amplitudes)
    exact = B.to_numpy(reference.amplitudes)
    assert np.allclose(np.abs(back) ** 2, np.abs(exact) ** 2, atol=1e-6)
    assert abs(np.vdot(exact, back)) == pytest.approx(1.0, abs=1e-6)
    frozen_at_tolerance = adaptive_cayley_step(
        c0, start_f, end_f, dt, convergence_tolerance=1e-6, min_time_step=dt / 2**16
    )
    assert moving.substeps <= frozen_at_tolerance.substeps


def test_rk45_midpoint_generator_is_phase_aware():
    from aims_berry.core import MatrixSet
    from aims_berry.dynamics.quantum import GaussianPhases, rk45_step

    overlap = np.eye(2, dtype=complex)
    frozen = MatrixSet(
        overlap, np.array([[-11.0, 1e-3], [1e-3, -11.3]], complex), np.zeros((2, 2), complex)
    )
    dt, rates = 0.5, np.array([11.0, 11.3])
    gamma0 = np.array([0.2, -0.4])
    gamma1 = gamma0 + dt * rates

    def lagrangian(gamma):
        phi = np.exp(1j * gamma)
        rotate = phi.conj()[:, None] * phi[None, :]
        return MatrixSet(
            overlap, B.to_numpy(frozen.hamiltonian) * rotate, 1j * overlap * rates[None, :] * rotate
        )

    c0 = np.array([0.8, 0.6], complex)
    reference = B.to_numpy(rk45_step(c0, frozen, dt, end_matrices=frozen))
    moving = rk45_step(
        np.exp(-1j * gamma0) * c0,
        lagrangian(gamma0),
        dt,
        end_matrices=lagrangian(gamma1),
        energy_reference="effective",
        phases=GaussianPhases(*(B.real(v) for v in (gamma0, gamma1, rates, rates))),
    )
    back = np.exp(1j * gamma1) * B.to_numpy(moving)
    assert abs(abs(np.vdot(reference, back)) - 1.0) < 1e-8
    assert np.allclose(np.abs(back), np.abs(reference), atol=1e-8)
