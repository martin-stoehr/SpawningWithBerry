"""Hamiltonian construction strategies for Gaussian trajectory bases."""

from __future__ import annotations

import types
from collections.abc import Callable

import numpy as np
import torch

from .. import backend as B
from ..core import MatrixSet, TrajectoryBasisFunction
from ..electronic.base import ElectronicStructureResult
from .gaussian import (
    StackedBasis,
    gaussian_kinetic,
    gaussian_sdot,
    kinetic_matrix,
    momentum_1d,
    momentum_tensor,
    overlap_1d,
    overlap_matrix,
    pair_centroid,
    pair_factors,
    sdot_matrix,
)

CentroidEvaluator = Callable[
    [TrajectoryBasisFunction, TrajectoryBasisFunction, torch.Tensor],
    ElectronicStructureResult,
]


def npi_time_derivative(overlap: torch.Tensor, dt: float) -> torch.Tensor:
    unitary, _ = B.polar(B.cplx(overlap))
    derivative = B.logm_unitary(unitary) / dt
    return 0.5 * (derivative - derivative.mH)


def _upper_to_hermitian(upper: torch.Tensor) -> torch.Tensor:
    """Hermitian matrix from its upper triangle (diagonal taken as given)."""
    return torch.triu(upper) + torch.triu(upper, diagonal=1).mH


class SaddlePointHamiltonian:
    """Zeroth-order saddle-point AIMS Hamiltonian.

    All Gaussian factors are formed for every pair at once; the only per-pair work
    is gathering the centroid electronic results (which callers may prefetch in a
    batch) into stacked tensors.
    """

    def __init__(self, coupling_mode: str = "nac", pair_overlap_threshold: float = 0.0) -> None:
        self.coupling_mode = coupling_mode
        self.pair_overlap_threshold = float(pair_overlap_threshold)

    @staticmethod
    def active_pairs(
        trajectories: list[TrajectoryBasisFunction], threshold: float
    ) -> tuple[list[tuple[int, int]], torch.Tensor]:
        """Upper-triangle pairs (including the diagonal) that survive overlap screening."""
        basis = StackedBasis.from_trajectories(trajectories)
        nuclear = pair_factors(basis, basis).nuclear_overlap
        keep = (torch.abs(nuclear) >= threshold) | torch.eye(
            len(trajectories), dtype=torch.bool, device=nuclear.device
        )
        keep = torch.triu(keep)
        return [tuple(pair) for pair in torch.nonzero(keep).tolist()], nuclear

    def build(
        self,
        trajectories: list[TrajectoryBasisFunction],
        centroid_evaluator: CentroidEvaluator,
        velocities: list[torch.Tensor],
        forces: list[torch.Tensor],
        dt: float,
        phase_rates: list[float] | None = None,
    ) -> MatrixSet:
        """``phase_rates`` are the TBFs' ``gamma_dot`` (zero for frozen phases)."""
        count = len(trajectories)
        basis = StackedBasis.from_trajectories(trajectories)
        device = basis.positions.device
        factors = pair_factors(basis, basis)
        nuclear = factors.nuclear_overlap
        same = basis.states[:, None] == basis.states[None, :]
        rdot = torch.stack([B.real(v, device=device).reshape(-1) for v in velocities])
        pdot = torch.stack([B.real(f, device=device).reshape(-1) for f in forces])
        overlap = _upper_to_hermitian(nuclear * same)
        gamma_dot = (
            0.0 if phase_rates is None else torch.tensor(phase_rates, dtype=B.REAL, device=device)
        )
        sdot = sdot_matrix(factors, rdot, pdot, gamma_dot) * same
        kinetic = kinetic_matrix(factors)
        momentum = momentum_tensor(factors)

        screened = (torch.abs(nuclear) < self.pair_overlap_threshold) & ~torch.eye(
            count, dtype=torch.bool, device=device
        )
        overlap = overlap.masked_fill(screened, 0.0)
        sdot = sdot.masked_fill(screened, 0.0)

        rows: list[int] = []
        cols: list[int] = []
        energy_values: list[torch.Tensor] = []
        nac_rows: list[int] = []
        nac_cols: list[int] = []
        nac_values: list[torch.Tensor] = []
        tau_updates: list[tuple[int, int, torch.Tensor]] = []
        zero = torch.zeros((), dtype=B.REAL, device=device)
        keep = torch.triu(~screened).tolist()
        for i, left in enumerate(trajectories):
            for j in range(i, count):
                if not keep[i][j]:
                    continue
                right = trajectories[j]
                if i == j and right.electronic is not None:
                    electronic = right.electronic
                else:
                    electronic = centroid_evaluator(left, right, pair_centroid(left, right))
                state_i, state_j = left.state, right.state
                rows.append(i)
                cols.append(j)
                energy_values.append(
                    B.real(electronic.energies, device=device)[state_i]
                    if state_i == state_j
                    else zero
                )
                if (
                    self.coupling_mode == "nac"
                    and electronic.nacs is not None
                    and (electronic.nac_mask is None or bool(electronic.nac_mask[state_i, state_j]))
                ):
                    nac_rows.append(i)
                    nac_cols.append(j)
                    nac_values.append(
                        B.cplx(electronic.nacs, device=device)[state_i, state_j].reshape(-1)
                    )
                elif self.coupling_mode == "npi" and electronic.state_overlaps is not None:
                    tdc = npi_time_derivative(electronic.state_overlaps, dt).to(device)
                    tau_updates.append((i, j, tdc[state_i, state_j] * nuclear[i, j]))
                    if i != j:
                        # Nuclear tau=<chi_i|dot chi_j> is one-sided, but the
                        # electronic state-transport generator is
                        # anti-Hermitian.  Populate its reverse ordered matrix
                        # element explicitly; omitting it makes H-i*tau
                        # one-way and suppresses the reciprocal population
                        # transfer present in PySpawn's NPI Hamiltonian.
                        tau_updates.append((j, i, tdc[state_j, state_i] * nuclear[i, j].conj()))

        value = torch.zeros((count, count), dtype=B.COMPLEX, device=device)
        if rows:
            r = torch.tensor(rows, dtype=B.INDEX, device=device)
            c = torch.tensor(cols, dtype=B.INDEX, device=device)
            energies = torch.stack(energy_values)
            diagonal_block = same[r, c]
            value[r, c] = torch.where(
                diagonal_block,
                kinetic[r, c] + energies * nuclear[r, c],
                torch.zeros_like(kinetic[r, c]),
            )
        if nac_rows:
            r = torch.tensor(nac_rows, dtype=B.INDEX, device=device)
            c = torch.tensor(nac_cols, dtype=B.INDEX, device=device)
            derivative = torch.stack(nac_values)
            # PySpawn Eq. (8)/(11)/(16): H_IJ contains 2D_IJ with
            # D_IJ=(1/2M)d_IJ.<d/dR>. Since <d/dR>=i<p> for
            # p=-i d/dR, the complete first-derivative term is +i d.p/M.
            value[r, c] = value[r, c] + 1j * torch.sum(
                derivative * momentum[r, c] / basis.masses[c], dim=-1
            )
        for i, j, update in tau_updates:
            sdot[i, j] = sdot[i, j] + update
        hamiltonian = B.hermitian_part(_upper_to_hermitian(value))
        return MatrixSet(overlap=overlap, hamiltonian=hamiltonian, sdot=sdot)


def _complex_quad(function, lower=-np.inf, upper=np.inf, tolerance=1.0e-10) -> complex:
    from scipy.integrate import quad

    real = quad(
        lambda value: float(np.real(function(value))), lower, upper, epsabs=tolerance, limit=200
    )[0]
    imag = quad(
        lambda value: float(np.imag(function(value))), lower, upper, epsabs=tolerance, limit=200
    )[0]
    return complex(real, imag)


def _host_view(trajectory: TrajectoryBasisFunction) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        positions=B.to_numpy(trajectory.positions),
        momenta=B.to_numpy(trajectory.momenta),
        widths=B.to_numpy(trajectory.widths),
        masses=B.to_numpy(trajectory.masses),
        state=trajectory.state,
        phase=trajectory.phase,
        ndof=trajectory.ndof,
    )


class BerryExactHamiltonian:
    """Semianalytic prototype Hamiltonian for the two-dimensional Berry model.

    Frozen-Gaussian kinetic, momentum, and spectator-coordinate factors are analytic;
    the only numerical integral is the localized x-dependent electronic factor.  The
    model's electronic functions are scalar host callables, so this research
    Hamiltonian integrates on the host (SciPy ``quad``) and returns device tensors.
    """

    def __init__(self, model, tolerance: float = 1.0e-10) -> None:
        self.model = model
        self.tolerance = tolerance

    def _x_weighted(self, left, right, function) -> complex:
        r1, p1, a1 = left.positions.flat[0], left.momenta.flat[0], left.widths.flat[0]
        r2, p2, a2 = right.positions.flat[0], right.momenta.flat[0], right.widths.flat[0]
        n1 = (2 * a1 / np.pi) ** 0.25
        n2 = (2 * a2 / np.pi) ** 0.25

        def integrand(x):
            product = (
                n1
                * n2
                * np.exp(
                    -a1 * (x - r1) ** 2
                    - a2 * (x - r2) ** 2
                    + 1j * (p2 * (x - r2) - p1 * (x - r1))
                    + 1j * (right.phase - left.phase) / left.ndof
                )
            )
            return product * function(float(x))

        return _complex_quad(integrand, tolerance=self.tolerance)

    def _electronic_element(self, left_tbf, right_tbf) -> complex:
        left, right = _host_view(left_tbf), _host_view(right_tbf)
        one_d = [
            overlap_1d(r1, p1, a1, left.phase / left.ndof, r2, p2, a2, right.phase / right.ndof)
            for r1, p1, a1, r2, p2, a2 in zip(
                left.positions.flat,
                left.momenta.flat,
                left.widths.flat,
                right.positions.flat,
                right.momenta.flat,
                right.widths.flat,
            )
        ]
        spectator = complex(np.prod(one_d[1:]))
        x_overlap = one_d[0]
        bra, ket = left.state, right.state
        value = gaussian_kinetic(left_tbf, right_tbf) if bra == ket else 0j
        if bra == ket:
            value += (-self.model.energy if bra == 0 else self.model.energy) * x_overlap * spectator

        masses = right.masses
        template = right.positions.copy()

        def scalar_at(x):
            point = template.copy()
            point.reshape(-1)[0] = x
            return self.model.geometric_scalar(point, masses, bra, ket)

        value += self._x_weighted(left, right, scalar_at) * spectator

        # -i d.p/m, with the x-dependent factors integrated and y/z analytic.
        def dx_momentum_at(x):
            point = template.copy()
            point.reshape(-1)[0] = x
            derivative = self.model.derivative_coupling(point, bra, ket).reshape(-1)[0]
            local_p = right.momenta.flat[0] + 2j * right.widths.flat[0] * (
                x - right.positions.flat[0]
            )
            return derivative * local_p / right.masses.flat[0]

        value += -1j * self._x_weighted(left, right, dx_momentum_at) * spectator
        for axis in (1, 2):
            other = complex(np.prod([one_d[k] for k in range(1, len(one_d)) if k != axis]))
            p_axis = momentum_1d(
                left.positions.flat[axis],
                left.momenta.flat[axis],
                left.widths.flat[axis],
                right.positions.flat[axis],
                right.momenta.flat[axis],
                right.widths.flat[axis],
                one_d[axis],
            )

            def derivative_at(x, component=axis):
                point = template.copy()
                point.reshape(-1)[0] = x
                return self.model.derivative_coupling(point, bra, ket).reshape(-1)[component]

            value += (
                -1j
                * self._x_weighted(left, right, derivative_at)
                * p_axis
                * other
                / right.masses.flat[axis]
            )
        return value

    def build(
        self, trajectories, _centroid_evaluator, velocities, forces, _dt, phase_rates=None
    ) -> MatrixSet:
        count = len(trajectories)
        device = trajectories[0].device
        overlap = overlap_matrix(trajectories)
        hamiltonian = np.zeros((count, count), dtype=np.complex128)
        sdot = np.zeros((count, count), dtype=np.complex128)
        for i, left in enumerate(trajectories):
            for j, right in enumerate(trajectories):
                sdot[i, j] = gaussian_sdot(
                    left,
                    right,
                    velocities[j],
                    forces[j],
                    0.0 if phase_rates is None else phase_rates[j],
                )
            for j in range(i, count):
                value = self._electronic_element(left, trajectories[j])
                hamiltonian[i, j] = value
                hamiltonian[j, i] = value.conjugate()
        hamiltonian = 0.5 * (hamiltonian + hamiltonian.conj().T)
        return MatrixSet(overlap, B.cplx(hamiltonian, device=device), B.cplx(sdot, device=device))
