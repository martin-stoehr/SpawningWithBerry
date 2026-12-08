"""Analytic frozen-Gaussian matrix elements, vectorized over basis-function pairs.

Every product over nuclear degrees of freedom is accumulated in log space,
``S_ij = exp(sum_k log s_ij,k)``.  One-dimensional derivative factors multiply the
full product analytically (``s_k' prod_{l!=k} s_l = S (s_k'/s_k)``), so no
leave-one-out product or division by an underflowed factor is ever formed.
"""

from __future__ import annotations

import cmath
import dataclasses
import math

import torch

from .. import backend as B
from ..core import TrajectoryBasisFunction


@dataclasses.dataclass(frozen=True)
class StackedBasis:
    """Basis parameters stacked as ``(N, ndof)`` tensors."""

    positions: torch.Tensor
    momenta: torch.Tensor
    widths: torch.Tensor
    masses: torch.Tensor
    phases: torch.Tensor
    states: torch.Tensor

    @classmethod
    def from_trajectories(cls, trajectories: list[TrajectoryBasisFunction]) -> StackedBasis:
        device = trajectories[0].device
        return cls(
            positions=torch.stack([t.positions.reshape(-1) for t in trajectories]),
            momenta=torch.stack([t.momenta.reshape(-1) for t in trajectories]),
            widths=torch.stack([t.widths.reshape(-1) for t in trajectories]),
            masses=torch.stack([t.masses.reshape(-1) for t in trajectories]),
            phases=torch.tensor([t.phase for t in trajectories], dtype=B.REAL, device=device),
            states=torch.tensor([t.state for t in trajectories], dtype=B.INDEX, device=device),
        )

    @property
    def ndof(self) -> int:
        return int(self.positions.shape[1])


@dataclasses.dataclass(frozen=True)
class PairFactors:
    """One-dimensional pair factors for bra ``i`` (rows) and ket ``j`` (columns)."""

    log_one_d: torch.Tensor  # (N, M, ndof) complex log s_ij,k
    log_overlap: torch.Tensor  # (N, M) complex log of the nuclear overlap
    mean: torch.Tensor  # (N, M, ndof) complex product-Gaussian mean
    variance: torch.Tensor  # (N, M, ndof) real product-Gaussian variance
    ket: StackedBasis

    @property
    def nuclear_overlap(self) -> torch.Tensor:
        return torch.exp(self.log_overlap)


def pair_factors(bra: StackedBasis, ket: StackedBasis) -> PairFactors:
    r1, p1, a1 = (value[:, None, :] for value in (bra.positions, bra.momenta, bra.widths))
    r2, p2, a2 = (value[None, :, :] for value in (ket.positions, ket.momenta, ket.widths))
    g1 = (bra.phases / bra.ndof)[:, None, None]
    g2 = (ket.phases / ket.ndof)[None, :, None]
    total = a1 + a2
    linear = 2 * a1 * r1 + 2 * a2 * r2 + 1j * (p2 - p1)
    constant = -a1 * r1**2 - a2 * r2**2 - 1j * p2 * r2 + 1j * p1 * r1 + 1j * (g2 - g1)
    log_norm = 0.25 * torch.log(2 * a1 / math.pi) + 0.25 * torch.log(2 * a2 / math.pi)
    log_one_d = log_norm + 0.5 * torch.log(math.pi / total) + constant + linear**2 / (4 * total)
    return PairFactors(
        log_one_d=log_one_d,
        log_overlap=log_one_d.sum(dim=-1),
        mean=linear / (2 * total),
        variance=1 / (2 * total),
        ket=ket,
    )


def _same_state(bra: StackedBasis, ket: StackedBasis) -> torch.Tensor:
    return bra.states[:, None] == ket.states[None, :]


def nuclear_overlap_matrix(bra: StackedBasis, ket: StackedBasis | None = None) -> torch.Tensor:
    return pair_factors(bra, bra if ket is None else ket).nuclear_overlap


def momentum_tensor(factors: PairFactors) -> torch.Tensor:
    """``<g_i | -i d/dR_k | g_j>`` for every pair, shape ``(N, M, ndof)``."""
    ket = factors.ket
    one_d = factors.nuclear_overlap[..., None]
    return one_d * (
        ket.momenta[None] + 2j * ket.widths[None] * (factors.mean - ket.positions[None])
    )


def kinetic_matrix(factors: PairFactors) -> torch.Tensor:
    """Nuclear kinetic matrix with the ket masses (no state selection)."""
    ket = factors.ket
    a2, p2, r2, m2 = (value[None] for value in (ket.widths, ket.momenta, ket.positions, ket.masses))
    delta = factors.mean - r2
    p2_expect = 2 * a2 + p2**2 + 4j * a2 * p2 * delta - 4 * a2**2 * (delta**2 + factors.variance)
    return (factors.nuclear_overlap[..., None] * p2_expect / (2 * m2)).sum(dim=-1)


def sdot_matrix(
    factors: PairFactors,
    rdot: torch.Tensor,
    pdot: torch.Tensor,
    gamma_dot: torch.Tensor | float = 0.0,
) -> torch.Tensor:
    """Right-acting ``<g_i | d/dt g_j>`` with ket velocities ``rdot``/``pdot`` of shape ``(M, ndof)``."""
    ket = factors.ket
    a2, p2, r2 = (value[None] for value in (ket.widths, ket.momenta, ket.positions))
    vr, vp = rdot.reshape(ket.positions.shape)[None], pdot.reshape(ket.positions.shape)[None]
    gamma = torch.as_tensor(gamma_dot, dtype=B.REAL, device=ket.positions.device)
    gamma = gamma.reshape(-1)[None, :, None] if gamma.ndim else gamma
    delta = factors.mean - r2
    derivative = 2 * a2 * delta * vr + 1j * (vp * delta - p2 * vr + gamma / ket.ndof)
    return (factors.nuclear_overlap[..., None] * derivative).sum(dim=-1)


def overlap_matrix(trajectories: list[TrajectoryBasisFunction]) -> torch.Tensor:
    basis = StackedBasis.from_trajectories(trajectories)
    overlap = nuclear_overlap_matrix(basis) * _same_state(basis, basis)
    # Exact Hermiticity: the analytic elements agree to rounding; use the upper triangle.
    upper = torch.triu(overlap)
    return upper + torch.triu(overlap, diagonal=1).mH


# --- pairwise convenience wrappers (scalar API kept for callers and tests) ---


def _pair(left: TrajectoryBasisFunction, right: TrajectoryBasisFunction) -> PairFactors:
    return pair_factors(
        StackedBasis.from_trajectories([left]), StackedBasis.from_trajectories([right])
    )


def gaussian_overlap(
    left: TrajectoryBasisFunction, right: TrajectoryBasisFunction, *, electronic: bool = True
) -> complex:
    if electronic and left.state != right.state:
        return 0j
    return complex(_pair(left, right).nuclear_overlap[0, 0])


def gaussian_momentum(
    left: TrajectoryBasisFunction, right: TrajectoryBasisFunction
) -> torch.Tensor:
    return momentum_tensor(_pair(left, right))[0, 0].reshape(left.positions.shape)


def gaussian_kinetic(left: TrajectoryBasisFunction, right: TrajectoryBasisFunction) -> complex:
    if left.state != right.state:
        return 0j
    return complex(kinetic_matrix(_pair(left, right))[0, 0])


def gaussian_sdot(
    left: TrajectoryBasisFunction,
    right: TrajectoryBasisFunction,
    rdot: torch.Tensor,
    pdot: torch.Tensor,
    gamma_dot: float = 0.0,
) -> complex:
    if left.state != right.state:
        return 0j
    factors = _pair(left, right)
    return complex(sdot_matrix(factors, B.real(rdot)[None], B.real(pdot)[None], gamma_dot)[0, 0])


def overlap_1d(
    r1: float, p1: float, a1: float, g1: float, r2: float, p2: float, a2: float, g2: float
) -> complex:
    total_a = a1 + a2
    linear = 2 * a1 * r1 + 2 * a2 * r2 + 1j * (p2 - p1)
    constant = -a1 * r1**2 - a2 * r2**2 - 1j * p2 * r2 + 1j * p1 * r1 + 1j * (g2 - g1)
    normalization = (2 * a1 / math.pi) ** 0.25 * (2 * a2 / math.pi) ** 0.25
    return complex(
        normalization
        * math.sqrt(math.pi / total_a)
        * cmath.exp(constant + linear**2 / (4 * total_a))
    )


def momentum_1d(
    r1: float, p1: float, a1: float, r2: float, p2: float, a2: float, overlap: complex
) -> complex:
    total_a = a1 + a2
    mean_x = (2 * a1 * r1 + 2 * a2 * r2 + 1j * (p2 - p1)) / (2 * total_a)
    return overlap * (p2 + 2j * a2 * (mean_x - r2))


def pair_centroid(left: TrajectoryBasisFunction, right: TrajectoryBasisFunction) -> torch.Tensor:
    weights = left.widths + right.widths
    return (left.widths * left.positions + right.widths * right.positions) / weights


def pair_centroids(basis: StackedBasis, shape: tuple[int, ...]) -> torch.Tensor:
    """Width-weighted centroids for all pairs, shape ``(N, N, *shape)``."""
    weights = basis.widths[:, None] + basis.widths[None, :]
    centroid = (
        basis.widths[:, None] * basis.positions[:, None]
        + basis.widths[None, :] * basis.positions[None, :]
    ) / weights
    return centroid.reshape(*centroid.shape[:2], *shape)
