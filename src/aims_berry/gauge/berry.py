"""Electronic-state tracking and geometric-phase utilities."""

from __future__ import annotations

import dataclasses
import itertools
import math

import torch

from .. import backend as B


@dataclasses.dataclass
class GaugeTransform:
    permutation: torch.Tensor
    unitary: torch.Tensor
    aligned_overlap: torch.Tensor


class GaugeTracker:
    """Parallel-transport an adiabatic state manifold between geometries."""

    def align(self, overlap: torch.Tensor) -> GaugeTransform:
        overlap = B.cplx(overlap)
        if overlap.ndim != 2 or overlap.shape[0] != overlap.shape[1]:
            raise ValueError("state overlap must be square")
        permutation = B.maximum_assignment(torch.abs(overlap))
        reordered = overlap[:, permutation]
        unitary, _positive = B.polar(reordered.mH)
        aligned = reordered @ unitary
        return GaugeTransform(permutation=permutation, unitary=unitary, aligned_overlap=aligned)


def transform_nacs(nacs: torch.Tensor, unitary: torch.Tensor) -> torch.Tensor:
    """Apply an electronic unitary to both state indices of a NAC tensor."""
    nacs = B.cplx(nacs)
    unitary = B.cplx(unitary, device=nacs.device)
    return torch.einsum("ai,abxy,bj->ijxy", unitary.conj(), nacs, unitary)


def wilson_loop(overlaps: list[torch.Tensor], *, subspace: tuple[int, ...] | None = None) -> float:
    if not overlaps:
        return 0.0
    first = B.cplx(overlaps[0])
    size = first.shape[0]
    indices = (
        torch.arange(size, device=first.device)
        if subspace is None
        else B.index(subspace, device=first.device)
    )
    transport = torch.eye(len(indices), dtype=B.COMPLEX, device=first.device)
    for overlap in overlaps:
        block = B.cplx(overlap, device=first.device)[indices][:, indices]
        unitary, _ = B.polar(block)
        transport = transport @ unitary
    return float(torch.angle(torch.linalg.det(transport)))


def line_integral_phase(points: torch.Tensor, connection) -> float:
    """Midpoint line integral of a vector-valued Berry connection."""
    points = B.real(points)
    if points.shape[0] < 2:
        return 0.0
    total = 0.0
    for start, end in itertools.pairwise(points):
        midpoint = 0.5 * (start + end)
        field = B.cplx(connection(midpoint), device=points.device)
        total += float(torch.sum(field * (end - start)).real)
    return math.atan2(math.sin(total), math.cos(total))


def phase_distance(value: float, target: float) -> float:
    difference = float(value) - float(target)
    return abs(math.atan2(math.sin(difference), math.cos(difference)))
