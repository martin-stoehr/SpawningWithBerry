"""Classical centroid propagation, including Berry-curvature forces.

The kernels are elementwise in the leading (batch) dimensions, so ``dt`` may be a
scalar or a tensor broadcastable against ``positions`` (one step per TBF).
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from .. import backend as B


def velocity_verlet(
    positions: torch.Tensor,
    momenta: torch.Tensor,
    masses: torch.Tensor,
    dt: float | torch.Tensor,
    gradient: torch.Tensor,
    gradient_at: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    force0 = -B.real(gradient, device=positions.device)
    half = momenta + 0.5 * dt * force0
    new_positions = positions + dt * half / masses
    gradient1 = B.real(gradient_at(new_positions), device=positions.device)
    new_momenta = half - 0.5 * dt * gradient1
    return new_positions, new_momenta, gradient1


def verlet_drift(
    positions: torch.Tensor,
    momenta: torch.Tensor,
    masses: torch.Tensor,
    dt: float | torch.Tensor,
    gradient: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """First half of velocity Verlet: half-kick and drift. Returns (positions, half momenta)."""
    half = momenta - 0.5 * dt * gradient
    return positions + dt * half / masses, half


def verlet_kick(
    half: torch.Tensor, dt: float | torch.Tensor, gradient: torch.Tensor
) -> torch.Tensor:
    """Second half-kick of velocity Verlet with the endpoint gradient."""
    return half - 0.5 * dt * gradient


def _boris_rotate(
    velocity: torch.Tensor, curvature: torch.Tensor, masses: torch.Tensor, dt: float
) -> torch.Tensor:
    flat_v = velocity.reshape(-1)
    flat_m = masses.reshape(-1)
    omega = B.real(curvature, device=velocity.device).reshape(flat_v.numel(), flat_v.numel())
    scaled = omega / torch.sqrt(flat_m[:, None] * flat_m[None, :])
    transform = -0.5 * dt * scaled
    identity = torch.eye(flat_v.numel(), dtype=B.REAL, device=velocity.device)
    mass_v = torch.sqrt(flat_m) * flat_v
    rotated = torch.linalg.solve(identity - transform, (identity + transform) @ mass_v)
    return (rotated / torch.sqrt(flat_m)).reshape(velocity.shape)


def berry_boris_step(
    positions: torch.Tensor,
    canonical_momenta: torch.Tensor,
    masses: torch.Tensor,
    state: int,
    dt: float,
    connection: Callable[[torch.Tensor, int], torch.Tensor],
    curvature: Callable[[torch.Tensor, int], torch.Tensor],
    scalar_gradient: Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    device = positions.device
    vector_potential = B.real(connection(positions, state), device=device)
    velocity = (canonical_momenta + vector_potential) / masses
    force0 = -B.real(scalar_gradient(positions, masses, state), device=device)
    velocity = velocity + 0.5 * dt * force0 / masses
    velocity = _boris_rotate(velocity, curvature(positions, state), masses, dt)
    predicted = positions + dt * velocity
    force1 = -B.real(scalar_gradient(predicted, masses, state), device=device)
    velocity = velocity + 0.5 * dt * force1 / masses
    new_positions = positions + dt * velocity
    new_canonical = masses * velocity - B.real(connection(new_positions, state), device=device)
    return new_positions, new_canonical
