"""Core data structures for trajectory-basis dynamics."""

from __future__ import annotations

import dataclasses
import math
import uuid
from typing import Any

import torch

from . import backend as B
from .electronic.base import ElectronicStructureResult, WavefunctionState


@dataclasses.dataclass
class TrajectoryBasisFunction:
    positions: torch.Tensor
    momenta: torch.Tensor
    widths: torch.Tensor
    masses: torch.Tensor
    state: int
    time: float = 0.0
    label: str = "00"
    identifier: str = dataclasses.field(default_factory=lambda: uuid.uuid4().hex)
    parent_id: str | None = None
    generation: int = 0
    phase: float = 0.0
    previous_wavefunction: WavefunctionState | None = None
    electronic: ElectronicStructureResult | None = None
    last_spawn_time: float = -math.inf
    spawn_count: int = 0

    def __post_init__(self) -> None:
        self.positions = B.real(self.positions)
        self.momenta = B.real(self.momenta, device=self.positions.device)
        if (
            self.positions.shape != self.momenta.shape
            or self.positions.ndim != 2
            or self.positions.shape[1] != 3
        ):
            raise ValueError("positions and momenta must both have shape (natom, 3)")
        self.widths = B.real(self.widths, device=self.positions.device).reshape(
            self.positions.shape
        )
        self.masses = B.real(self.masses, device=self.positions.device).reshape(
            self.positions.shape
        )
        if bool(torch.any(self.widths <= 0)) or bool(torch.any(self.masses <= 0)):
            raise ValueError("widths and masses must be positive")
        if not bool(torch.all(torch.isfinite(self.positions))) or not bool(
            torch.all(torch.isfinite(self.momenta))
        ):
            raise ValueError("trajectory positions and momenta must be finite")
        self.time = float(self.time)
        self.phase = float(self.phase)

    @property
    def ndof(self) -> int:
        return self.positions.numel()

    @property
    def device(self) -> torch.device:
        return self.positions.device

    def lagrangian_phase_rate(self, energy: float | torch.Tensor) -> float:
        """Phase rate ``gamma_dot = sum p^2/2m - E - sum a/2m`` of this frozen Gaussian.

        With it the diagonal of the effective Hamiltonian ``H - i tau`` vanishes: the
        Gaussian's own kinetic energy, width energy, and potential are carried by its
        phase, and the amplitudes see only couplings (see ``dynamics.gaussian``).
        """
        kinetic = torch.sum(self.momenta**2 / (2.0 * self.masses))
        width = torch.sum(self.widths / (2.0 * self.masses))
        return float(kinetic - width) - float(energy)

    def copy_child(self, state: int, momenta: torch.Tensor) -> TrajectoryBasisFunction:
        label = f"{self.label}b{self.spawn_count + 1}"
        identifier = uuid.uuid5(
            uuid.NAMESPACE_URL, f"aims-berry:{self.identifier}:{self.spawn_count + 1}:{state}"
        ).hex
        return TrajectoryBasisFunction(
            positions=self.positions.clone(),
            momenta=B.real(momenta, device=self.device).clone(),
            widths=self.widths.clone(),
            masses=self.masses.clone(),
            state=state,
            time=self.time,
            label=label,
            identifier=identifier,
            parent_id=self.identifier,
            generation=self.generation + 1,
            # The child starts with zero amplitude, so any constant phase is a gauge;
            # inheriting the parent's keeps the parent-child overlap phase continuous.
            phase=self.phase,
        )


@dataclasses.dataclass
class MatrixSet:
    overlap: torch.Tensor
    hamiltonian: torch.Tensor
    sdot: torch.Tensor

    def __post_init__(self) -> None:
        self.overlap = B.cplx(self.overlap)
        self.hamiltonian = B.cplx(self.hamiltonian, device=self.overlap.device)
        self.sdot = B.cplx(self.sdot, device=self.overlap.device)
        if self.overlap.ndim != 2 or self.overlap.shape[0] != self.overlap.shape[1]:
            raise ValueError("matrix set must be square")
        if self.hamiltonian.shape != self.overlap.shape or self.sdot.shape != self.overlap.shape:
            raise ValueError("H, S, and Sdot must have identical shapes")
        stacked = torch.stack((self.overlap, self.hamiltonian, self.sdot))
        if not bool(torch.all(torch.isfinite(stacked))):
            raise ValueError("matrix set contains non-finite values")
        residuals = torch.stack(
            (
                torch.linalg.norm(self.overlap - self.overlap.mH),
                torch.linalg.norm(self.hamiltonian - self.hamiltonian.mH),
            )
        ).tolist()
        if residuals[0] > 1.0e-10:
            raise ValueError("overlap matrix is not Hermitian")
        if residuals[1] > 1.0e-10:
            raise ValueError("Hamiltonian is not Hermitian")

    @property
    def effective(self) -> torch.Tensor:
        return self.hamiltonian - 1j * self.sdot


@dataclasses.dataclass
class SimulationState:
    trajectories: list[TrajectoryBasisFunction]
    amplitudes: torch.Tensor
    quantum_time: float = 0.0
    step: int = 0
    matrices: MatrixSet | None = None
    events: list[dict[str, Any]] = dataclasses.field(default_factory=list)

    def __post_init__(self) -> None:
        device = self.trajectories[0].device if self.trajectories else None
        self.amplitudes = B.cplx(self.amplitudes, device=device)
        if self.amplitudes.shape != (len(self.trajectories),):
            raise ValueError("one amplitude is required per trajectory")
        if not bool(torch.all(torch.isfinite(self.amplitudes))):
            raise ValueError("amplitudes must be finite")

    @property
    def device(self) -> torch.device:
        return self.amplitudes.device

    def add_trajectory(self, trajectory: TrajectoryBasisFunction, amplitude: complex = 0j) -> int:
        self.trajectories.append(trajectory)
        value = torch.tensor([complex(amplitude)], dtype=B.COMPLEX, device=self.device)
        self.amplitudes = torch.cat((self.amplitudes, value))
        return len(self.trajectories) - 1

    def populations(
        self, overlap: torch.Tensor | None = None, num_states: int | None = None
    ) -> torch.Tensor:
        count = len(self.amplitudes)
        if overlap is None:
            overlap = (
                self.matrices.overlap
                if self.matrices
                else torch.eye(count, dtype=B.COMPLEX, device=self.device)
            )
        nstates = num_states or (max(t.state for t in self.trajectories) + 1)
        states = torch.tensor(
            [t.state for t in self.trajectories], dtype=B.INDEX, device=self.device
        )
        # Only same-state blocks of S contribute: P_s = c_s^H S_ss c_s.
        same = states[:, None] == states[None, :]
        weighted = self.amplitudes.conj() * ((overlap * same) @ self.amplitudes)
        pops = torch.zeros(nstates, dtype=B.REAL, device=self.device)
        return pops.index_add_(0, states, weighted.real)


@dataclasses.dataclass
class GaussianBasis:
    """Validated collection of trajectory basis functions."""

    trajectories: list[TrajectoryBasisFunction]

    def __post_init__(self) -> None:
        if not self.trajectories:
            raise ValueError("a Gaussian basis cannot be empty")
        shape = self.trajectories[0].positions.shape
        if any(trajectory.positions.shape != shape for trajectory in self.trajectories):
            raise ValueError("all Gaussian basis functions must use the same nuclear dimensions")

    def overlap(self) -> torch.Tensor:
        from .dynamics.gaussian import overlap_matrix

        return overlap_matrix(self.trajectories)
