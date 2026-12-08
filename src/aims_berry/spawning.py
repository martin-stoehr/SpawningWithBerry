"""Spawning criteria, energy-shell momentum adjustment, and pruning."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import torch

from . import backend as B
from .core import SimulationState, TrajectoryBasisFunction


@dataclasses.dataclass(frozen=True)
class SpawnCandidate:
    parent_index: int
    target_state: int
    coupling: float
    time: float
    positions: torch.Tensor
    momenta: torch.Tensor
    nac: torch.Tensor
    energies: torch.Tensor
    entry_time: float | None = None
    entry_positions: torch.Tensor | None = None
    entry_momenta: torch.Tensor | None = None
    parent_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "positions", B.real(self.positions))
        device = self.positions.device
        object.__setattr__(self, "momenta", B.real(self.momenta, device=device))
        object.__setattr__(self, "nac", B.cplx(self.nac, device=device))
        object.__setattr__(self, "energies", B.real(self.energies, device=device))
        for name in ("entry_positions", "entry_momenta"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, B.real(value, device=device))


def trajectory_populations(state: SimulationState) -> torch.Tensor:
    overlap = (
        state.matrices.overlap
        if state.matrices is not None
        else torch.eye(len(state.trajectories), dtype=B.COMPLEX, device=state.device)
    )
    return (state.amplitudes.conj() * (overlap @ state.amplitudes)).real


def projected_coupling(trajectory: TrajectoryBasisFunction, nac: torch.Tensor) -> float:
    nac = B.cplx(nac, device=trajectory.device)
    velocity = trajectory.momenta / trajectory.masses
    # exp(-i angle(<d|v>)), with NumPy's angle(0)=0 convention.
    phase = B.angle_phase(B.vdot(nac, velocity.to(B.COMPLEX)))
    return float(torch.abs(torch.sum((phase * nac).real * velocity)))


def nac_norm(nac: torch.Tensor) -> float:
    """Euclidean NAC magnitude used by the canonical molecular AIMS protocol."""
    return float(torch.linalg.norm(B.cplx(nac)))


def energy_matched_momentum(
    momentum: torch.Tensor,
    masses: torch.Tensor,
    direction: torch.Tensor,
    parent_energy: float,
    target_energy: float,
) -> torch.Tensor | None:
    momentum = B.real(momentum)
    masses = B.real(masses, device=momentum.device)
    direction = B.cplx(direction, device=momentum.device)
    phase_ref = B.vdot(direction, (momentum / masses).to(B.COMPLEX))
    direction = (B.angle_phase(phase_ref) * direction).real
    norm = float(torch.sqrt(torch.sum(direction**2 / masses)))
    if norm < 1.0e-14:
        return None
    direction = direction / norm
    a, b = torch.stack(
        (0.5 * torch.sum(direction**2 / masses), torch.sum(momentum * direction / masses))
    ).tolist()
    c = target_energy - parent_energy
    discriminant = b * b - 4 * a * c
    if discriminant < 0:
        return None
    roots = [(-b + math.sqrt(discriminant)) / (2 * a), (-b - math.sqrt(discriminant)) / (2 * a)]
    alpha = min(roots, key=abs)
    return momentum + alpha * direction


def make_child(
    candidate: SpawnCandidate, parent: TrajectoryBasisFunction
) -> TrajectoryBasisFunction | None:
    momentum = energy_matched_momentum(
        candidate.momenta,
        parent.masses,
        candidate.nac,
        float(candidate.energies[parent.state]),
        float(candidate.energies[candidate.target_state]),
    )
    if momentum is None:
        return None
    child = parent.copy_child(candidate.target_state, momentum)
    child.positions = candidate.positions.clone()
    child.time = candidate.time
    return child


def make_isotropic_child(
    candidate: SpawnCandidate, parent: TrajectoryBasisFunction
) -> TrajectoryBasisFunction | None:
    """Create the isotropically rescaled child used by PySpawn's NPI path.

    This keeps the momentum direction fixed and scales its magnitude to put the
    child on the parent's classical energy shell.  It is useful when an overlap-
    based provider supplies a time-derivative coupling but no NAC direction.
    """
    kinetic = float(torch.sum(candidate.momenta**2 / (2.0 * parent.masses)))
    target_kinetic = float(
        kinetic + candidate.energies[parent.state] - candidate.energies[candidate.target_state]
    )
    if target_kinetic < 0.0 or kinetic <= 0.0:
        return None
    momentum = candidate.momenta * math.sqrt(target_kinetic / kinetic)
    child = parent.copy_child(candidate.target_state, momentum)
    child.positions = candidate.positions.clone()
    child.time = candidate.time
    return child


def make_coupling_optimized_child(
    candidate: SpawnCandidate, parent: TrajectoryBasisFunction, seed: int
) -> TrajectoryBasisFunction | None:
    """Optional deterministic CMA refinement of a NAC energy-shell spawn.

    CMA-ES is a host NumPy optimizer; the objective is evaluated on host copies.
    """
    try:
        import cma
    except ImportError as exc:
        raise RuntimeError(
            "coupling_optimized spawning requires `pip install aims-berry[optimize]`"
        ) from exc
    baseline_tensor = energy_matched_momentum(
        candidate.momenta,
        parent.masses,
        candidate.nac,
        float(candidate.energies[parent.state]),
        float(candidate.energies[candidate.target_state]),
    )
    if baseline_tensor is None:
        return None
    baseline = B.to_numpy(baseline_tensor)
    masses = B.to_numpy(parent.masses)
    nac = B.to_numpy(candidate.nac)
    momenta = B.to_numpy(candidate.momenta)
    energies = B.to_numpy(candidate.energies)
    target_kinetic = (
        np.sum(momenta**2 / (2 * masses))
        + energies[parent.state]
        - energies[candidate.target_state]
    )
    if target_kinetic < 0:
        return None
    shape = baseline.shape

    def objective(flat):
        momentum = np.asarray(flat).reshape(shape)
        coupling = abs(np.sum(nac * momentum / masses))
        kinetic_error = np.sum(momentum**2 / (2 * masses)) - target_kinetic
        displacement = np.sum((momentum - baseline) ** 2 / masses)
        return float(-coupling + 1.0e4 * kinetic_error**2 + 1.0e-6 * displacement)

    sigma = max(float(np.linalg.norm(baseline)) * 0.02, 1.0e-3)
    optimizer = cma.CMAEvolutionStrategy(
        baseline.reshape(-1),
        sigma,
        {"seed": int(seed), "maxiter": 60, "verb_disp": 0, "verbose": -9},
    )
    optimizer.optimize(objective)
    momentum = np.asarray(optimizer.result.xbest).reshape(shape)
    kinetic = np.sum(momentum**2 / (2 * masses))
    if kinetic <= 0 and target_kinetic > 0:
        return None
    if kinetic > 0:
        momentum *= np.sqrt(target_kinetic / kinetic)
    child = parent.copy_child(candidate.target_state, B.real(momentum, device=parent.device))
    child.positions = candidate.positions.clone()
    child.time = candidate.time
    return child


def overlaps_existing(
    child: TrajectoryBasisFunction, trajectories: list[TrajectoryBasisFunction], threshold: float
) -> bool:
    same = [t for t in trajectories if t.state == child.state]
    if not same:
        return False
    from .dynamics.gaussian import StackedBasis, nuclear_overlap_matrix

    overlaps = nuclear_overlap_matrix(
        StackedBasis.from_trajectories(same), StackedBasis.from_trajectories([child])
    )
    return bool(torch.any(torch.abs(overlaps) > threshold))


def prune_by_overlap(state: SimulationState, relative_threshold: float = 1.0e-8) -> list[int]:
    if state.matrices is None or len(state.trajectories) < 2:
        return []
    full_overlap = state.matrices.overlap
    keep = list(range(len(state.trajectories)))
    block = full_overlap
    values, vectors = torch.linalg.eigh(B.hermitian_part(block))
    removed: list[int] = []
    while float(values[0]) <= relative_threshold * max(float(values[-1]), 1.0) and len(keep) > 1:
        mode = vectors[:, 0]
        local_drop = int(torch.argmax(torch.abs(mode)))
        removed.append(keep.pop(local_drop))
        index = torch.tensor(keep, dtype=B.INDEX, device=full_overlap.device)
        block = full_overlap[index][:, index]
        values, vectors = torch.linalg.eigh(B.hermitian_part(block))
    if removed:
        state.trajectories = [state.trajectories[i] for i in keep]
        state.amplitudes = state.amplitudes[torch.tensor(keep, dtype=B.INDEX, device=state.device)]
        state.matrices = None
    return sorted(removed)


class SpawnMonitor:
    """Detect threshold regions and emit candidates at observed local maxima."""

    def __init__(self, threshold: float):
        self.threshold = threshold
        self.pending: dict[tuple[str, int], SpawnCandidate] = {}
        self.entries: dict[tuple[str, int], SpawnCandidate] = {}

    @staticmethod
    def key(candidate: SpawnCandidate) -> tuple[str, int]:
        return (candidate.parent_id or str(candidate.parent_index), candidate.target_state)

    def observe(
        self,
        candidate: SpawnCandidate,
        entry: SpawnCandidate | None = None,
    ) -> SpawnCandidate | None:
        key = self.key(candidate)
        previous = self.pending.get(key)
        if candidate.coupling >= self.threshold:
            if previous is None:
                self.entries[key] = candidate if entry is None else entry
            if previous is None or candidate.coupling > previous.coupling:
                self.pending[key] = candidate
            return None
        if previous is not None:
            del self.pending[key]
            entry = self.entries.pop(key)
            return dataclasses.replace(
                previous,
                entry_time=entry.time,
                entry_positions=entry.positions.clone(),
                entry_momenta=entry.momenta.clone(),
            )
        return None

    def close(self, key: tuple[str, int]) -> SpawnCandidate | None:
        """Close a threshold region when its coupling becomes unavailable.

        Selective NAC evaluation and energy-gap screening are numerical workload
        controls.  They must behave like a below-threshold observation at the
        boundary of the evaluated region; otherwise a pending spawn can remain
        open forever and suppress unrelated electronic-state pairs.
        """
        previous = self.pending.pop(key, None)
        entry = self.entries.pop(key, None)
        if previous is None or entry is None:
            return None
        return dataclasses.replace(
            previous,
            entry_time=entry.time,
            entry_positions=entry.positions.clone(),
            entry_momenta=entry.momenta.clone(),
        )

    def flush(self) -> list[SpawnCandidate]:
        values = [
            dataclasses.replace(
                candidate,
                entry_time=self.entries[key].time,
                entry_positions=self.entries[key].positions.clone(),
                entry_momenta=self.entries[key].momenta.clone(),
            )
            for key, candidate in self.pending.items()
        ]
        self.pending.clear()
        self.entries.clear()
        return values

    def to_dict(self) -> dict:
        def encode(candidate):
            data = dataclasses.asdict(candidate)
            for key in (
                "positions",
                "momenta",
                "nac",
                "energies",
                "entry_positions",
                "entry_momenta",
            ):
                value = data.get(key)
                if value is None:
                    continue
                array = B.to_numpy(value)
                data[key] = (
                    {"real": array.real.tolist(), "imag": array.imag.tolist()}
                    if np.iscomplexobj(array)
                    else array.tolist()
                )
            return data

        return {
            "threshold": self.threshold,
            "pending": {f"{key[0]}:{key[1]}": encode(value) for key, value in self.pending.items()},
            "entries": {f"{key[0]}:{key[1]}": encode(value) for key, value in self.entries.items()},
        }

    @classmethod
    def from_dict(cls, data: dict) -> SpawnMonitor:
        monitor = cls(float(data["threshold"]))

        def decode(item):
            for key in (
                "positions",
                "momenta",
                "nac",
                "energies",
                "entry_positions",
                "entry_momenta",
            ):
                if item.get(key) is not None:
                    value = item[key]
                    if isinstance(value, dict) and "real" in value:
                        item[key] = np.asarray(value["real"]) + 1j * np.asarray(value["imag"])
                    else:
                        item[key] = np.asarray(value)
            return SpawnCandidate(**item)

        for field in ("pending", "entries"):
            target = getattr(monitor, field)
            for key, value in data.get(field, {}).items():
                parent, state = key.rsplit(":", 1)
                target[(parent, int(state))] = decode(value)
        return monitor
