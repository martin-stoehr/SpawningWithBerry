"""Task-driven AIMS simulation orchestration."""

from __future__ import annotations

import copy
import dataclasses
import importlib
import importlib.util
import json
import math
import multiprocessing as mp
import os
import resource
import threading
import time as walltime
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import backend as B
from .config import HESSIAN_FROM_PROVIDER, ConfigError, SimulationConfig, config_from_dict
from .core import MatrixSet, SimulationState, TrajectoryBasisFunction
from .dynamics.classical import berry_boris_step, verlet_drift, verlet_kick
from .dynamics.gaussian import pair_centroid
from .dynamics.hamiltonian import (
    BerryExactHamiltonian,
    SaddlePointHamiltonian,
    npi_time_derivative,
)
from .dynamics.quantum import (
    GaussianPhases,
    QuantumPropagationError,
    adaptive_cayley_step,
    metric_norm,
    rk45_step,
)
from .electronic.base import (
    ElectronicProperties,
    ElectronicStructureError,
    ElectronicStructureProvider,
    ElectronicStructureRequest,
    ElectronicStructureResult,
    ProviderCapabilityError,
    WavefunctionState,
    request_on_device,
)
from .gauge.berry import GaugeTracker, transform_nacs
from .geometry import (
    STATIONARY_GRADIENT,
    InitialConditionError,
    atomic_numbers,
    largest_bond_strain,
    masses_and_widths,
    read_hessian,
    read_momenta,
    read_xyz,
    sample_wigner,
)
from .io.storage import CheckpointManager, HDF5Writer, restorable_checkpoint
from .spawning import (
    SpawnCandidate,
    SpawnMonitor,
    make_child,
    make_coupling_optimized_child,
    make_isotropic_child,
    nac_norm,
    overlaps_existing,
    projected_coupling,
    prune_by_overlap,
    trajectory_populations,
)
from .tasks import SerialExecutor, Task, TaskKind, TaskQueue

_WORKER_PROVIDER: ElectronicStructureProvider | None = None


def _initialize_electronic_worker(provider: ElectronicStructureProvider) -> None:
    global _WORKER_PROVIDER
    _WORKER_PROVIDER = provider


def _worker_evaluate(request: ElectronicStructureRequest) -> ElectronicStructureResult:
    if _WORKER_PROVIDER is None:
        raise RuntimeError("electronic worker provider was not initialized")
    return _WORKER_PROVIDER.evaluate(request)


@dataclasses.dataclass(frozen=True)
class SimulationResult:
    run_directory: Path
    history: Path
    checkpoint: Path
    state: SimulationState
    events: tuple[dict[str, Any], ...]


def _array_payload(value: torch.Tensor | np.ndarray | None) -> dict[str, Any] | None:
    if value is None:
        return None
    array = B.to_numpy(value)
    payload: dict[str, Any] = {"real": array.real.tolist(), "shape": list(array.shape)}
    if np.iscomplexobj(array):
        payload["imag"] = array.imag.tolist()
    return payload


def _array_from_payload(payload: dict[str, Any] | None) -> np.ndarray | None:
    if payload is None:
        return None
    array = np.asarray(payload["real"])
    if "imag" in payload:
        array = array + 1j * np.asarray(payload["imag"])
    return array.reshape(payload["shape"])


def _state_payload(state: SimulationState) -> dict[str, Any]:
    trajectories = []
    for trajectory in state.trajectories:
        electronic = trajectory.electronic
        trajectories.append(
            {
                "positions": _array_payload(trajectory.positions),
                "momenta": _array_payload(trajectory.momenta),
                "widths": _array_payload(trajectory.widths),
                "masses": _array_payload(trajectory.masses),
                "state": trajectory.state,
                "time": trajectory.time,
                "label": trajectory.label,
                "identifier": trajectory.identifier,
                "parent_id": trajectory.parent_id,
                "generation": trajectory.generation,
                "phase": trajectory.phase,
                "last_spawn_time": trajectory.last_spawn_time,
                "spawn_count": trajectory.spawn_count,
                "wavefunction_id": (
                    trajectory.previous_wavefunction.identifier
                    if trajectory.previous_wavefunction is not None
                    else None
                ),
                "electronic": None
                if electronic is None
                else {
                    "energies": _array_payload(electronic.energies),
                    "gradients": _array_payload(electronic.gradients),
                    "gradient_mask": _array_payload(electronic.gradient_mask),
                    "nacs": _array_payload(electronic.nacs),
                    "nac_mask": _array_payload(electronic.nac_mask),
                    "state_overlaps": _array_payload(electronic.state_overlaps),
                },
            }
        )
    matrices = (
        None
        if state.matrices is None
        else {
            "S": _array_payload(state.matrices.overlap),
            "H": _array_payload(state.matrices.hamiltonian),
            "Sdot": _array_payload(state.matrices.sdot),
        }
    )
    return {
        "trajectories": trajectories,
        "amplitudes": _array_payload(state.amplitudes),
        "quantum_time": state.quantum_time,
        "step": state.step,
        "matrices": matrices,
        "events": copy.deepcopy(state.events),
    }


def _state_from_payload(payload: dict[str, Any]) -> SimulationState:
    trajectories = []
    for item in payload["trajectories"]:
        electronic_payload = item["electronic"]
        electronic = None
        if electronic_payload is not None:
            electronic = ElectronicStructureResult(
                energies=_array_from_payload(electronic_payload["energies"]),
                gradients=_array_from_payload(electronic_payload["gradients"]),
                gradient_mask=_array_from_payload(electronic_payload.get("gradient_mask")),
                nacs=_array_from_payload(electronic_payload["nacs"]),
                nac_mask=_array_from_payload(electronic_payload.get("nac_mask")),
                state_overlaps=_array_from_payload(electronic_payload["state_overlaps"]),
            )
        wavefunction_id = item["wavefunction_id"]
        trajectories.append(
            TrajectoryBasisFunction(
                positions=_array_from_payload(item["positions"]),
                momenta=_array_from_payload(item["momenta"]),
                widths=_array_from_payload(item["widths"]),
                masses=_array_from_payload(item["masses"]),
                state=item["state"],
                time=item["time"],
                label=item["label"],
                identifier=item["identifier"],
                parent_id=item["parent_id"],
                generation=item["generation"],
                phase=item["phase"],
                previous_wavefunction=(
                    WavefunctionState(wavefunction_id) if wavefunction_id is not None else None
                ),
                electronic=electronic,
                last_spawn_time=item["last_spawn_time"],
                spawn_count=item["spawn_count"],
            )
        )
    matrices_payload = payload["matrices"]
    matrices = (
        None
        if matrices_payload is None
        else MatrixSet(
            _array_from_payload(matrices_payload["S"]),
            _array_from_payload(matrices_payload["H"]),
            _array_from_payload(matrices_payload["Sdot"]),
        )
    )
    return SimulationState(
        trajectories=trajectories,
        amplitudes=_array_from_payload(payload["amplitudes"]),
        quantum_time=payload["quantum_time"],
        step=payload["step"],
        matrices=matrices,
        events=copy.deepcopy(payload["events"]),
    )


@dataclasses.dataclass
class SpawnReplaySnapshot:
    key: tuple[str, int]
    state: SimulationState
    queue: dict[str, Any]
    rng_state: dict[str, Any]
    monitor: dict[str, Any]
    centroid_wavefunctions: dict[str, str]
    classical_energy_references: dict[str, float]
    classical_energy_gate_active: dict[str, bool]
    quantum_energy_reference: float | None
    quantum_norm_reference: float | None = None
    forced_nuclear_time_steps: dict[str, float] = dataclasses.field(default_factory=dict)
    replay_suppressed: dict[tuple[str, int], float] = dataclasses.field(default_factory=dict)
    quantum_energy_gate_active: bool = False
    centroid_nacs: dict[str, torch.Tensor] = dataclasses.field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": [self.key[0], self.key[1]],
            "state": _state_payload(self.state),
            "queue": self.queue,
            "rng_state": self.rng_state,
            "monitor": self.monitor,
            "centroid_wavefunctions": self.centroid_wavefunctions,
            "classical_energy_references": self.classical_energy_references,
            "classical_energy_gate_active": self.classical_energy_gate_active,
            "quantum_energy_reference": self.quantum_energy_reference,
            "quantum_norm_reference": self.quantum_norm_reference,
            "forced_nuclear_time_steps": self.forced_nuclear_time_steps,
            "replay_suppressed": {
                f"{key[0]}:{key[1]}": value for key, value in self.replay_suppressed.items()
            },
            "quantum_energy_gate_active": self.quantum_energy_gate_active,
            "centroid_nacs": {
                key: _array_payload(value) for key, value in self.centroid_nacs.items()
            },
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> SpawnReplaySnapshot:
        return cls(
            key=(str(payload["key"][0]), int(payload["key"][1])),
            state=_state_from_payload(payload["state"]),
            queue=payload["queue"],
            rng_state=payload["rng_state"],
            monitor=payload["monitor"],
            centroid_wavefunctions=dict(payload.get("centroid_wavefunctions", {})),
            classical_energy_references={
                str(key): float(value)
                for key, value in payload.get("classical_energy_references", {}).items()
            },
            classical_energy_gate_active={
                str(key): bool(value)
                for key, value in payload.get("classical_energy_gate_active", {}).items()
            },
            quantum_energy_reference=(
                None
                if payload.get("quantum_energy_reference") is None
                else float(payload["quantum_energy_reference"])
            ),
            quantum_norm_reference=(
                None
                if payload.get("quantum_norm_reference") is None
                else float(payload["quantum_norm_reference"])
            ),
            forced_nuclear_time_steps={
                str(key): float(value)
                for key, value in payload.get("forced_nuclear_time_steps", {}).items()
            },
            replay_suppressed={
                (key.rsplit(":", 1)[0], int(key.rsplit(":", 1)[1])): float(value)
                for key, value in payload.get("replay_suppressed", {}).items()
            },
            quantum_energy_gate_active=bool(payload.get("quantum_energy_gate_active", False)),
            centroid_nacs={
                str(key): _array_from_payload(value)
                for key, value in payload.get("centroid_nacs", {}).items()
            },
        )


@dataclasses.dataclass
class ReplayWindow:
    identifier: str
    frontier_step: int
    frontier_time: float
    entry: SpawnReplaySnapshot
    spawn_task_identifier: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "identifier": self.identifier,
            "frontier_step": self.frontier_step,
            "frontier_time": self.frontier_time,
            "entry": self.entry.to_dict(),
            "spawn_task_identifier": self.spawn_task_identifier,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ReplayWindow:
        return cls(
            identifier=str(payload["identifier"]),
            frontier_step=int(payload["frontier_step"]),
            frontier_time=float(payload["frontier_time"]),
            entry=SpawnReplaySnapshot.from_dict(payload["entry"]),
            spawn_task_identifier=str(payload["spawn_task_identifier"]),
        )


def _provider_from_config(config: SimulationConfig) -> ElectronicStructureProvider:
    if config.electronic.provider == "pyscf":
        from .electronic.pyscf import from_config

        return from_config(config)
    if config.electronic.provider == "seqm":
        from .electronic.seqm import from_config as seqm_from_config

        return seqm_from_config(config)
    if config.electronic.provider in {"berry", "berry_2d"}:
        from .models import BerryModel2DParallelTransport

        options = config.electronic.settings
        return BerryModel2DParallelTransport(
            energy=float(options.get("energy", 0.02)),
            sharpness=float(options.get("sharpness", 3.0)),
            phase_gradient=float(options.get("phase_gradient", 5.0)),
        )
    if config.electronic.provider in {"python", "custom"}:
        factory_path = config.electronic.settings.get("factory")
        if not isinstance(factory_path, str) or ":" not in factory_path:
            raise ValueError("a custom provider requires electronic.custom.factory (module:object)")
        module_name, object_name = factory_path.split(":", 1)
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError:
            candidate = (
                config.source.parent / f"{module_name.replace('.', '/')}.py"
                if config.source
                else None
            )
            if candidate is None or not candidate.is_file():
                raise
            spec = importlib.util.spec_from_file_location(
                f"aims_berry_user_{module_name}", candidate
            )
            if spec is None or spec.loader is None:
                raise ImportError(f"cannot load custom provider module {candidate}") from None
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        factory = getattr(module, object_name)
        return factory(config)
    raise ValueError(f"unknown provider {config.electronic.provider!r}")


class SimulationRunner:
    def __init__(
        self,
        config: SimulationConfig,
        provider: ElectronicStructureProvider,
        *,
        restart: bool = False,
    ):
        self.config = config
        self.provider = provider
        self.is_restart = restart
        self.device = B.set_device(config.dynamics.device)
        self.electronic_device = torch.device(config.provider_device)
        if self.electronic_device.type == "cuda" and self.electronic_device.index is None:
            self.electronic_device = torch.device("cuda", torch.cuda.current_device())
        self.atoms, initial_positions = read_xyz(config.system.geometry, config.system.units)
        self.atomic_numbers = atomic_numbers(self.atoms)
        masses, widths = masses_and_widths(
            self.atoms, config.dynamics.gaussian_widths, config.system.masses
        )
        self.masses = masses.reshape(initial_positions.shape)
        self.widths = widths.reshape(initial_positions.shape)
        self.rng = np.random.default_rng(config.initial_conditions.seed)
        self.queue = TaskQueue()
        self.executor = SerialExecutor()
        self.monitor = SpawnMonitor(config.spawning.threshold)
        self.gauge_tracker = GaugeTracker()
        self.centroid_cache: dict[bytes, ElectronicStructureResult] = {}
        self.centroid_previous: dict[str, WavefunctionState] = {}
        self.centroid_nac_previous: dict[str, torch.Tensor] = {}
        # Geometry, energies, gradients and gradient mask of each evaluated wavefunction, by
        # identifier: the reference of the energy/gradient continuity check of the next step that
        # names it as ``previous``.
        self.continuity_references: dict[str, tuple[torch.Tensor, ...]] = {}
        self.active_spawn_snapshot: SpawnReplaySnapshot | None = None
        self.active_replay: ReplayWindow | None = None
        self.active_step_snapshot: SpawnReplaySnapshot | None = None
        # The most recently committed interval's start is the lower bracket of
        # a newly detected threshold crossing.  Retaining it makes spawn entry
        # semantics agree with PySpawn instead of labeling the upper endpoint.
        self.previous_step_start_snapshot: SpawnReplaySnapshot | None = None
        self._in_replay = False
        self.deferred_spawns: list[SpawnCandidate] = []
        self.replay_suppressed: dict[tuple[str, int], float] = {}
        self.forced_nuclear_time_steps: dict[str, float] = {}
        self.last_quantum_diagnostics: dict[str, Any] = {}
        self.last_matrix_diagnostics: dict[str, Any] = {}
        self.metrics_lock = threading.Lock()
        self.runtime_metrics: dict[str, float] = {
            "electronic_calls": 0.0,
            "electronic_seconds": 0.0,
            "tbf_electronic_calls": 0.0,
            "centroid_electronic_calls": 0.0,
            "scf_seconds": 0.0,
            "casscf_seconds": 0.0,
            "gradient_seconds": 0.0,
            "nac_seconds": 0.0,
            "gradient_evaluations": 0.0,
            "nac_evaluations": 0.0,
            "nac_pairs_screened_by_gap": 0.0,
            "centroid_cache_hits": 0.0,
            "checkpoint_count": 0.0,
            "checkpoint_seconds": 0.0,
            "replay_seconds": 0.0,
        }
        self.classical_energy_references: dict[str, float] = {}
        self.classical_energy_gate_active: dict[str, bool] = {}
        self.quantum_energy_reference: float | None = None
        self.quantum_norm_reference: float | None = None
        self.quantum_energy_gate_active = False
        requested_workers = config.electronic.workers
        self.electronic_workers = (
            requested_workers
            if config.electronic.provider == "pyscf" and self._coupling_mode() == "nac"
            else 1
        )
        self.run_directory = config.output.run_directory
        self.run_directory.mkdir(parents=True, exist_ok=True)
        self.task_journal = self.run_directory / "task-journal.jsonl"
        self.checkpoints = CheckpointManager(
            self.run_directory / "checkpoint", config.output.checkpoint_keep
        )
        if restart:
            self.state = self._restore_state()
        else:
            momenta = np.zeros_like(initial_positions)
            initial_event = None
            if config.initial_conditions.method == "wigner":
                initial_positions, momenta, initial_event = self._wigner_initial_condition(
                    initial_positions, masses
                )
            elif config.initial_conditions.momenta is not None:
                momenta = read_momenta(config.initial_conditions.momenta, len(self.atoms))
            trajectory = TrajectoryBasisFunction(
                positions=initial_positions,
                momenta=momenta,
                widths=self.widths,
                masses=self.masses,
                state=config.initial_conditions.state,
                identifier=f"tbf-{config.initial_conditions.seed:016x}-0000",
            )
            self.state = SimulationState(
                [trajectory], torch.ones(1, dtype=B.COMPLEX, device=self.device)
            )
            if initial_event is not None:
                self.state.events.append(initial_event)
        self.electronic_pool: ProcessPoolExecutor | None = None
        if self.electronic_workers > 1:
            self.electronic_pool = ProcessPoolExecutor(
                max_workers=self.electronic_workers,
                mp_context=mp.get_context("spawn"),
                initializer=_initialize_electronic_worker,
                initargs=(self.provider,),
            )
        self.writer = HDF5Writer(
            self.run_directory / "simulation.h5",
            config,
            self.atoms,
            restart=restart,
        )
        self._validate_capabilities()

    def _wigner_initial_condition(
        self, reference: np.ndarray, masses: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Projected Wigner sample around ``reference``, checked for implausible bond distortions."""
        config = self.config
        hessian_source: dict[str, Any] = {"hessian": str(config.initial_conditions.hessian)}
        if config.initial_conditions.hessian == HESSIAN_FROM_PROVIDER:
            hessian, hessian_source = self._provider_hessian(reference)
        else:
            hessian = read_hessian(
                config.initial_conditions.hessian,
                config.initial_conditions.hessian_units,
                len(self.atoms),
            )
            hessian_source["hessian_units"] = config.initial_conditions.hessian_units
        sample = sample_wigner(
            reference,
            masses,
            hessian,
            self.rng,
            config.initial_conditions.temperature,
            min_wavenumber=config.initial_conditions.min_wavenumber,
        )
        worst = largest_bond_strain(self.atoms, reference, sample.positions)
        event: dict[str, Any] = {
            "kind": "initial_condition",
            "time": 0.0,
            "method": "wigner",
            "temperature": config.initial_conditions.temperature,
            "min_wavenumber": config.initial_conditions.min_wavenumber,
            "sampled_modes": int(sample.wavenumbers.size),
            "lowest_wavenumbers": [round(float(w), 2) for w in sample.wavenumbers[:5]],
            "excluded_wavenumbers": [round(float(w), 2) for w in sample.excluded_wavenumbers],
            "rigid_body_projected": sample.rigid_body_projected,
            **hessian_source,
        }
        if worst is not None:
            i, j = worst.atoms
            event["largest_bond_strain"] = {
                "atoms": [i, j],
                "reference_angstrom": round(worst.reference_length, 4),
                "sampled_angstrom": round(worst.length, 4),
                "strain": round(worst.strain, 4),
            }
            limit = config.initial_conditions.max_bond_strain
            if limit is not None and worst.strain > limit:
                raise InitialConditionError(
                    f"Wigner initial condition (random_seed {config.initial_conditions.seed}) changes the "
                    f"{self.atoms[i]}{i}-{self.atoms[j]}{j} bond from {worst.reference_length:.3f} to "
                    f"{worst.length:.3f} A ({100 * worst.strain:.0f} %, max_initial_bond_strain "
                    f"{limit:g}). Check the Hessian (units, atom order, reference geometry) and the "
                    "lowest sampled modes "
                    f"{[round(float(w), 1) for w in sample.wavenumbers[:5]]} cm^-1. A very soft mode "
                    "(a torsion) sampled at high temperature has a large amplitude, and its linear "
                    "Cartesian displacement stretches bonds; wigner_min_wavenumber leaves such modes "
                    "at the reference."
                )
        return sample.positions, sample.momenta, event

    def _provider_hessian(self, reference: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        """The ground-state Hessian (Eh/bohr^2) at ``reference`` from the electronic-structure provider.

        The reference must be a stationary point of state 0 (Wigner sampling expands about a minimum),
        so the gradient there is checked.  The Hessian is written to ``initial_hessian.txt`` in the
        run directory, so the initial conditions can be reproduced without the provider.
        """
        if not self.provider.capabilities.hessian:
            raise ConfigError(
                f"provider {self.config.electronic.provider!r} cannot provide Hessians; give `hessian FILE` "
                "with `hessian_units`"
            )
        request = ElectronicStructureRequest(
            atoms=self.atoms,
            atomic_numbers=self.atomic_numbers,
            geometry=B.real(reference, device=self.electronic_device),
            states=tuple(range(self.config.electronic.states)),
            properties=frozenset(
                {
                    ElectronicProperties.ENERGIES,
                    ElectronicProperties.GRADIENTS,
                    ElectronicProperties.HESSIAN,
                }
            ),
            active_state=0,
            time=0.0,
            gradient_states=(0,),
        )
        result = self.provider.evaluate(request).validate(request)
        hessian = B.to_numpy(result.hessian)
        gradient = float(np.max(np.abs(B.to_numpy(result.gradients[0]))))
        if gradient > STATIONARY_GRADIENT:
            raise InitialConditionError(
                f"the geometry is not a stationary point of state 0 (max |gradient| {gradient:.2e} "
                f"Eh/bohr > {STATIONARY_GRADIENT:g}); optimize it before requesting the Hessian "
                "for Wigner sampling"
            )
        path = self.run_directory / "initial_hessian.txt"
        np.savetxt(
            path,
            hessian,
            fmt="%.15e",
            header="ground-state Hessian (Eh/bohr^2) at the reference geometry, from the provider; "
            "reuse with `hessian initial_hessian.txt` and `hessian_units hartree/bohr^2`",
        )
        return hessian, {
            "hessian": "provider",
            "hessian_file": str(path),
            "reference_max_gradient": gradient,
        }

    def _validate_capabilities(self) -> None:
        if not self.provider.capabilities.energies or not self.provider.capabilities.gradients:
            raise ProviderCapabilityError("dynamics requires energies and gradients")
        mode = self._coupling_mode()
        if (
            self.config.electronic.states > 1
            and mode == "nac"
            and not self.provider.capabilities.nacs
        ):
            raise ProviderCapabilityError("NAC coupling requested but unavailable")
        if (
            self.config.electronic.states > 1
            and mode == "npi"
            and not self.provider.capabilities.npi_tdc
        ):
            raise ProviderCapabilityError(
                "NPI coupling requested but provider overlaps are not certified"
            )
        if self.config.spawning.strategy == "coupling_optimized":
            try:
                import cma  # noqa: F401
            except ImportError as exc:
                raise ProviderCapabilityError(
                    "coupling_optimized spawning requires `pip install aims-berry[optimize]`"
                ) from exc

    def close(self) -> None:
        if self.electronic_pool is not None:
            self.electronic_pool.shutdown(wait=True, cancel_futures=True)
            self.electronic_pool = None

    def _coupling_mode(self) -> str:
        if self.config.dynamics.coupling_mode != "auto":
            return self.config.dynamics.coupling_mode
        return "npi" if self.provider.capabilities.npi_tdc else "nac"

    def _request(
        self,
        geometry: torch.Tensor,
        active_state: int,
        time: float,
        previous=None,
        *,
        gradients: bool = True,
        gradient_states: tuple[int, ...] | None = None,
        nac_pairs: tuple[tuple[int, int], ...] | None = None,
        seed=None,
    ) -> ElectronicStructureRequest:
        properties = {ElectronicProperties.ENERGIES}
        if gradients:
            properties.add(ElectronicProperties.GRADIENTS)
        if self.config.electronic.states > 1:
            if self._coupling_mode() == "npi":
                properties.add(ElectronicProperties.STATE_OVERLAPS)
            elif nac_pairs is None or len(nac_pairs) > 0:
                properties.add(ElectronicProperties.NACS)
        return ElectronicStructureRequest(
            atoms=self.atoms,
            atomic_numbers=self.atomic_numbers,
            geometry=B.real(geometry, device=self.device),
            states=tuple(range(self.config.electronic.states)),
            properties=frozenset(properties),
            active_state=active_state,
            time=time,
            previous=previous,
            gradient_states=(
                (active_state,) if gradients and gradient_states is None else gradient_states
            ),
            nac_pairs=nac_pairs,
            nac_gap_threshold=self.config.dynamics.nac_gap_threshold,
            # A seed only stands in for a missing history.
            seed=seed if previous is None else None,
        )

    def _evaluate(
        self,
        geometry: torch.Tensor,
        active_state: int,
        time: float,
        previous=None,
        *,
        gradients: bool = True,
        gradient_states: tuple[int, ...] | None = None,
        nac_pairs: tuple[tuple[int, int], ...] | None = None,
        seed=None,
    ) -> ElectronicStructureResult:
        request = self._request(
            geometry,
            active_state,
            time,
            previous,
            gradients=gradients,
            gradient_states=gradient_states,
            nac_pairs=nac_pairs,
            seed=seed,
        )
        return self._evaluate_requests([request])[0]

    def _dispatch(self, requests: list[ElectronicStructureRequest]) -> list[Any]:
        """Run requests on the provider; failures are returned in place."""
        if self.electronic_device != self.device:
            requests = [request_on_device(r, self.electronic_device) for r in requests]
        if self.electronic_pool is not None:
            futures = [self.electronic_pool.submit(_worker_evaluate, r) for r in requests]
            outputs: list[Any] = []
            for future in futures:
                try:
                    outputs.append(future.result())
                except ElectronicStructureError as exc:
                    outputs.append(exc)
            return outputs
        batch = getattr(self.provider, "evaluate_batch", None)
        if callable(batch):
            return batch(requests, return_exceptions=True)
        outputs = []
        for request in requests:
            try:
                outputs.append(self.provider.evaluate(request))
            except ElectronicStructureError as exc:
                outputs.append(exc)
        return outputs

    def _evaluate_requests(
        self,
        requests: list[ElectronicStructureRequest],
        *,
        tolerate=None,
    ) -> list[ElectronicStructureResult | ElectronicStructureError]:
        """Evaluate requests in one provider batch and post-process each result.

        Results keep request order.  Retryable failures are re-dispatched (as a
        smaller batch) up to ``electronic_retries`` times; the first non-retryable
        failure, in request order, is raised after earlier results were processed,
        matching sequential evaluation.  Failures accepted by ``tolerate`` are
        returned in their slot instead (used by per-TBF step refinement).
        """
        results: list[ElectronicStructureResult | None] = [None] * len(requests)
        pending = list(range(len(requests)))
        attempt = 0
        while pending:
            started = walltime.perf_counter()
            outputs = self._dispatch([requests[index] for index in pending])
            share = (walltime.perf_counter() - started) / max(len(pending), 1)
            retry: list[int] = []
            for index, output in zip(pending, outputs):
                if isinstance(output, ElectronicStructureError):
                    if output.retryable and attempt < self.config.dynamics.electronic_retries:
                        retry.append(index)
                        continue
                    if tolerate is not None and tolerate(output):
                        results[index] = output
                        continue
                    raise output
                if isinstance(output, BaseException):
                    raise output
                output = output.validate(requests[index])
                failure = self._continuity_failure(requests[index], output)
                if failure is not None:
                    if tolerate is not None and tolerate(failure):
                        results[index] = failure
                        continue
                    raise failure
                results[index] = self._postprocess_result(requests[index], output, share)
            pending = retry
            attempt += 1
        return results  # type: ignore[return-value]

    def _continuity_failure(
        self, request: ElectronicStructureRequest, result: ElectronicStructureResult
    ) -> ElectronicStructureError | None:
        """Check a result against its basis function's previous step (``config.continuity``).

        Three checks, in this order: each root's overlap with the same root of the previous step
        (the provider reports them as ``ci_root_diagonal_overlaps``), the provider's own checks
        (``continuity_violations``: dicts with ``kind`` and ``message``), and the energy change
        against the trapezoidal prediction from both steps' gradients.  Under policy ``error`` the
        first failure is returned (non-retryable; root and energy/gradient failures refine the
        nuclear step), under ``record`` all are added to the result's ``continuity_warnings``.  A
        failed energy/gradient check names what the provider says could have caused a jump (the
        ``continuity_hint`` of its events of this call).
        """
        if request.previous is None:
            return None
        settings = self.config.continuity
        metadata = result.metadata
        provider = metadata.get("provider", "electronic")
        violations: list[tuple[dict[str, Any], str]] = []
        diagonal = metadata.get("ci_root_diagonal_overlaps")
        if diagonal is not None and len(diagonal):
            diagonal = [float(value) for value in diagonal]
            if min(diagonal) < settings.ci_root_overlap_min:
                record = {"kind": "ci_root_overlap", "diagonal_overlaps": diagonal}
                message = f"{provider} CI-root continuity failure: diagonal_overlaps={diagonal}"
                suggestion = metadata.get("root_assignment_suggestion")
                if suggestion is not None:
                    record["assignment_suggestion"] = [int(value) for value in suggestion]
                    message += f", assignment_suggestion={record['assignment_suggestion']}"
                record["minimum"] = settings.ci_root_overlap_min
                violations.append((record, f"{message}, minimum={settings.ci_root_overlap_min}"))
        for violation in metadata.get("continuity_violations", ()):
            record = dict(violation)
            violations.append((record, str(record.pop("message"))))
        residuals = self._energy_gradient_residuals(request, result)
        if residuals is not None:
            metadata["energy_gradient_residuals"] = residuals
            worst = max((abs(value) for value in residuals if math.isfinite(value)), default=0.0)
            tolerance = settings.energy_gradient_tolerance
            if worst > tolerance:
                hints = [
                    str(event["continuity_hint"])
                    for event in metadata.get("provider_events", ())
                    if event.get("continuity_hint")
                ]
                violations.append(
                    (
                        {
                            "kind": "energy_gradient_residual",
                            "residuals": residuals,
                            "tolerance": tolerance,
                        },
                        f"{provider} energy/gradient continuity failure: "
                        f"residuals={residuals}, tolerance={tolerance}"
                        + "".join(f"; {hint}" for hint in hints),
                    )
                )
        if not violations:
            return None
        if settings.policy == "error":
            return ElectronicStructureError(violations[0][1], retryable=False)
        metadata["continuity_warnings"] = [
            *metadata.get("continuity_warnings", ()),
            *(record for record, _message in violations),
        ]
        return None

    def _energy_gradient_residuals(
        self, request: ElectronicStructureRequest, result: ElectronicStructureResult
    ) -> list[float] | None:
        """Per state, the energy change since the previous step minus the trapezoidal prediction
        ``(g_prev + g) . dx / 2`` (Eh); NaN where either step lacks the gradient, None without a
        reference."""
        if result.gradients is None:
            return None
        reference = self._continuity_reference(request.previous.identifier)
        if reference is None:
            return None
        geometry, energies, gradients, mask = (
            value.to(result.energies.device) for value in reference
        )
        available = mask & result.gradient_mask
        if not bool(torch.any(available)):
            return None
        displacement = request.geometry - geometry
        predicted = 0.5 * torch.sum(
            (gradients[available] + result.gradients[available]) * displacement[None], dim=(1, 2)
        )
        actual = result.energies[available] - energies[available]
        residuals = [float("nan")] * len(request.states)
        for state, value in zip(torch.nonzero(available).flatten().tolist(), actual - predicted):
            residuals[state] = float(value)
        return residuals

    def _continuity_reference(self, identifier: str) -> tuple[torch.Tensor, ...] | None:
        reference = self.continuity_references.get(identifier)
        if reference is not None:
            return reference
        # After a restart: the restored basis function whose last evaluation this was.
        for trajectory in self.state.trajectories:
            electronic = trajectory.electronic
            if (
                trajectory.previous_wavefunction is None
                or trajectory.previous_wavefunction.identifier != identifier
                or electronic is None
                or electronic.gradients is None
            ):
                continue
            energies = B.real(electronic.energies, device=self.device)
            mask = (
                torch.ones(energies.shape[0], dtype=torch.bool, device=self.device)
                if electronic.gradient_mask is None
                else B.boolean(electronic.gradient_mask, device=self.device)
            )
            reference = (
                B.real(trajectory.positions, device=self.device),
                energies,
                B.real(electronic.gradients, device=self.device),
                mask,
            )
            self.continuity_references[identifier] = reference
            return reference
        return None

    def _postprocess_result(
        self,
        request: ElectronicStructureRequest,
        result: ElectronicStructureResult,
        seconds: float,
    ) -> ElectronicStructureResult:
        gradients = ElectronicProperties.GRADIENTS in request.properties
        result = result.validate(request)
        if result.gradients is not None and result.wavefunction is not None:
            self.continuity_references[result.wavefunction.identifier] = (
                request.geometry.detach().clone(),
                result.energies.detach().clone(),
                result.gradients.detach().clone(),
                result.gradient_mask.clone(),
            )
        with self.metrics_lock:
            timings = result.metadata.get("timings", {})
            self.runtime_metrics["electronic_calls"] += 1
            self.runtime_metrics["electronic_seconds"] += seconds
            call_kind = "tbf_electronic_calls" if gradients else "centroid_electronic_calls"
            self.runtime_metrics[call_kind] += 1
            for timing_name in ("scf_seconds", "casscf_seconds"):
                self.runtime_metrics[timing_name] += float(timings.get(timing_name, 0.0))
            for timing_name in ("gradient_seconds", "nac_seconds"):
                values = timings.get(timing_name, {})
                self.runtime_metrics[timing_name] += float(
                    sum(values.values()) if isinstance(values, dict) else values
                )
            self.runtime_metrics["gradient_evaluations"] += float(
                int(torch.count_nonzero(result.gradient_mask))
                if result.gradient_mask is not None
                else 0
            )
            self.runtime_metrics["nac_evaluations"] += float(
                len(result.metadata.get("evaluated_nac_pairs", ()))
            )
            self.runtime_metrics["nac_pairs_screened_by_gap"] += float(
                len(result.metadata.get("screened_nac_pairs", ()))
            )
        adopt = getattr(self.provider, "adopt_wavefunction", None)
        if callable(adopt):
            adopt(result.wavefunction)
        warnings = result.metadata.get("continuity_warnings", ())
        if warnings:
            with self.metrics_lock:
                for warning in warnings:
                    warning_payload = copy.deepcopy(warning)
                    warning_kind = warning_payload.pop("kind", "unknown")
                    self.state.events.append(
                        {
                            "kind": "electronic_continuity_warning",
                            "continuity_kind": warning_kind,
                            "time": float(request.time),
                            "active_state": int(request.active_state),
                            "request_kind": ("tbf" if gradients else "centroid"),
                            **warning_payload,
                        }
                    )
        # Provider decisions worth a permanent record (e.g. the active space chosen
        # for a new basis function); each is a dict with a ``kind``.
        provider_events = result.metadata.get("provider_events", ())
        if provider_events:
            with self.metrics_lock:
                for event in provider_events:
                    record = {
                        "time": float(request.time),
                        "active_state": int(request.active_state),
                        "request_kind": ("tbf" if gradients else "centroid"),
                        **copy.deepcopy(event),
                    }
                    if event.get("continuity_hint"):
                        # The step's energy/gradient residuals measure what the hinted change did.
                        record["energy_gradient_residuals"] = result.metadata.get(
                            "energy_gradient_residuals"
                        )
                    self.state.events.append(record)
        if result.state_overlaps is not None:
            if self._coupling_mode() == "npi":
                # A provider-certified NPI overlap is the physical
                # finite-step electronic transport.  Polar-aligning the
                # complete manifold here would turn a unitary overlap
                # into the identity and erase the time-derivative
                # coupling.  Root assignment and phase continuity are
                # therefore the provider's responsibility in NPI mode.
                result.metadata["gauge_transport"] = "provider_certified_npi"
            else:
                transform = self.gauge_tracker.align(result.state_overlaps)
                order = transform.permutation
                result.energies = result.energies[order]
                if result.gradients is not None:
                    result.gradients = result.gradients[order]
                    result.gradient_mask = result.gradient_mask[order]
                if result.nacs is not None:
                    reordered = result.nacs[order][:, order]
                    result.nacs = transform_nacs(reordered, transform.unitary)
                    result.nac_mask = result.nac_mask[order][:, order]
                result.state_overlaps = transform.aligned_overlap
                result.metadata["gauge_permutation"] = order.tolist()
                result.metadata["gauge_unitary"] = transform.unitary
                result.validate(request)
        return result

    def _trajectory_request(
        self,
        trajectory: TrajectoryBasisFunction,
        geometry: torch.Tensor | None = None,
        time: float | None = None,
    ) -> ElectronicStructureRequest:
        return self._request(
            trajectory.positions if geometry is None else geometry,
            trajectory.state,
            trajectory.time if time is None else time,
            trajectory.previous_wavefunction,
            gradient_states=(trajectory.state,),
            nac_pairs=self._trajectory_nac_pairs(trajectory.state),
        )

    def _evaluate_trajectories(self, indices: list[int]) -> None:
        """Evaluate several TBFs at their current positions in one batch."""
        if not indices:
            return
        trajectories = [self.state.trajectories[index] for index in indices]
        results = self._evaluate_requests([self._trajectory_request(t) for t in trajectories])
        for trajectory, result in zip(trajectories, results):
            trajectory.electronic = result
            trajectory.previous_wavefunction = result.wavefunction

    def _evaluate_trajectory(self, index: int) -> None:
        self._evaluate_trajectories([index])

    def _evaluate_missing_trajectories(self) -> None:
        self._evaluate_trajectories(
            [
                index
                for index, trajectory in enumerate(self.state.trajectories)
                if trajectory.electronic is None
            ]
        )

    def _trajectory_nac_pairs(self, state: int) -> tuple[tuple[int, int], ...]:
        return tuple(
            (min(state, target), max(state, target))
            for target in range(self.config.electronic.states)
            if target != state
        )

    @staticmethod
    def _centroid_pair_key(left: TrajectoryBasisFunction, right: TrajectoryBasisFunction) -> str:
        return f"{left.identifier}:{right.identifier}"

    def _centroid_key(
        self,
        left: TrajectoryBasisFunction,
        right: TrajectoryBasisFunction,
        geometry: torch.Tensor,
    ) -> bytes:
        pair = self._centroid_pair_key(left, right).encode()
        return pair + b"\0" + np.round(B.to_numpy(geometry), 12).tobytes()

    def _evaluate_centroid(
        self,
        left: TrajectoryBasisFunction,
        right: TrajectoryBasisFunction,
        geometry: torch.Tensor,
    ) -> ElectronicStructureResult:
        return self._evaluate_centroids([(left, right, geometry)])[0]

    def _evaluate_centroids(
        self,
        pairs: list[tuple[TrajectoryBasisFunction, TrajectoryBasisFunction, torch.Tensor]],
    ) -> list[ElectronicStructureResult]:
        """Evaluate all uncached pair centroids in one batch, then serve from the cache."""
        keys = [self._centroid_key(left, right, geometry) for left, right, geometry in pairs]
        missing: dict[bytes, int] = {}
        for position, key in enumerate(keys):
            if key not in self.centroid_cache and key not in missing:
                missing[key] = position
        hits = len(keys) - len(missing)
        if hits:
            with self.metrics_lock:
                self.runtime_metrics["centroid_cache_hits"] += hits
        requests = []
        for position in missing.values():
            left, right, geometry = pairs[position]
            requests.append(
                self._request(
                    geometry,
                    right.state,
                    self.state.quantum_time,
                    self.centroid_previous.get(self._centroid_pair_key(left, right)),
                    # A new pair starts from one of its TBFs' electronic states.
                    seed=right.previous_wavefunction or left.previous_wavefunction,
                    gradients=False,
                    nac_pairs=(
                        ()
                        if left.state == right.state
                        else ((min(left.state, right.state), max(left.state, right.state)),)
                    ),
                )
            )
        if requests:
            results = self._evaluate_requests(requests)
            for (key, position), result in zip(missing.items(), results):
                left, right, _geometry = pairs[position]
                self._finish_centroid(left, right, key, result)
        return [self.centroid_cache[key] for key in keys]

    def _finish_centroid(
        self,
        left: TrajectoryBasisFunction,
        right: TrajectoryBasisFunction,
        key: bytes,
        result: ElectronicStructureResult,
    ) -> None:
        pair = self._centroid_pair_key(left, right)
        self.centroid_cache[key] = result
        if result.wavefunction is not None:
            self.centroid_previous[pair] = result.wavefunction
        if (
            left.state != right.state
            and result.nacs is not None
            and result.nac_mask is not None
            and bool(result.nac_mask[left.state, right.state])
        ):
            state_i, state_j = left.state, right.state
            current_nac = result.nac_between(state_i, state_j).clone()
            previous_nac = self.centroid_nac_previous.get(pair)
            phase = 1.0 + 0.0j
            if previous_nac is not None:
                overlap = B.vdot(previous_nac.to(current_nac.device), current_nac)
                if float(overlap.abs()) > 1.0e-14:
                    phase = complex(B.angle_phase(overlap))
                    current_nac = current_nac * phase
                    result.nacs[state_i, state_j] = current_nac
                    result.nacs[state_j, state_i] = -current_nac.conj()
            self.centroid_nac_previous[pair] = current_nac
            result.metadata["centroid_nac_parallel_transport_phase"] = phase

    def _build_matrices(self, dt: float | None = None) -> MatrixSet:
        dt = self.config.dynamics.time_step if dt is None else float(dt)
        velocities = [
            trajectory.momenta / trajectory.masses for trajectory in self.state.trajectories
        ]
        forces = [
            -trajectory.electronic.gradient_at_state(trajectory.state)
            for trajectory in self.state.trajectories
        ]
        assembler = (
            BerryExactHamiltonian(self.provider)
            if self.provider.__class__.__name__ == "BerryModel2DParallelTransport"
            else SaddlePointHamiltonian(
                self._coupling_mode(), self.config.spawning.pair_overlap_threshold
            )
        )
        trajectories = self.state.trajectories
        total_pairs = len(trajectories) * (len(trajectories) - 1) // 2
        pairs, _nuclear = SaddlePointHamiltonian.active_pairs(
            trajectories, self.config.spawning.pair_overlap_threshold
        )
        active_pairs = sum(1 for i, j in pairs if i != j)
        evaluator = self._evaluate_centroid
        if isinstance(assembler, SaddlePointHamiltonian):
            # One batched electronic call for every unscreened centroid; the
            # assembler then reads the cache (identical keys: same centroid formula).
            self._evaluate_centroids(
                [
                    (
                        trajectories[i],
                        trajectories[j],
                        pair_centroid(trajectories[i], trajectories[j]),
                    )
                    for i, j in pairs
                    if i != j or trajectories[j].electronic is None
                ]
            )

            def evaluator(left, right, geometry):
                cached = self.centroid_cache.get(self._centroid_key(left, right, geometry))
                return (
                    cached if cached is not None else self._evaluate_centroid(left, right, geometry)
                )

        matrices = assembler.build(
            trajectories,
            evaluator,
            velocities,
            forces,
            dt,
            self._lagrangian_phase_rates(trajectories),
        )
        self.state.matrices = matrices
        self.last_matrix_diagnostics = {
            "total_tbf_pairs": total_pairs,
            "active_tbf_pairs": active_pairs,
            "screened_tbf_pairs": total_pairs - active_pairs,
            "pair_overlap_threshold": self.config.spawning.pair_overlap_threshold,
        }
        return matrices

    def _coupling_region_active(self) -> bool:
        for trajectory in self.state.trajectories:
            electronic = trajectory.electronic
            if electronic is None:
                continue
            for target in range(self.config.electronic.states):
                if target == trajectory.state:
                    continue
                gap = abs(electronic.energies[target] - electronic.energies[trajectory.state])
                if gap > min(
                    self.config.spawning.max_energy_gap, self.config.dynamics.nac_gap_threshold
                ):
                    continue
                if self._coupling_mode() == "npi":
                    if electronic.state_overlaps is None:
                        continue
                    coupling = abs(self._npi_tdc(electronic)[trajectory.state, target])
                else:
                    if (
                        electronic.nacs is None
                        or electronic.nac_mask is None
                        or not electronic.nac_mask[trajectory.state, target]
                    ):
                        continue
                    nac = electronic.nac_between(trajectory.state, target)
                    coupling = (
                        nac_norm(nac)
                        if self.config.spawning.metric == "nac_norm"
                        else projected_coupling(trajectory, nac)
                    )
                if coupling >= self.config.spawning.threshold:
                    return True
        return False

    def _npi_tdc(self, electronic: ElectronicStructureResult) -> torch.Tensor:
        if electronic.state_overlaps is None:
            raise RuntimeError("NPI coupling requested without a state-overlap matrix")
        interval = float(
            electronic.metadata.get(
                "overlap_time_step",
                self.config.dynamics.coupling_time_step or self.config.dynamics.time_step,
            )
        )
        if interval <= 0.0:
            interval = self.config.dynamics.coupling_time_step or self.config.dynamics.time_step
        return npi_time_derivative(electronic.state_overlaps, interval)

    @staticmethod
    def _time_key(value: float) -> str:
        return f"{float(value):.12f}"

    def _nuclear_time_step(self, target_time: float) -> float:
        """Step from the current time: the regular step, or a shorter forced one."""
        coupling_dt = self.config.dynamics.coupling_time_step or self.config.dynamics.time_step
        selected = coupling_dt if self._coupling_region_active() else self.config.dynamics.time_step
        forced = self.forced_nuclear_time_steps.get(self._time_key(self.state.quantum_time))
        if forced is not None:
            selected = min(selected, forced)
        return min(float(selected), target_time - self.state.quantum_time)

    def _grow_nuclear_time_step(self, start_time: float) -> None:
        """After an accepted refined step, allow twice that step from the new time.

        A refined step thus grows back to the regular step by doubling instead
        of retrying the regular step at every time behind a sharp feature.
        """
        forced = self.forced_nuclear_time_steps.get(self._time_key(start_time))
        if forced is None:
            return
        grown = 2.0 * forced
        if grown >= self.config.dynamics.time_step - 1.0e-15:
            return
        key = self._time_key(self.state.quantum_time)
        self.forced_nuclear_time_steps[key] = min(
            grown, self.forced_nuclear_time_steps.get(key, grown)
        )

    def _refined_nuclear_time_step(self, current: float) -> float | None:
        floor = (
            self.config.dynamics.min_nuclear_time_step
            if self.config.dynamics.min_nuclear_time_step is not None
            else self.config.dynamics.time_step / 32.0
        )
        candidate = max(0.5 * current, floor)
        return None if candidate >= current - 1.0e-15 else candidate

    @staticmethod
    def _is_refinable_electronic_failure(exc: BaseException) -> bool:
        return any(
            marker in str(exc)
            for marker in (
                "energy/gradient continuity failure",
                "CI-root continuity failure",
            )
        )

    def _regularization_ladder(self) -> tuple[float, ...]:
        """Return deterministic overlap cutoffs, starting with the configured value."""
        configured = float(self.config.spawning.regularization_threshold)
        canonical = (1.0e-4, 1.0e-5, 1.0e-6, 1.0e-8)
        if abs(configured - canonical[0]) <= 1.0e-16:
            return canonical
        return (configured,)

    def _retry_nuclear_step(
        self,
        snapshot: SpawnReplaySnapshot | None,
        current_dt: float,
        reason: str,
    ) -> bool:
        refined = self._refined_nuclear_time_step(current_dt)
        if snapshot is None or refined is None:
            return False
        self._restore_spawn_snapshot(snapshot)
        self.forced_nuclear_time_steps[self._time_key(self.state.quantum_time)] = refined
        self.state.events.append(
            {
                "kind": "nuclear_step_refinement",
                "time": self.state.quantum_time,
                "from_dt": current_dt,
                "to_dt": refined,
                "reason": reason,
            }
        )
        self.active_step_snapshot = None
        self._checkpoint()
        return True

    @staticmethod
    def _trajectory_energy_components(
        trajectory: TrajectoryBasisFunction,
    ) -> tuple[float, float, float]:
        if trajectory.electronic is None:
            raise RuntimeError(f"trajectory {trajectory.label} has no electronic energy")
        kinetic = float(torch.sum(trajectory.momenta**2 / (2.0 * trajectory.masses)))
        potential = float(trajectory.electronic.energies[trajectory.state])
        return kinetic, potential, kinetic + potential

    @classmethod
    def _trajectory_energy(cls, trajectory: TrajectoryBasisFunction) -> float:
        return cls._trajectory_energy_components(trajectory)[2]

    def _check_classical_energies(self) -> None:
        tolerance = (
            self.config.energy.tolerance
            if self.config.energy.classical_tolerance is None
            else self.config.energy.classical_tolerance
        )
        for trajectory in self.state.trajectories:
            kinetic, potential, energy = self._trajectory_energy_components(trajectory)
            reference = self.classical_energy_references.setdefault(trajectory.identifier, energy)
            comparison_limit = tolerance + self.config.energy.classical_numerical_margin
            if abs(energy - reference) > comparison_limit:
                if self.config.energy.classical_policy == "error":
                    raise RuntimeError(
                        "classical energy violation: "
                        f"trajectory={trajectory.label}, reference={reference}, "
                        f"kinetic={kinetic}, potential={potential}, "
                        f"current={energy}, drift={energy - reference}, "
                        f"tolerance={tolerance}, "
                        f"numerical_margin={self.config.energy.classical_numerical_margin}"
                    )
                if not self.classical_energy_gate_active.get(trajectory.identifier, False):
                    self.state.events.append(
                        {
                            "kind": "classical_energy_threshold",
                            "time": self.state.quantum_time,
                            "trajectory": trajectory.label,
                            "trajectory_id": trajectory.identifier,
                            "reference": reference,
                            "kinetic": kinetic,
                            "potential": potential,
                            "current": energy,
                            "drift": energy - reference,
                            "tolerance": tolerance,
                            "policy": self.config.energy.classical_policy,
                        }
                    )
                self.classical_energy_gate_active[trajectory.identifier] = True
            else:
                self.classical_energy_gate_active[trajectory.identifier] = False

    def _check_quantum_energy(self) -> float:
        if self.state.matrices is None:
            raise RuntimeError("quantum energy requires assembled matrices")
        denominator = B.vdot(
            self.state.amplitudes,
            self.state.matrices.overlap @ self.state.amplitudes,
        )
        energy = float(
            (
                B.vdot(
                    self.state.amplitudes,
                    self.state.matrices.hamiltonian @ self.state.amplitudes,
                )
                / denominator
            ).real
        )
        if self.quantum_energy_reference is None:
            self.quantum_energy_reference = energy
        else:
            drift = energy - self.quantum_energy_reference
            exceeded = abs(drift) > self.config.energy.tolerance
            if exceeded and self.config.energy.quantum_policy == "error":
                raise RuntimeError(
                    "quantum energy violation: "
                    f"reference={self.quantum_energy_reference}, current={energy}, "
                    f"drift={drift}"
                )
            if exceeded and not self.quantum_energy_gate_active:
                self.state.events.append(
                    {
                        "kind": "quantum_energy_threshold",
                        "time": self.state.quantum_time,
                        "reference": self.quantum_energy_reference,
                        "current": energy,
                        "drift": drift,
                        "tolerance": self.config.energy.tolerance,
                        "policy": self.config.energy.quantum_policy,
                    }
                )
            self.quantum_energy_gate_active = exceeded
        return energy

    def _lagrangian_phase_rates(
        self, trajectories: list[TrajectoryBasisFunction]
    ) -> list[float] | None:
        if self.config.dynamics.tbf_phase != "lagrangian":
            return None
        return [
            trajectory.lagrangian_phase_rate(trajectory.electronic.energies[trajectory.state])
            for trajectory in trajectories
        ]

    def _advance_phase(
        self, trajectory: TrajectoryBasisFunction, start_rate: float | None, dt: float
    ) -> None:
        """Trapezoidal phase update over a completed Verlet step (endpoint data set)."""
        if start_rate is None:
            return
        end_rate = trajectory.lagrangian_phase_rate(
            trajectory.electronic.energies[trajectory.state]
        )
        trajectory.phase += 0.5 * dt * (start_rate + end_rate)

    def _tbf_phases(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        """(phases, phase rates) of all TBFs, or None for frozen phases."""
        rates = self._lagrangian_phase_rates(self.state.trajectories)
        if rates is None:
            return None
        phases = [trajectory.phase for trajectory in self.state.trajectories]
        return (
            torch.tensor(phases, dtype=B.REAL, device=self.device),
            torch.tensor(rates, dtype=B.REAL, device=self.device),
        )

    def _cayley_energy_reference(self) -> str:
        return "effective" if self.config.dynamics.tbf_phase == "lagrangian" else "hamiltonian"

    def _uses_boris(self) -> bool:
        return all(
            hasattr(self.provider, name) for name in ("connection", "curvature", "scalar_gradient")
        )

    def _propagate_trajectory(self, index: int, dt: float | None = None) -> None:
        self._propagate_trajectories([index], dt)

    def _propagate_trajectories(self, indices: list[int], dt: float | None = None) -> None:
        """Velocity-Verlet step of several TBFs with one batched endpoint evaluation.

        Every TBF drifts with its start-point gradient, all endpoints are evaluated
        together, then every TBF takes its closing half-kick.  Per TBF this is
        exactly :func:`velocity_verlet`; an endpoint failure aborts the whole
        batch before any TBF is modified.
        """
        dt = self.config.dynamics.time_step if dt is None else float(dt)
        trajectories = [self.state.trajectories[index] for index in indices]
        if self.config.dynamics.nuclear_substepping == "tbf" and dt > 0 and not self._uses_boris():
            self._propagate_with_tbf_substeps(trajectories, dt)
            return
        if self._uses_boris():
            for trajectory in trajectories:
                trajectory.positions, trajectory.momenta = berry_boris_step(
                    trajectory.positions,
                    trajectory.momenta,
                    trajectory.masses,
                    trajectory.state,
                    dt,
                    self.provider.connection,
                    self.provider.curvature,
                    self.provider.scalar_gradient,
                )
                trajectory.time += dt
                trajectory.electronic = None
            self.state.matrices = None
            return
        drifted = [
            verlet_drift(
                trajectory.positions,
                trajectory.momenta,
                trajectory.masses,
                dt,
                trajectory.electronic.gradients[trajectory.state],
            )
            for trajectory in trajectories
        ]
        start_rates = self._lagrangian_phase_rates(trajectories) or [None] * len(trajectories)
        results = self._evaluate_requests(
            [
                self._trajectory_request(trajectory, positions, trajectory.time + dt)
                for trajectory, (positions, _half) in zip(trajectories, drifted)
            ]
        )
        for trajectory, (positions, half), result, rate in zip(
            trajectories, drifted, results, start_rates
        ):
            trajectory.positions = positions
            trajectory.momenta = verlet_kick(half, dt, result.gradient_at_state(trajectory.state))
            trajectory.time += dt
            trajectory.electronic = result
            trajectory.previous_wavefunction = result.wavefunction
            self._advance_phase(trajectory, rate, dt)
        self.state.matrices = None

    def _classical_energy_violation(
        self,
        trajectory: TrajectoryBasisFunction,
        momenta: torch.Tensor,
        result: ElectronicStructureResult,
    ) -> str | None:
        """Reason a trial substep breaks the classical-energy gate, if it does.

        Mirrors :meth:`_check_classical_energies`, which still records the
        authoritative events at the outer step; this only decides refinement.
        """
        if not (
            self.config.dynamics.adaptive_classical_timestep
            and self.config.energy.classical_policy == "error"
        ):
            return None
        reference = self.classical_energy_references.get(trajectory.identifier)
        if reference is None:
            return None
        tolerance = (
            self.config.energy.tolerance
            if self.config.energy.classical_tolerance is None
            else self.config.energy.classical_tolerance
        )
        kinetic = float(torch.sum(momenta**2 / (2.0 * trajectory.masses)))
        energy = kinetic + float(result.energies[trajectory.state])
        if abs(energy - reference) > tolerance + self.config.energy.classical_numerical_margin:
            return (
                "classical energy violation: "
                f"trajectory={trajectory.label}, reference={reference}, current={energy}, "
                f"drift={energy - reference}, tolerance={tolerance}"
            )
        return None

    def _propagate_with_tbf_substeps(
        self, trajectories: list[TrajectoryBasisFunction], dt: float
    ) -> None:
        """Advance every TBF by ``dt`` with its own adaptive velocity-Verlet substeps.

        All TBFs that still have to reach the outer endpoint are evaluated in one
        batch per pass.  A TBF whose trial substep fails a refinable electronic
        continuity check or the classical-energy gate halves only its own substep
        (down to ``dynamics.min_nuclear_time_step``) and retries from its last accepted
        state; the others continue.  Outer-step synchronization (centroids and the
        quantum step) is unchanged, so the endpoints agree with global refinement
        up to the integration error of the refined members.
        """
        targets = [trajectory.time + dt for trajectory in trajectories]
        steps = [dt] * len(trajectories)
        active = list(range(len(trajectories)))
        tolerate = self._is_refinable_electronic_failure
        while active:
            sizes, drifted, requests = [], [], []
            for slot in active:
                trajectory = trajectories[slot]
                remaining = targets[slot] - trajectory.time
                size = remaining if steps[slot] >= remaining - 1.0e-12 else steps[slot]
                positions, half = verlet_drift(
                    trajectory.positions,
                    trajectory.momenta,
                    trajectory.masses,
                    size,
                    trajectory.electronic.gradients[trajectory.state],
                )
                sizes.append(size)
                drifted.append((positions, half))
                requests.append(
                    self._trajectory_request(trajectory, positions, trajectory.time + size)
                )
            outputs = self._evaluate_requests(requests, tolerate=tolerate)
            still_active = []
            for slot, size, (positions, half), output in zip(active, sizes, drifted, outputs):
                trajectory = trajectories[slot]
                reason = None
                momenta = None
                if isinstance(output, ElectronicStructureError):
                    reason = str(output)
                else:
                    momenta = verlet_kick(half, size, output.gradient_at_state(trajectory.state))
                    reason = self._classical_energy_violation(trajectory, momenta, output)
                if reason is not None:
                    refined = self._refined_nuclear_time_step(size)
                    if refined is None:
                        error = (
                            output
                            if isinstance(output, ElectronicStructureError)
                            else RuntimeError(reason)
                        )
                        error.refinement_exhausted = True
                        raise error
                    self.state.events.append(
                        {
                            "kind": "tbf_step_refinement",
                            "time": trajectory.time,
                            "trajectory": trajectory.label,
                            "trajectory_id": trajectory.identifier,
                            "from_dt": size,
                            "to_dt": refined,
                            "reason": reason,
                        }
                    )
                    steps[slot] = refined
                    still_active.append(slot)
                    continue
                start_rate = (
                    trajectory.lagrangian_phase_rate(
                        trajectory.electronic.energies[trajectory.state]
                    )
                    if self.config.dynamics.tbf_phase == "lagrangian"
                    else None
                )
                trajectory.positions = positions
                trajectory.momenta = momenta
                trajectory.time = (
                    targets[slot]
                    if abs(targets[slot] - (trajectory.time + size)) < 1.0e-12
                    else trajectory.time + size
                )
                trajectory.electronic = output
                trajectory.previous_wavefunction = output.wavefunction
                self._advance_phase(trajectory, start_rate, size)
                if trajectory.time < targets[slot] - 1.0e-12:
                    still_active.append(slot)
            active = still_active
        self.state.matrices = None

    def _propagate_amplitudes(
        self,
        start_matrices: MatrixSet,
        end_matrices: MatrixSet,
        dt: float,
        phases: GaussianPhases | None,
    ) -> None:
        """Propagate the TBF amplitudes over one outer step and check norm and energy.

        Uses the adaptive Cayley integrator (with the regularization ladder) or the
        frozen-generator exponential (``rk45``); the accepted coefficients are kept
        raw, and norm, population, and quantum-energy gates are applied afterwards.
        """
        before = metric_norm(self.state.amplitudes, start_matrices.overlap)
        if self.quantum_norm_reference is None:
            self.quantum_norm_reference = before
        if self.config.dynamics.quantum_integrator == "cayley":
            rejected_thresholds = []
            failure: QuantumPropagationError | None = None
            for regularization in self._regularization_ladder():
                try:
                    result = adaptive_cayley_step(
                        self.state.amplitudes,
                        start_matrices,
                        end_matrices,
                        dt,
                        threshold=regularization,
                        convergence_tolerance=self.config.energy.norm_tolerance,
                        norm_tolerance=min(self.config.energy.norm_tolerance, 1.0e-10),
                        min_time_step=self.config.dynamics.min_coefficient_time_step,
                        energy_reference=self._cayley_energy_reference(),
                        phases=phases,
                    )
                    break
                except QuantumPropagationError as exc:
                    failure = exc
                    rejected_thresholds.append(regularization)
            else:
                assert failure is not None
                result = failure.result
                self.last_quantum_diagnostics = {
                    "quantum_substeps": result.substeps,
                    "raw_norm_before": result.norm_before,
                    "raw_norm_after": result.norm_after_raw,
                    "quantum_convergence_error": result.convergence_error,
                    "metric_compatibility_residual": result.metric_residual,
                    "retained_overlap_eigenvalues": result.retained_overlap_eigenvalues,
                    "quantum_converged": 0,
                    "regularization_threshold": rejected_thresholds[-1],
                    "rejected_regularization_thresholds": rejected_thresholds,
                }
                raise failure
            self.state.amplitudes = result.amplitudes
            self.last_quantum_diagnostics = {
                "quantum_substeps": result.substeps,
                "raw_norm_before": result.norm_before,
                "raw_norm_after": result.norm_after_raw,
                "quantum_convergence_error": result.convergence_error,
                "metric_compatibility_residual": result.metric_residual,
                "retained_overlap_eigenvalues": result.retained_overlap_eigenvalues,
                "quantum_converged": 1,
                "regularization_threshold": regularization,
                "rejected_regularization_thresholds": rejected_thresholds,
            }
        else:
            propagated = rk45_step(
                self.state.amplitudes,
                start_matrices,
                dt,
                self.config.spawning.regularization_threshold,
                end_matrices,
                energy_reference=self._cayley_energy_reference(),
                phases=phases,
            )
            after = metric_norm(propagated, end_matrices.overlap)
            if abs(after - before) > min(self.config.energy.norm_tolerance, 1.0e-10):
                raise RuntimeError(f"quantum norm violation: before={before}, after={after}")
            # Preserve the accepted raw solution.  The norm gate above
            # detects drift; rescaling here would conceal it.
            self.state.amplitudes = propagated
            self.last_quantum_diagnostics = {
                "quantum_substeps": 1,
                "raw_norm_before": before,
                "raw_norm_after": after,
                "quantum_convergence_error": 0.0,
                "metric_compatibility_residual": np.nan,
                "quantum_converged": 1,
            }
        self.state.matrices = end_matrices
        population_sum = float(
            torch.sum(self.state.populations(num_states=self.config.electronic.states))
        )
        endpoint_norm = metric_norm(self.state.amplitudes, end_matrices.overlap)
        # The adaptive step still targets a 1e-10 local metric defect.
        # Accumulated roundoff is monitored separately so a harmless
        # long-time O(1e-10) drift does not terminate production.
        absolute_norm_tolerance = self.config.energy.cumulative_norm_tolerance
        if abs(endpoint_norm - self.quantum_norm_reference) > absolute_norm_tolerance:
            raise RuntimeError(
                "cumulative quantum norm violation: "
                f"reference={self.quantum_norm_reference}, "
                f"current={endpoint_norm}, tolerance={absolute_norm_tolerance}"
            )
        if abs(population_sum - endpoint_norm) > 1.0e-10:
            raise RuntimeError(
                "state population sum is inconsistent with metric norm: "
                f"populations={population_sum}, norm={endpoint_norm}"
            )
        quantum_energy = self._check_quantum_energy()
        self.last_quantum_diagnostics["quantum_energy_checked"] = quantum_energy
        self.last_quantum_diagnostics["quantum_energy_reference"] = self.quantum_energy_reference
        self.last_quantum_diagnostics["quantum_energy_drift"] = (
            quantum_energy - self.quantum_energy_reference
        )
        self.last_quantum_diagnostics["state_population_sum"] = population_sum

    def _current_snapshot(self, key: tuple[str, int]) -> SpawnReplaySnapshot:
        return SpawnReplaySnapshot(
            key=key,
            state=_state_from_payload(_state_payload(self.state)),
            queue=copy.deepcopy(self.queue.to_dict()),
            rng_state=copy.deepcopy(self.rng.bit_generator.state),
            monitor=copy.deepcopy(self.monitor.to_dict()),
            centroid_wavefunctions={
                name: wavefunction.identifier
                for name, wavefunction in self.centroid_previous.items()
            },
            classical_energy_references=copy.deepcopy(self.classical_energy_references),
            classical_energy_gate_active=copy.deepcopy(self.classical_energy_gate_active),
            quantum_energy_reference=self.quantum_energy_reference,
            quantum_norm_reference=self.quantum_norm_reference,
            forced_nuclear_time_steps=copy.deepcopy(self.forced_nuclear_time_steps),
            replay_suppressed=copy.deepcopy(self.replay_suppressed),
            quantum_energy_gate_active=self.quantum_energy_gate_active,
            centroid_nacs={
                key: B.cplx(value).clone() for key, value in self.centroid_nac_previous.items()
            },
        )

    def _capture_spawn_snapshot(
        self,
        key: tuple[str, int],
        source: SpawnReplaySnapshot | None = None,
    ) -> None:
        snapshot = self._current_snapshot(key) if source is None else copy.deepcopy(source)
        snapshot.key = key
        self.active_spawn_snapshot = snapshot

    def _restore_spawn_snapshot(self, snapshot: SpawnReplaySnapshot) -> None:
        self.state = _state_from_payload(_state_payload(snapshot.state))
        self.queue = TaskQueue.from_dict(copy.deepcopy(snapshot.queue))
        self.rng.bit_generator.state = copy.deepcopy(snapshot.rng_state)
        self.monitor = SpawnMonitor.from_dict(copy.deepcopy(snapshot.monitor))
        self.centroid_previous = {
            key: WavefunctionState(identifier)
            for key, identifier in snapshot.centroid_wavefunctions.items()
        }
        self.centroid_cache.clear()
        self.classical_energy_references = copy.deepcopy(snapshot.classical_energy_references)
        self.classical_energy_gate_active = copy.deepcopy(snapshot.classical_energy_gate_active)
        self.quantum_energy_reference = snapshot.quantum_energy_reference
        self.quantum_norm_reference = snapshot.quantum_norm_reference
        self.forced_nuclear_time_steps = copy.deepcopy(snapshot.forced_nuclear_time_steps)
        self.replay_suppressed = copy.deepcopy(snapshot.replay_suppressed)
        self.quantum_energy_gate_active = snapshot.quantum_energy_gate_active
        self.centroid_nac_previous = {
            key: B.cplx(value).clone() for key, value in snapshot.centroid_nacs.items()
        }
        self.previous_step_start_snapshot = None

    def _observe_spawning(self) -> list[SpawnCandidate]:
        if (
            self.config.electronic.states < 2
            or len(self.state.trajectories) >= self.config.spawning.max_trajectories
        ):
            return []
        contributions = trajectory_populations(self.state)
        emitted: list[SpawnCandidate] = []
        for index, trajectory in enumerate(self.state.trajectories):
            if trajectory.electronic is None:
                continue
            for target in range(self.config.electronic.states):
                if target == trajectory.state:
                    continue
                key = (trajectory.identifier, target)
                # A completed window found during transactional replay is
                # processed after that replay commits.  Do not start a second
                # window for the same pair against the first window's snapshot;
                # doing so produced multiple deferred candidates but only one
                # rollback state, and the second candidate then failed with a
                # missing spawn snapshot.
                if any(SpawnMonitor.key(candidate) == key for candidate in self.deferred_spawns):
                    continue
                frontier = self.replay_suppressed.get(key)
                if frontier is not None:
                    if trajectory.time <= frontier + 1.0e-12:
                        continue
                    del self.replay_suppressed[key]
                if self.active_spawn_snapshot is not None:
                    if key != self.active_spawn_snapshot.key:
                        continue
                else:
                    if contributions[index] < self.config.spawning.population:
                        completed = self.monitor.close(key)
                        if completed is not None:
                            emitted.append(completed)
                        continue
                    if trajectory.time - trajectory.last_spawn_time < self.config.spawning.cooldown:
                        completed = self.monitor.close(key)
                        if completed is not None:
                            emitted.append(completed)
                        continue
                gap = abs(
                    trajectory.electronic.energies[target]
                    - trajectory.electronic.energies[trajectory.state]
                )
                if gap > self.config.spawning.max_energy_gap:
                    completed = self.monitor.close(key)
                    if completed is not None:
                        emitted.append(completed)
                    continue
                if self._coupling_mode() == "npi":
                    if trajectory.electronic.state_overlaps is None:
                        completed = self.monitor.close(key)
                        if completed is not None:
                            emitted.append(completed)
                        continue
                    nac = torch.zeros_like(trajectory.positions, dtype=B.COMPLEX)
                    coupling = abs(self._npi_tdc(trajectory.electronic)[trajectory.state, target])
                else:
                    if (
                        trajectory.electronic.nacs is None
                        or trajectory.electronic.nac_mask is None
                        or not trajectory.electronic.nac_mask[trajectory.state, target]
                    ):
                        completed = self.monitor.close(key)
                        if completed is not None:
                            emitted.append(completed)
                        continue
                    nac = trajectory.electronic.nac_between(trajectory.state, target)
                    coupling = (
                        nac_norm(nac)
                        if self.config.spawning.metric == "nac_norm"
                        else projected_coupling(trajectory, nac)
                    )
                candidate = SpawnCandidate(
                    index,
                    target,
                    coupling,
                    trajectory.time,
                    trajectory.positions.clone(),
                    trajectory.momenta.clone(),
                    nac.clone(),
                    trajectory.electronic.energies.clone(),
                    parent_id=trajectory.identifier,
                )
                crossing_entry = None
                crossing_snapshot = None
                if (
                    self.active_spawn_snapshot is None
                    and candidate.coupling >= self.config.spawning.threshold
                    and SpawnMonitor.key(candidate) not in self.monitor.pending
                ):
                    crossing_snapshot = self.previous_step_start_snapshot
                    if crossing_snapshot is not None:
                        entry_parent = next(
                            (
                                value
                                for value in crossing_snapshot.state.trajectories
                                if value.identifier == trajectory.identifier
                            ),
                            None,
                        )
                        if entry_parent is not None:
                            crossing_entry = dataclasses.replace(
                                candidate,
                                time=entry_parent.time,
                                positions=entry_parent.positions.clone(),
                                momenta=entry_parent.momenta.clone(),
                            )
                    self._capture_spawn_snapshot(key, crossing_snapshot)
                completed = self.monitor.observe(candidate, entry=crossing_entry)
                if completed is not None:
                    emitted.append(completed)
        return emitted

    def _backpropagate_spawn_child(
        self,
        child: TrajectoryBasisFunction,
        entry_time: float,
        seed=None,
    ) -> TrajectoryBasisFunction:
        """Backpropagate a provisional child with local transactional refinement.

        Spawn maxima and threshold entries can straddle the same sharp electronic
        regions that require refined ordinary nuclear steps.  A rejected trial
        must not mutate the accepted child history, so every substep is attempted
        on a private copy and committed only after its endpoint passes the
        provider's continuity checks.  ``seed`` (the parent's wavefunction) lets the
        provider start the child on the parent's orbitals/active space.
        """
        if child.electronic is None:
            child.electronic = self._evaluate(
                child.positions,
                child.state,
                child.time,
                child.previous_wavefunction,
                gradient_states=(child.state,),
                nac_pairs=self._trajectory_nac_pairs(child.state),
                seed=seed,
            )
            child.previous_wavefunction = child.electronic.wavefunction

        coupling_dt = self.config.dynamics.coupling_time_step or self.config.dynamics.time_step
        while child.time - 1.0e-12 > entry_time:
            trial_dt = min(coupling_dt, child.time - entry_time)
            while True:
                trial_child = copy.deepcopy(child)
                self.state.trajectories.append(trial_child)
                try:
                    self._propagate_trajectory(len(self.state.trajectories) - 1, -trial_dt)
                except ElectronicStructureError as exc:
                    refinable = self._is_refinable_electronic_failure(exc)
                    refined = self._refined_nuclear_time_step(trial_dt) if refinable else None
                    if refined is None:
                        raise
                    self.state.events.append(
                        {
                            "kind": "spawn_backprop_refinement",
                            "time": child.time,
                            "from_dt": trial_dt,
                            "to_dt": refined,
                            "threshold_entry_time": entry_time,
                            "child": child.label,
                            "reason": str(exc),
                        }
                    )
                    trial_dt = refined
                    continue
                finally:
                    self.state.trajectories.pop()
                child = trial_child
                break
        return child

    def _spawn(self, candidate: SpawnCandidate) -> None:
        if len(self.state.trajectories) >= self.config.spawning.max_trajectories:
            return
        parent_index = next(
            (
                index
                for index, trajectory in enumerate(self.state.trajectories)
                if trajectory.identifier == candidate.parent_id
            ),
            candidate.parent_index,
        )
        parent = self.state.trajectories[parent_index]
        if self.config.spawning.strategy == "coupling_optimized":
            child = make_coupling_optimized_child(
                candidate, parent, self.config.initial_conditions.seed + parent.spawn_count
            )
        elif self.config.spawning.momentum == "isotropic":
            child = make_isotropic_child(candidate, parent)
        else:
            child = make_child(candidate, parent)
        if child is None:
            self.state.events.append(
                {"kind": "failed_spawn", "time": candidate.time, "reason": "energy_shell"}
            )
            self.active_spawn_snapshot = None
            return
        if overlaps_existing(child, self.state.trajectories, self.config.spawning.overlap_max):
            self.state.events.append(
                {
                    "kind": "failed_spawn",
                    "time": candidate.time,
                    "reason": "maximum_overlap",
                }
            )
            self.active_spawn_snapshot = None
            return
        parent_energy = float(
            torch.sum(candidate.momenta**2 / (2.0 * parent.masses))
            + candidate.energies[parent.state]
        )
        child_energy = float(
            torch.sum(child.momenta**2 / (2.0 * child.masses)) + candidate.energies[child.state]
        )
        energy_mismatch = abs(child_energy - parent_energy)
        if energy_mismatch > 1.0e-8:
            raise RuntimeError(f"spawn energy mismatch {energy_mismatch} Eh exceeds 1e-8 Eh")
        # Build the child's missing history back to the threshold-entry time.
        entry_time = candidate.entry_time if candidate.entry_time is not None else candidate.time
        backprop_event_start = len(self.state.events)
        child = self._backpropagate_spawn_child(
            child, entry_time, seed=parent.previous_wavefunction
        )
        backprop_events = copy.deepcopy(self.state.events[backprop_event_start:])

        snapshot = self.active_spawn_snapshot
        if snapshot is None:
            raise RuntimeError("spawn replay snapshot is missing")
        if overlaps_existing(child, snapshot.state.trajectories, self.config.spawning.overlap_max):
            self.state.events.append(
                {
                    "kind": "failed_spawn",
                    "time": candidate.time,
                    "reason": "entry_overlap",
                    "threshold_entry_time": entry_time,
                    "parent": parent.label,
                    "target_state": child.state,
                }
            )
            self.active_spawn_snapshot = None
            return
        frontier_time = self.state.quantum_time
        frontier_step = self.state.step
        replay_key = snapshot.key
        self._restore_spawn_snapshot(snapshot)
        self.active_spawn_snapshot = None
        self.state.events.extend(backprop_events)
        restored_parent = next(
            trajectory
            for trajectory in self.state.trajectories
            if trajectory.identifier == replay_key[0]
        )
        restored_parent.spawn_count += 1
        restored_parent.last_spawn_time = candidate.time
        index = self.state.add_trajectory(child, amplitude=0j)
        if child.electronic is None:
            self._evaluate_trajectory(index)
        self.replay_suppressed[replay_key] = frontier_time
        self.state.events.append(
            {
                "kind": "spawn",
                "time": candidate.time,
                "parent": parent.label,
                "child": child.label,
                "target_state": child.state,
                "coupling": candidate.coupling,
                "index": index,
                "threshold_entry_time": entry_time,
                "replay_frontier_time": frontier_time,
                "energy_mismatch": energy_mismatch,
                "child_amplitude_at_insertion": 0.0,
            }
        )
        self.classical_energy_references[child.identifier] = self._trajectory_energy(child)
        self.state.matrices = None
        self._build_matrices()
        window_id = (
            f"{self.state.step:08d}-{replay_key[0][:12]}-s{replay_key[1]}-to-{frontier_step:08d}"
        )
        entry_snapshot = self._current_snapshot(replay_key)
        self.active_replay = ReplayWindow(
            identifier=window_id,
            frontier_step=frontier_step,
            frontier_time=frontier_time,
            entry=entry_snapshot,
            spawn_task_identifier=(
                f"spawn:{candidate.parent_index}:{candidate.target_state}:{candidate.time}"
            ),
        )
        self.writer.begin_replay(window_id, entry_step=self.state.step, frontier_step=frontier_step)
        self.writer.write_step(
            self.state,
            self.config.electronic.states,
            {"spawn_insertion": 1},
            self.classical_energy_references,
            self.quantum_energy_reference,
        )
        self._checkpoint()
        self._run_active_replay(reset_staging=False)

    def _run_active_replay(self, *, reset_staging: bool) -> None:
        window = self.active_replay
        if window is None:
            return
        if reset_staging:
            self._restore_spawn_snapshot(window.entry)
            self.writer.begin_replay(
                window.identifier,
                entry_step=self.state.step,
                frontier_step=window.frontier_step,
            )
            self.writer.reset_replay(window.identifier)
            self.writer.write_step(
                self.state,
                self.config.electronic.states,
                {"spawn_insertion": 1},
                self.classical_energy_references,
                self.quantum_energy_reference,
            )
        self._in_replay = True
        replay_started = walltime.perf_counter()
        try:
            self.propagate(stop_after_time=window.frontier_time)
        except BaseException:
            self._restore_spawn_snapshot(window.entry)
            self.writer.reset_replay(window.identifier)
            self.writer.write_step(
                self.state,
                self.config.electronic.states,
                {"spawn_insertion": 1},
                self.classical_energy_references,
                self.quantum_energy_reference,
            )
            self._checkpoint()
            raise
        finally:
            self._in_replay = False
            with self.metrics_lock:
                self.runtime_metrics["replay_seconds"] += walltime.perf_counter() - replay_started
        self.writer.commit_replay(window.identifier, self.state.step)
        self.active_replay = None
        if reset_staging and window.spawn_task_identifier not in self.queue.completed:
            self.queue.completed.add(window.spawn_task_identifier)
            self.state.events.append(
                {
                    "kind": "task",
                    "task": TaskKind.SPAWN.value,
                    "id": window.spawn_task_identifier,
                    "time": self.state.quantum_time,
                }
            )
        self._checkpoint()

        deferred, self.deferred_spawns = self.deferred_spawns, []
        for candidate in deferred:
            task = self.queue.add(
                TaskKind.SPAWN,
                candidate.time,
                f"spawn:{candidate.parent_index}:{candidate.target_state}:{candidate.time}",
            )
            self._execute(task, lambda current, item=candidate: self._spawn(item))

    def _checkpoint(self) -> None:
        checkpoint_started = walltime.perf_counter()
        references = {
            trajectory.previous_wavefunction.identifier
            for trajectory in self.state.trajectories
            if trajectory.previous_wavefunction is not None
        }
        references.update(value.identifier for value in self.centroid_previous.values())
        if self.active_spawn_snapshot is not None:
            references.update(
                trajectory.previous_wavefunction.identifier
                for trajectory in self.active_spawn_snapshot.state.trajectories
                if trajectory.previous_wavefunction is not None
            )
            references.update(self.active_spawn_snapshot.centroid_wavefunctions.values())
        if self.active_replay is not None:
            references.update(
                trajectory.previous_wavefunction.identifier
                for trajectory in self.active_replay.entry.state.trajectories
                if trajectory.previous_wavefunction is not None
            )
            references.update(self.active_replay.entry.centroid_wavefunctions.values())
        if self.active_step_snapshot is not None:
            references.update(
                trajectory.previous_wavefunction.identifier
                for trajectory in self.active_step_snapshot.state.trajectories
                if trajectory.previous_wavefunction is not None
            )
            references.update(self.active_step_snapshot.centroid_wavefunctions.values())
        if self.previous_step_start_snapshot is not None:
            references.update(
                trajectory.previous_wavefunction.identifier
                for trajectory in self.previous_step_start_snapshot.state.trajectories
                if trajectory.previous_wavefunction is not None
            )
            references.update(self.previous_step_start_snapshot.centroid_wavefunctions.values())
        self.continuity_references = {
            identifier: value
            for identifier, value in self.continuity_references.items()
            if identifier in references
        }
        set_references = getattr(self.provider, "set_checkpoint_references", None)
        if callable(set_references):
            set_references(frozenset(references))
        self.checkpoints.save(
            self.state,
            self.queue,
            self.rng,
            self.config,
            self.provider,
            runtime={
                "spawn_monitor": self.monitor.to_dict(),
                "centroid_wavefunctions": {
                    key: value.identifier for key, value in self.centroid_previous.items()
                },
                "centroid_nacs": {
                    key: _array_payload(value) for key, value in self.centroid_nac_previous.items()
                },
                "active_spawn_snapshot": (
                    self.active_spawn_snapshot.to_dict()
                    if self.active_spawn_snapshot is not None
                    else None
                ),
                "active_replay": (
                    self.active_replay.to_dict() if self.active_replay is not None else None
                ),
                "active_step_snapshot": (
                    self.active_step_snapshot.to_dict()
                    if self.active_step_snapshot is not None
                    else None
                ),
                "previous_step_start_snapshot": (
                    self.previous_step_start_snapshot.to_dict()
                    if self.previous_step_start_snapshot is not None
                    else None
                ),
                "last_quantum_diagnostics": copy.deepcopy(self.last_quantum_diagnostics),
                "classical_energy_references": self.classical_energy_references,
                "classical_energy_gate_active": self.classical_energy_gate_active,
                "quantum_energy_reference": self.quantum_energy_reference,
                "quantum_norm_reference": self.quantum_norm_reference,
                "quantum_energy_gate_active": self.quantum_energy_gate_active,
                "replay_suppressed": [
                    [key[0], key[1], frontier] for key, frontier in self.replay_suppressed.items()
                ],
                "forced_nuclear_time_steps": self.forced_nuclear_time_steps,
                "runtime_metrics": self.runtime_metrics,
            },
        )
        with self.metrics_lock:
            self.runtime_metrics["checkpoint_count"] += 1
            self.runtime_metrics["checkpoint_seconds"] += (
                walltime.perf_counter() - checkpoint_started
            )

    def _execute(self, task: Task, action) -> None:
        try:
            if not task.dependencies <= self.queue.completed:
                missing = sorted(task.dependencies - self.queue.completed)
                raise RuntimeError(f"task {task.identifier} has incomplete dependencies: {missing}")
            self.executor.execute(task, action)
            self.queue.complete(task)
            self.state.events.append(
                {
                    "kind": "task",
                    "task": task.kind.value,
                    "id": task.identifier,
                    "time": self.state.quantum_time,
                }
            )
            self._journal_task(task, "completed")
        except BaseException as exc:
            # Replay owns its queue transaction.  Its exception handler restores
            # the exact threshold-entry queue, so do not contaminate that queue
            # with provisional task failures.
            if self.active_replay is None:
                self.queue.fail(task, exc)
            self._journal_task(task, "failed", str(exc))
            self._checkpoint()
            raise

    def _journal_task(self, task: Task, status: str, error: str | None = None) -> None:
        record = {
            "id": task.identifier,
            "kind": task.kind.value,
            "scheduled_time": task.priority[0],
            "simulation_time": self.state.quantum_time,
            "status": status,
        }
        if error is not None:
            record["error"] = error
        with self.task_journal.open("a") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def _execute_trajectory_batch(self, tasks: list[Task], dt: float) -> None:
        """Propagate all TBFs as one transaction (one batched electronic call)."""
        try:
            for task in tasks:
                if not task.dependencies <= self.queue.completed:
                    missing = sorted(task.dependencies - self.queue.completed)
                    raise RuntimeError(
                        f"task {task.identifier} has incomplete dependencies: {missing}"
                    )
            self._propagate_trajectories(list(range(len(tasks))), dt)
        except BaseException as exc:
            # Replay owns its queue transaction; see _execute.
            for task in tasks:
                if self.active_replay is None:
                    self.queue.fail(task, exc)
                self._journal_task(task, "failed", str(exc))
            self._checkpoint()
            raise
        for task in tasks:
            self.queue.complete(task)
            self.state.events.append(
                {
                    "kind": "task",
                    "task": task.kind.value,
                    "id": task.identifier,
                    "time": self.state.quantum_time,
                }
            )
            self._journal_task(task, "completed")

    def _restore_state(self) -> SimulationState:
        metadata, arrays = self.checkpoints.load(self.provider)
        self.queue = TaskQueue.from_dict(metadata["queue"])
        self.rng.bit_generator.state = metadata["rng_state"]
        if metadata.get("runtime", {}).get("spawn_monitor"):
            self.monitor = SpawnMonitor.from_dict(metadata["runtime"]["spawn_monitor"])
        self.centroid_previous = {
            key: WavefunctionState(identifier)
            for key, identifier in metadata.get("runtime", {})
            .get("centroid_wavefunctions", {})
            .items()
        }
        self.centroid_nac_previous = {
            str(key): B.cplx(_array_from_payload(value))
            for key, value in metadata.get("runtime", {}).get("centroid_nacs", {}).items()
        }
        active_spawn = metadata.get("runtime", {}).get("active_spawn_snapshot")
        self.active_spawn_snapshot = (
            SpawnReplaySnapshot.from_dict(active_spawn) if active_spawn is not None else None
        )
        active_replay = metadata.get("runtime", {}).get("active_replay")
        self.active_replay = (
            ReplayWindow.from_dict(active_replay) if active_replay is not None else None
        )
        active_step = metadata.get("runtime", {}).get("active_step_snapshot")
        self.active_step_snapshot = (
            SpawnReplaySnapshot.from_dict(active_step) if active_step is not None else None
        )
        previous_step = metadata.get("runtime", {}).get("previous_step_start_snapshot")
        self.previous_step_start_snapshot = (
            SpawnReplaySnapshot.from_dict(previous_step) if previous_step is not None else None
        )
        self.last_quantum_diagnostics = dict(
            metadata.get("runtime", {}).get("last_quantum_diagnostics", {})
        )
        self.classical_energy_references = {
            str(key): float(value)
            for key, value in metadata.get("runtime", {})
            .get("classical_energy_references", {})
            .items()
        }
        self.classical_energy_gate_active = {
            str(key): bool(value)
            for key, value in metadata.get("runtime", {})
            .get("classical_energy_gate_active", {})
            .items()
        }
        quantum_reference = metadata.get("runtime", {}).get("quantum_energy_reference")
        self.quantum_energy_reference = (
            None if quantum_reference is None else float(quantum_reference)
        )
        norm_reference = metadata.get("runtime", {}).get("quantum_norm_reference")
        self.quantum_norm_reference = None if norm_reference is None else float(norm_reference)
        self.quantum_energy_gate_active = bool(
            metadata.get("runtime", {}).get("quantum_energy_gate_active", False)
        )
        self.replay_suppressed = {
            (str(parent), int(target)): float(frontier)
            for parent, target, frontier in metadata.get("runtime", {}).get("replay_suppressed", [])
        }
        self.forced_nuclear_time_steps = {
            str(key): float(value)
            for key, value in metadata.get("runtime", {})
            .get("forced_nuclear_time_steps", {})
            .items()
        }
        self.runtime_metrics.update(
            {
                str(key): float(value)
                for key, value in metadata.get("runtime", {}).get("runtime_metrics", {}).items()
            }
        )
        trajectories = []
        for index, item in enumerate(metadata["trajectories"]):
            trajectory = TrajectoryBasisFunction(
                positions=arrays[f"t{index}_positions"],
                momenta=arrays[f"t{index}_momenta"],
                widths=arrays[f"t{index}_widths"],
                masses=arrays[f"t{index}_masses"],
                state=item["state"],
                time=item["time"],
                label=item["label"],
                identifier=item["identifier"],
                parent_id=item["parent_id"],
                generation=item["generation"],
                phase=item["phase"],
                last_spawn_time=item["last_spawn_time"],
                spawn_count=item["spawn_count"],
                previous_wavefunction=WavefunctionState(item["wavefunction_id"])
                if item.get("wavefunction_id")
                else None,
            )
            if f"t{index}_energies" in arrays:
                trajectory.electronic = ElectronicStructureResult(
                    energies=arrays[f"t{index}_energies"],
                    gradients=arrays.get(f"t{index}_gradients"),
                    nacs=arrays.get(f"t{index}_nacs"),
                    state_overlaps=arrays.get(f"t{index}_state_overlaps"),
                    gradient_mask=arrays.get(f"t{index}_gradient_mask"),
                    nac_mask=arrays.get(f"t{index}_nac_mask"),
                )
            trajectories.append(trajectory)
        matrices = None
        if all(key in arrays for key in ("H", "S", "Sdot")):
            matrices = MatrixSet(arrays["S"], arrays["H"], arrays["Sdot"])
        return SimulationState(
            trajectories,
            arrays["amplitudes"],
            metadata["quantum_time"],
            metadata["step"],
            matrices,
            metadata.get("events", []),
        )

    def propagate(
        self,
        *,
        stop_after_step: int | None = None,
        stop_after_time: float | None = None,
    ) -> SimulationResult:
        if self.active_replay is not None and not self._in_replay:
            self._run_active_replay(reset_staging=True)
        elif self.active_step_snapshot is not None and not self._in_replay:
            self._restore_spawn_snapshot(self.active_step_snapshot)
            self.active_step_snapshot = None
        if not self.is_restart and self.state.step == 0:
            self._evaluate_trajectories(list(range(len(self.state.trajectories))))
            self._build_matrices()
            self._check_classical_energies()
            initial_quantum_energy = self._check_quantum_energy()
            self.last_quantum_diagnostics = {
                "quantum_energy_checked": initial_quantum_energy,
                "quantum_energy_reference": self.quantum_energy_reference,
                "quantum_energy_drift": 0.0,
            }
            self.writer.write_step(
                self.state,
                self.config.electronic.states,
                self.last_quantum_diagnostics,
                self.classical_energy_references,
                self.quantum_energy_reference,
            )
            self._checkpoint()
        target_time = self.config.dynamics.simulation_time
        if stop_after_time is not None:
            target_time = min(target_time, max(self.state.quantum_time, float(stop_after_time)))
        target_step = (
            None if stop_after_step is None else max(self.state.step, int(stop_after_step))
        )
        while self.state.quantum_time < target_time - 1.0e-12 and (
            target_step is None or self.state.step < target_step
        ):
            self.centroid_cache.clear()
            self._evaluate_missing_trajectories()

            start_time = self.state.quantum_time
            dt = self._nuclear_time_step(target_time)
            start_in_coupling = self._coupling_region_active()
            start_matrices = self.state.matrices or self._build_matrices(dt)
            removed = prune_by_overlap(self.state, self.config.spawning.overlap_threshold)
            if removed:
                self.state.events.append(
                    {
                        "kind": "prune",
                        "time": self.state.quantum_time,
                        "indices": removed,
                    }
                )
                start_matrices = self._build_matrices(dt)

            for candidate in self._observe_spawning():
                if self._in_replay:
                    self.deferred_spawns.append(candidate)
                    continue
                task = self.queue.add(
                    TaskKind.SPAWN,
                    candidate.time,
                    f"spawn:{candidate.parent_index}:{candidate.target_state}:{candidate.time}",
                )
                self._execute(task, lambda current, item=candidate: self._spawn(item))
                start_matrices = self._build_matrices(dt)

            self.active_step_snapshot = self._current_snapshot(
                (f"outer-step-{self.state.step}", -1)
            )
            start_phases = self._tbf_phases()
            if not self._in_replay:
                self._checkpoint()

            propagation_tasks = []
            for trajectory in list(self.state.trajectories):
                task = self.queue.add(
                    TaskKind.TRAJECTORY,
                    trajectory.time,
                    f"prop:{self.state.step}:{trajectory.identifier}",
                )
                propagation_tasks.append(task)
            try:
                self._execute_trajectory_batch(propagation_tasks, dt)
            except ElectronicStructureError as exc:
                # A finite-step energy/gradient consistency rejection may be
                # curvature or ambiguous same-root phase tracking. Retry the
                # entire interval transactionally on the same adiabatic branch.
                # Active-space and other electronic continuity failures remain
                # hard stops.
                if (
                    self._is_refinable_electronic_failure(exc)
                    and not getattr(exc, "refinement_exhausted", False)
                    and self._retry_nuclear_step(self.active_step_snapshot, dt, str(exc))
                ):
                    continue
                raise
            self.state.quantum_time += dt
            self.state.step += 1
            self.centroid_cache.clear()
            self._evaluate_missing_trajectories()
            coupling_dt = self.config.dynamics.coupling_time_step or self.config.dynamics.time_step
            if (
                dt > coupling_dt + 1.0e-15
                and not start_in_coupling
                and self._coupling_region_active()
                and self._retry_nuclear_step(self.active_step_snapshot, dt, "coupling_region_entry")
            ):
                continue
            try:
                end_matrices = self._build_matrices(dt)
            except ElectronicStructureError as exc:
                # Interstate centroid histories are independent electronic
                # paths.  A root-continuity rejection there must refine the
                # same complete nuclear interval as a rejected TBF endpoint.
                if self._is_refinable_electronic_failure(exc) and self._retry_nuclear_step(
                    self.active_step_snapshot, dt, str(exc)
                ):
                    continue
                raise
            # A classical-energy failure rejects the complete velocity-Verlet
            # interval.  Restore its exact start state and halve only the
            # nuclear step; no provisional matrices, tasks, RNG changes, or
            # electronic references survive the rejection.  At the configured
            # floor the original diagnostic is raised without loosening the
            # scientific tolerance.
            try:
                self._check_classical_energies()
            except RuntimeError as exc:
                if (
                    self.config.dynamics.adaptive_classical_timestep
                    and "classical energy violation" in str(exc)
                    and self._retry_nuclear_step(self.active_step_snapshot, dt, str(exc))
                ):
                    continue
                raise

            quantum = self.queue.add(
                TaskKind.QUANTUM,
                self.state.quantum_time,
                f"quantum:{self.state.step - 1}",
                dependencies=[task.identifier for task in propagation_tasks],
            )

            phases = None
            if start_phases is not None:
                end_phases = self._tbf_phases()
                phases = GaussianPhases(
                    start=start_phases[0],
                    end=end_phases[0],
                    start_rate=start_phases[1],
                    end_rate=end_phases[1],
                )

            try:
                self._execute(
                    quantum,
                    lambda _task, start=start_matrices, end=end_matrices, step=dt, ph=phases: (
                        self._propagate_amplitudes(start, end, step, ph)
                    ),
                )
            except RuntimeError as exc:
                # A quantum energy violation or a coefficient solve that does not
                # converge within the substep floor (a sharp coupling peak across
                # the interval) rejects the whole nuclear step.
                refinable = isinstance(exc, QuantumPropagationError) or (
                    "energy violation" in str(exc)
                )
                if refinable and self._retry_nuclear_step(self.active_step_snapshot, dt, str(exc)):
                    continue
                raise
            self.last_quantum_diagnostics.update(self.last_matrix_diagnostics)
            with self.metrics_lock:
                self.last_quantum_diagnostics.update(self.runtime_metrics)
            usage = resource.getrusage(resource.RUSAGE_SELF)
            self.last_quantum_diagnostics["peak_rss_bytes"] = float(usage.ru_maxrss)
            process_times = os.times()
            self.last_quantum_diagnostics["cpu_seconds"] = float(
                process_times.user
                + process_times.system
                + process_times.children_user
                + process_times.children_system
            )
            self.last_quantum_diagnostics["nuclear_time_step"] = dt
            if (
                self.state.step % self.config.output.every == 0
                or self.state.quantum_time >= self.config.dynamics.simulation_time - 1.0e-12
            ):
                output = self.queue.add(
                    TaskKind.OUTPUT,
                    self.state.quantum_time,
                    f"output:{self.state.step}",
                    dependencies=[quantum.identifier],
                )
                self._execute(
                    output,
                    lambda current: self.writer.write_step(
                        self.state,
                        self.config.electronic.states,
                        self.last_quantum_diagnostics,
                        self.classical_energy_references,
                        self.quantum_energy_reference,
                    ),
                )
            self._grow_nuclear_time_step(start_time)
            self.previous_step_start_snapshot = self.active_step_snapshot
            self.active_step_snapshot = None
            if not self._in_replay:
                self._checkpoint()
        if self.state.quantum_time < self.config.dynamics.simulation_time - 1.0e-12:
            self._checkpoint()
            return SimulationResult(
                self.run_directory,
                self.run_directory / "simulation.h5",
                self.checkpoints.current,
                self.state,
                tuple(self.state.events),
            )
        spawned_at_end = False
        for candidate in self.monitor.flush():
            before = len(self.state.trajectories)
            self._spawn(candidate)
            spawned_at_end |= len(self.state.trajectories) > before
        if spawned_at_end:
            self._evaluate_trajectories(list(range(len(self.state.trajectories))))
            self._build_matrices()
            self.writer.write_step(
                self.state,
                self.config.electronic.states,
                self.last_quantum_diagnostics,
                self.classical_energy_references,
                self.quantum_energy_reference,
            )
        self._checkpoint()
        return SimulationResult(
            self.run_directory,
            self.run_directory / "simulation.h5",
            self.checkpoints.current,
            self.state,
            tuple(self.state.events),
        )


def run(
    config: SimulationConfig,
    provider: ElectronicStructureProvider | None = None,
    *,
    restart: bool = False,
) -> SimulationResult:
    provider = provider or _provider_from_config(config)
    runner = SimulationRunner(config, provider, restart=restart)
    try:
        return runner.propagate()
    finally:
        runner.close()


def restart_from_checkpoint(
    checkpoint_directory: str | Path,
    provider: ElectronicStructureProvider | None = None,
    *,
    simulation_time: float | None = None,
    device: str | None = None,
) -> SimulationResult:
    """Resume from a checkpoint, optionally on a different ``device``.

    Checkpoints hold host arrays only, so a run saved on a GPU restarts on the
    CPU (or another GPU) and vice versa; results agree to floating-point roundoff.
    """
    checkpoint_directory = Path(checkpoint_directory).resolve()
    root = (
        checkpoint_directory.parent
        if checkpoint_directory.name in {"current", "previous"}
        else checkpoint_directory
    )
    current = restorable_checkpoint(root)
    if current is None:
        raise FileNotFoundError(f"no checkpoint at {root / 'current'}")
    metadata = json.loads((current / "checkpoint.json").read_text())
    config = config_from_dict(metadata["config"])
    if simulation_time is not None:
        endpoint = float(simulation_time)
        if not np.isfinite(endpoint) or endpoint < float(metadata["quantum_time"]):
            raise ValueError(
                "restart simulation_time must be finite and no earlier than "
                f"the checkpoint time {metadata['quantum_time']}"
            )
        config = config.with_changes(dynamics={"simulation_time": endpoint})
    config = config.with_changes(output={"run_directory": current.parent.parent})
    if device is not None:
        config = config.with_changes(dynamics={"device": str(device)})
    return run(config, provider, restart=True)
