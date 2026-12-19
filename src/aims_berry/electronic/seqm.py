"""Batched semiempirical excited states through PySEQM (CASCI or CVX-NDDO).

PySEQM is torch-native and evaluates many molecules in one call, so this provider
implements :meth:`SeqmProvider.evaluate_batch`: every request in a batch (TBFs or
centroids of the same molecule) is one entry of a single PySEQM calculation on the
simulation device.  Nothing leaves the device except scalar control decisions.

PySEQM keeps cross-call state (warm starts, NAC phase references, overlap
wavefunctions) per ``ElectronicStructure`` object for a *fixed* batch.  AIMS batches
change composition every call, so that state is disabled here and kept per
trajectory instead: each result carries a :class:`WavefunctionState` whose payload
holds that molecule's detached PySEQM wavefunction and SCF density.  The next request
of the same TBF (or centroid pair) passes it back as ``request.previous``; it seeds
the SCF and supplies ``<Psi_I(previous)|Psi_J(current)>`` for root-phase continuity.
A basis function without history (a spawned child, a new centroid pair) instead gets
``request.seed``, a relative's wavefunction: its state reference (active space, state
labels) and warm start are reused, but the driver's continuity checks do not compare against it.

Units: PySEQM works in eV and Angstrom; results are converted to Hartree and bohr.
"""

from __future__ import annotations

import dataclasses
import os
import time
import uuid
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any, NamedTuple

import torch

from .. import backend as B
from ..config import BOHR_PER_ANGSTROM
from .base import (
    BaseProvider,
    ElectronicProperties,
    ElectronicStructureError,
    ElectronicStructureRequest,
    ElectronicStructureResult,
    ProviderCapabilities,
    WavefunctionState,
    stored_payload,
)
from .memory import OUT_OF_MEMORY, MemoryPlanner

HARTREE_EV = 27.211386245988
_GRADIENT_TO_AU = 1.0 / (HARTREE_EV * BOHR_PER_ANGSTROM)  # eV/A -> Eh/bohr
_NAC_TO_AU = 1.0 / BOHR_PER_ANGSTROM  # 1/A -> 1/bohr
_STATE_FILE = "seqm_wavefunctions.pt"


def _imports():
    try:
        import seqm
        from seqm.ElectronicStructure import ElectronicStructure
        from seqm.Molecule import Molecule
        from seqm.seqm_functions.constants import Constants
        from seqm.tracking import build_state_reference
        from seqm.tracking.wavefunction_overlaps import state_overlaps, wavefunctions
    except ImportError as exc:  # pragma: no cover - exercised only without seqm
        raise ElectronicStructureError(
            "the seqm provider requires PySEQM (`pip install` it from its source tree)",
            retryable=False,
        ) from exc
    from seqm.excited.options import ALIASES

    if not set(BLOCKS.values()) <= set(ALIASES):  # pragma: no cover - an older PySEQM
        raise ElectronicStructureError(
            f"this PySEQM ({seqm.__file__}) does not know the excited-state blocks "
            f"{sorted(set(BLOCKS.values()) - set(ALIASES))}; update PySEQM",
            retryable=False,
        )
    return (
        seqm,
        ElectronicStructure,
        Molecule,
        Constants,
        state_overlaps,
        wavefunctions,
        build_state_reference,
    )


def _detach_tree(value: Any, device: torch.device | None = None) -> Any:
    if torch.is_tensor(value):
        value = value.detach()
        return value if device is None else value.to(device)
    if isinstance(value, dict):
        return {key: _detach_tree(item, device) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_detach_tree(item, device) for item in value)
    return value


class SeqmProvider(BaseProvider):
    """CASCI (small active space) or CVX-NDDO states from PySEQM, batched over requests.

    Parameters mirror PySEQM's ``seqm_parameters``: ``method`` (e.g. ``OM3``),
    ``excited_method`` (``casci`` or ``cvx``), and for CASCI ``active_mo_indices``
    (e.g. ``"homo:lumo"``) and ``mult_target``.  ``num_states`` counts the ground
    state.  Each result reports the overlaps of its energy-ordered roots with the same
    roots of the TBF's previous step (``ci_root_diagonal_overlaps``) and, as events with a
    ``continuity_hint``, changes that make the CVX surfaces jump; the dynamics driver runs the
    continuity checks (``continuity`` section).
    """

    capabilities = ProviderCapabilities(energies=True, gradients=True, nacs=True, hessian=True)

    def __init__(
        self,
        *,
        states: int,
        parameters: Mapping[str, Any] | None = None,
        interface: Mapping[str, Any] | None = None,
        charge: int = 0,
        memory_limit: Any = None,
    ) -> None:
        """``parameters``: PySEQM's ``seqm_parameters``, as for a standalone PySEQM run (``method``,
        ``scf_eps``, ``scf_converger``, ..., and one excited-state block, ``casci`` or
        ``cvx_ci``, which selects the method); the provider adds only what depends on the
        molecule (``elements``) or on this setup (``n_states`` from ``states``, PySEQM's parameter
        directory).  ``interface``: aims-berry's per-basis-function settings (`INTERFACE_KEYS`).
        ``memory_limit``: GPU memory one PySEQM call may use (``"40 GB"``, a fraction such as
        ``0.8``, or None for all device memory); larger batches are split (`MemoryPlanner`)."""
        self.num_states = int(states)
        self.charge = int(charge)
        self.options = dict(interface or {})
        unknown = sorted(set(self.options) - INTERFACE_KEYS)
        if unknown:
            raise ElectronicStructureError(
                f"seqm interface: unknown settings {unknown}; known: {sorted(INTERFACE_KEYS)}",
                retryable=False,
            )
        native, self.excited_method = _native_parameters(parameters, self.num_states)
        block = native[BLOCKS[self.excited_method]]
        self.mult_target = int(block.get("mult_target", 1))
        # Off by default: a density carried over from the previous step can keep the
        # SCF on a metastable branch that later vanishes, which shows up as a jump in
        # all state energies (observed for twisted ethylene).  The atomic guess makes
        # every evaluation path independent, which also keeps batching and
        # cross-device restarts reproducible.
        self.warm_start_density = bool(self.options.get("warm_start_density", False))
        # Per-TBF active-space and root tracking through PySEQM state references:
        # the active orbitals are the canonical MOs that best overlap this TBF's
        # previous active space, so near-degenerate orbital reordering cannot swap
        # the active space (and the surface) between steps.
        # FOMO-CASCI (Granucci): fractional, Gaussian-broadened (erfc) occupations of
        # the active orbitals in the SCF.  It removes the RHF branch switching of
        # strongly twisted double bonds, where (pi)^2 and (pi*)^2 closed shells cross
        # and plain RHF-CASCI surfaces jump.  ``fomo_kT`` is the width in eV.
        # (PySEQM: occ_mode 2 with occ_kT and smearing)
        self.fomo_kT = float(native["occ_kT"]) if int(native.get("occ_mode", 0)) == 2 else None
        if self.fomo_kT is not None and self.excited_method != "casci":
            raise ElectronicStructureError(
                "FOMO (occ_mode 2) applies to CASCI only", retryable=False
            )
        # PySEQM does not combine FOMO with active-space tracking (the index-based
        # smearing window and a tracked active space can drift apart).
        # Per-TBF PySEQM warm starts (the previous step's CVX reference and
        # amplitudes, or CASCI Davidson guesses).  On by default for CVX, whose
        # nonlinear reference optimization otherwise restarts from scratch.
        self.warm_start = bool(self.options.get("warm_start", self.excited_method == "cvx"))
        self.state_tracking = bool(self.options.get("state_tracking", self.fomo_kT is None))
        if self.state_tracking and self.fomo_kT is not None:
            raise ElectronicStructureError(
                "seqm state_tracking is not supported together with fomo_kT", retryable=False
            )
        # Active space of a basis function without history (initial TBFs, and children
        # or centroids without a seed).  ``none``: the static ``active_mo_indices``.
        # ``pi``: the MOs of strongest pi character at that geometry, as many occupied
        # and virtual ones as ``active_mo_indices`` holds (see active_space.py).  The
        # choice enters as a PySEQM state reference, so it needs state tracking; from
        # there on the tracking carries the space along the trajectory.
        self.active_space_selection = str(self.options.get("active_space_selection", "none"))
        self.active_space_selection = self.active_space_selection.lower()
        if self.active_space_selection not in {"none", "pi"}:
            raise ElectronicStructureError(
                "seqm active_space_selection must be 'none' or 'pi'", retryable=False
            )
        if self.active_space_selection != "none" and (
            self.excited_method != "casci" or not self.state_tracking
        ):
            raise ElectronicStructureError(
                "seqm active_space_selection needs CASCI with state_tracking (no fomo_kT)",
                retryable=False,
            )
        pi_atoms = self.options.get("active_space_pi_atoms", "auto")
        if isinstance(pi_atoms, str):
            if pi_atoms.lower() != "auto":
                raise ElectronicStructureError(
                    "seqm active_space_pi_atoms must be 'auto' or atom indices", retryable=False
                )
            self.pi_atoms = None
        else:
            values = pi_atoms if isinstance(pi_atoms, (tuple, list)) else (pi_atoms,)
            self.pi_atoms = tuple(int(atom) for atom in values)
        self.pi_ranking = str(self.options.get("active_space_pi_ranking", "weight")).lower()
        if self.pi_ranking not in {"weight", "frontier"}:
            raise ElectronicStructureError(
                "seqm active_space_pi_ranking must be 'weight' or 'frontier'", retryable=False
            )
        self.pi_min_weight = float(self.options.get("active_space_pi_min_weight", 0.5))
        # ``avas``: the active orbitals are not canonical MOs but the rotation of the
        # occupied and of the virtual block that best reproduces the tracked reference
        # space (PySEQM's AVAS-like matching, differentiable: forces include the motion
        # of the active/inactive boundary).  Canonical MOs rotate rapidly wherever an
        # active orbital is nearly degenerate with an inactive one, and a CASCI energy
        # is not invariant to that rotation, which makes canonical-MO surfaces stiff
        # and spiky there; the projected space follows the reference smoothly.
        self.active_space_rotation = str(self.options.get("active_space_rotation", "none"))
        self.active_space_rotation = self.active_space_rotation.lower()
        if self.active_space_rotation not in {"none", "avas"}:
            raise ElectronicStructureError(
                "seqm active_space_rotation must be 'none' or 'avas'", retryable=False
            )
        if self.active_space_rotation == "avas" and (
            self.excited_method != "casci" or not self.state_tracking
        ):
            raise ElectronicStructureError(
                "seqm active_space_rotation needs CASCI with state_tracking (no fomo_kT)",
                retryable=False,
            )
        # What the AVAS rotation matches.  ``tracked``: the previous step's active space (or the
        # pi selection of a basis function without history).  ``pi_axes``: the local p_pi axes
        # of ``active_space_pi_atoms`` at the current geometry, so the space depends on the
        # geometry alone (no drift along the path); only the CI roots are tracked.
        self.active_space_target = str(self.options.get("active_space_target", "tracked")).lower()
        if self.active_space_target not in {"tracked", "pi_axes"}:
            raise ElectronicStructureError(
                "seqm active_space_target must be 'tracked' or 'pi_axes'", retryable=False
            )
        if self.active_space_target == "pi_axes" and (
            self.active_space_rotation != "avas" or self.pi_atoms is None
        ):
            raise ElectronicStructureError(
                "seqm active_space_target pi_axes needs active_space_rotation avas and "
                "active_space_pi_atoms as atom indices",
                retryable=False,
            )
        # Soft energy window of the AVAS rotation (eV; PySEQM's avas_energy_width): keeps the
        # space near the Fermi level, where plain AVAS can pull in deep orbitals.
        window = self.options.get("active_space_window")
        self.active_space_window = None if window is None else float(window)
        if self.active_space_window is not None and (
            self.active_space_window <= 0.0 or self.active_space_rotation != "avas"
        ):
            raise ElectronicStructureError(
                "seqm active_space_window needs active_space_rotation avas and a positive "
                "width (eV)",
                retryable=False,
            )
        if self.active_space_rotation == "avas":
            from seqm.tracking import fragment_reference

            if not hasattr(fragment_reference, "transport_p_shells"):  # pragma: no cover
                raise ElectronicStructureError(
                    "seqm active_space_rotation avas: this PySEQM matches the tracked reference "
                    "without carrying it to the current geometry, which is not rotationally "
                    "invariant and keeps the molecule from twisting; update PySEQM",
                    retryable=False,
                )
        self._selection_engines: dict[tuple[int, ...], tuple[dict[str, Any], Any]] = {}
        self._hessians: dict[bytes, torch.Tensor] = {}  # S0 Hessians by molecule and geometry
        seqm, ElectronicStructure, *_ = _imports()
        parameters = native
        parameters["elements"] = [0]  # completed per species set in _engine
        parameters.setdefault("learned", [])
        parameters.setdefault(
            "parameter_file_dir", os.path.join(os.path.dirname(seqm.__file__), "params", "")
        )
        self._base_parameters = parameters
        self._ElectronicStructure = ElectronicStructure
        self._engines: dict[tuple[int, ...], tuple[dict[str, Any], Any]] = {}
        self._constants: dict[str, Any] = {}
        self._states: dict[str, dict[str, Any]] = {}
        self._checkpoint_references: frozenset[str] | None = None
        self.engine_calls = 0  # PySEQM compute calls (diagnostics)
        self.memory = MemoryPlanner(memory_limit)

    # ------------------------------------------------------------------ state

    def set_checkpoint_references(self, identifiers: frozenset[str]) -> None:
        """Retain only wavefunctions needed by live TBFs, centroids, or replay snapshots."""
        self._checkpoint_references = frozenset(identifiers)
        self._states = {
            key: value for key, value in self._states.items() if key in self._checkpoint_references
        }

    def adopt_wavefunction(self, wavefunction: WavefunctionState | None) -> None:
        if wavefunction is not None and isinstance(wavefunction.payload, dict):
            self._states[wavefunction.identifier] = wavefunction.payload

    def _previous_payload(self, previous: WavefunctionState | None) -> dict[str, Any] | None:
        return stored_payload(self._states, previous, "seqm")

    def dump_state(self, directory: Path) -> dict[str, Any]:
        states = self._states
        if self._checkpoint_references is not None:
            states = {k: v for k, v in states.items() if k in self._checkpoint_references}
        torch.save(_detach_tree(states, torch.device("cpu")), directory / _STATE_FILE)
        return {"wavefunctions": _STATE_FILE, "count": len(states)}

    def load_state(self, directory: Path, metadata: dict[str, Any]) -> None:
        self._states.clear()
        name = metadata.get("wavefunctions")
        if not name:
            return
        loaded = torch.load(directory / name, map_location="cpu", weights_only=True)
        self._states.update(loaded)

    # --------------------------------------------------------------- engines

    def _engine(self, atomic_numbers: tuple[int, ...]):
        key = tuple(sorted(set(atomic_numbers)))
        if key not in self._engines:
            parameters = _detach_tree(self._base_parameters)
            parameters["elements"] = [0, *key]
            self._engines[key] = (parameters, self._ElectronicStructure(parameters))
        return self._engines[key]

    def _constants_on(self, device: torch.device):
        if str(device) not in self._constants:
            _seqm, _es, _molecule, Constants, *_ = _imports()
            self._constants[str(device)] = Constants().to(device)
        return self._constants[str(device)]

    def seqm_parameters(
        self, atomic_numbers, around: ElectronicStructureResult | None = None
    ) -> dict[str, Any]:
        """Copy of the PySEQM ``seqm_parameters`` this provider runs for a molecule.

        For preparatory PySEQM calculations (geometry optimization, Hessian) on the
        same electronic-structure surface as the dynamics.  With ``around`` (a CASCI
        result of this provider) the parameters also pin that result's active space
        as a fixed PySEQM state reference, with this provider's ``active_space_rotation``,
        so PySEQM reproduces the surface a TBF tracking from that result would see.
        """
        parameters = _detach_tree(self._base_parameters)
        parameters["elements"] = [0, *sorted({int(z) for z in atomic_numbers})]
        if self.active_space_target == "pi_axes":
            parameters[BLOCKS["casci"]]["state_reference"] = [
                self._pi_axes_reference(tuple(int(z) for z in atomic_numbers))
            ]
            return parameters
        if around is not None:
            payload = self._previous_payload(around.wavefunction) or {}
            reference = payload.get("state_reference")
            if not reference:
                raise ElectronicStructureError(
                    "seqm_parameters(around=...) needs a state-tracked CASCI result",
                    retryable=False,
                )
            pinned = {
                "C_active": reference["C_active"].detach().clone(),
                "n_active_occupied": int(reference["n_active_occupied"]),
            }
            if self.active_space_rotation == "avas":
                pinned.update(self._avas_flags())
            parameters[BLOCKS["casci"]]["state_reference"] = [pinned]
        return parameters

    def _selection_engine(self, atomic_numbers: tuple[int, ...]):
        """SCF-only engine with the same reference settings as the CASCI engine."""
        key = tuple(sorted(set(atomic_numbers)))
        if key not in self._selection_engines:
            parameters = _detach_tree(
                {k: v for k, v in self._base_parameters.items() if k not in BLOCKS.values()}
            )
            parameters.update(elements=[0, *key], scf_backward=0, eig=True)
            self._selection_engines[key] = (parameters, self._ElectronicStructure(parameters))
        return self._selection_engines[key]

    def _avas_flags(self) -> dict[str, Any]:
        flags: dict[str, Any] = {"active_space_rotation": True, "avas_response": True}
        if self.active_space_window is not None:
            flags["avas_energy_width"] = self.active_space_window
        return flags

    def _pi_axes_reference(self, numbers: tuple[int, ...]) -> dict[str, Any]:
        """The ``pi_axes`` target: the local p_pi axes of the pi atoms, evaluated by PySEQM at
        each geometry (atoms in PySEQM's order, descending atomic number)."""
        from seqm.cas import parse_active_indices
        from seqm.tracking import p_pi_reference

        order = sorted(range(len(numbers)), key=lambda atom: (-numbers[atom], atom))
        position = {atom: slot for slot, atom in enumerate(order)}
        atoms = sorted(position[atom] for atom in self.pi_atoms)
        tore = self._constants_on(torch.device("cpu")).tore
        nocc = int(sum(float(tore[z]) for z in numbers) - self.charge) // 2
        sizes = parse_active_indices(self._base_parameters[BLOCKS["casci"]], torch.tensor([nocc]))
        n_occupied = int((sizes < nocc).sum())
        everything = range(len(numbers))
        return {
            "C_active": lambda m: p_pi_reference(
                m.species[0], m.coordinates[0], atoms=atoms, fragment=everything
            ),
            "reference_space": True,
            "n_active_orbitals": int(sizes.shape[-1]),
            "n_active_occupied": n_occupied,
            **self._avas_flags(),
        }

    def _pi_selection(
        self,
        numbers: tuple[int, ...],
        order: list[int],
        coordinates: torch.Tensor,
        species: torch.Tensor,
        members: list[int],
    ) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        """Pi active space of each member at its own geometry, as a PySEQM seed reference.

        The SCF is the same reference (method, settings, atomic guess) the CASCI call
        runs, so its canonical MOs are the CASCI call's and the seed matches exactly.
        The reference holds only ``C_active``: it drives the active-space matching and
        leaves the state order to the CI energies.  It is a set of canonical MOs, or,
        with ``active_space_rotation avas`` and the ``weight`` ranking, the block
        rotations of largest pi population.
        """
        from seqm.cas import parse_active_indices

        from .active_space import (
            avas_pi_orbitals,
            bonded_neighbours,
            default_pi_atoms,
            pi_axes,
            pi_target_orbitals,
            pi_weights,
            select_pi_space,
        )

        _seqm, _es, Molecule, *_ = _imports()
        parameters, engine = self._selection_engine(numbers)
        batch = Molecule(
            self._constants_on(coordinates.device),
            parameters,
            coordinates[members].clone(),
            species[members],
            charges=self.charge,
            mult=1,
        )
        with torch.no_grad():
            result = engine.compute(batch, forces=False)
        if result.not_converged is not None and bool(torch.any(result.not_converged)):
            raise ElectronicStructureError(
                "seqm SCF for the pi active-space selection did not converge", retryable=False
            )
        mo_coefficients = result.mo_coeff.detach()
        sizes = parse_active_indices(self._base_parameters[BLOCKS["casci"]], batch.nocc)
        sorted_numbers = [numbers[atom] for atom in order]
        position = {atom: slot for slot, atom in enumerate(order)}
        outputs = []
        for k in range(len(members)):
            xyz = coordinates[members[k]].detach().cpu().numpy()  # Angstrom, sorted atoms
            neighbours = bonded_neighbours(sorted_numbers, xyz)
            if self.pi_atoms is None:
                pi_sorted = default_pi_atoms(sorted_numbers, neighbours)
            else:
                pi_sorted = [position[atom] for atom in self.pi_atoms]
            if not pi_sorted:
                raise ElectronicStructureError(
                    "seqm pi active-space selection found no pi atoms", retryable=False
                )
            C = mo_coefficients[k]
            axes = pi_axes(xyz, neighbours, pi_sorted)
            nocc = int(batch.nocc[k])
            n_occupied = int((sizes[k] < nocc).sum())
            n_virtual = int(sizes.shape[-1]) - n_occupied
            if self.active_space_rotation == "avas" and self.pi_ranking == "weight":
                # The tracked space may be any rotation within the blocks, so seed it
                # with the rotations of largest pi population (AVAS proper) rather
                # than with the best canonical MOs.
                orbitals, populations = avas_pi_orbitals(
                    C.cpu().numpy(),
                    nocc,
                    pi_target_orbitals(sorted_numbers, axes, pi_sorted),
                    n_occupied,
                    n_virtual,
                )
                reference = {
                    "C_active": torch.as_tensor(orbitals, dtype=C.dtype, device=C.device),
                    "n_active_occupied": n_occupied,
                }
                selection = {
                    "rule": "pi/avas",
                    "pi_weights": [round(float(value), 4) for value in populations],
                    "pi_atoms": sorted(order[slot] for slot in pi_sorted),
                }
                outputs.append((reference, selection))
                continue
            weights = pi_weights(C.cpu().numpy(), sorted_numbers, axes, pi_sorted)
            try:
                active = select_pi_space(
                    weights,
                    nocc,
                    n_occupied,
                    n_virtual,
                    ranking=self.pi_ranking,
                    min_weight=self.pi_min_weight,
                )
            except ValueError as exc:
                raise ElectronicStructureError(
                    f"seqm pi active-space selection: {exc}", retryable=False
                ) from exc
            reference = {"C_active": C[:, active].clone(), "n_active_occupied": n_occupied}
            selection = {
                "rule": f"pi/{self.pi_ranking}",
                "selected_mo_indices": active,
                "pi_weights": [round(float(weights[i]), 4) for i in active],
                "pi_atoms": sorted(order[slot] for slot in pi_sorted),
            }
            outputs.append((reference, selection))
        return outputs

    # ------------------------------------------------------------- evaluation

    def evaluate(self, request: ElectronicStructureRequest) -> ElectronicStructureResult:
        return self.evaluate_batch([request])[0]

    def evaluate_batch(
        self,
        requests: list[ElectronicStructureRequest],
        *,
        return_exceptions: bool = False,
    ) -> list[ElectronicStructureResult | ElectronicStructureError]:
        """Evaluate requests in as few PySEQM calls as possible.

        Requests are grouped by molecule (atom sequence), device, and (for warm-started
        methods) by whether they carry a warm start; each group is one batched
        calculation.  TBF requests (with gradients) and centroid requests (without) of
        the same molecule share one call: it computes the gradients of the union of
        requested states, and every molecule reports only its own requested gradients.
        PySEQM's fixed cost per call (~1 s on a GPU) dominates the extra backward work.
        With
        ``return_exceptions`` a molecule's failure is returned in its slot instead of
        aborting the whole batch.  Hessian requests are evaluated one by one (see `_hessian`).
        """
        outputs: list[Any] = [None] * len(requests)
        for index, request in enumerate(requests):
            if ElectronicProperties.HESSIAN in request.properties:
                try:
                    outputs[index] = self._with_hessian(request)
                except ElectronicStructureError as error:
                    if not return_exceptions:
                        raise
                    outputs[index] = error
        groups: dict[tuple[Any, ...], list[int]] = {}
        for index, request in enumerate(requests):
            if outputs[index] is not None:
                continue
            self.capabilities.require(request.properties)
            if len(request.states) > self.num_states or tuple(request.states) != tuple(
                range(len(request.states))
            ):
                raise ElectronicStructureError(
                    f"seqm provides states 0..{self.num_states - 1}; got {request.states}",
                    retryable=False,
                )
            # Members with and without warm-start data are separate calls: PySEQM takes
            # one warm start for the whole batch, and borrowing another molecule's would
            # make results depend on the batch composition.
            warm = self.warm_start and self._warm_payload(request) is not None
            key = (
                tuple(request.atomic_numbers.tolist()),
                str(request.device),
                warm,
            )
            groups.setdefault(key, []).append(index)
        for (numbers, _device, warm), members in groups.items():
            group = [requests[index] for index in members]
            for index, value in zip(members, self._evaluate_within_memory(numbers, warm, group)):
                if isinstance(value, ElectronicStructureError) and not return_exceptions:
                    raise value
                outputs[index] = value
        return outputs

    def _with_hessian(self, request: ElectronicStructureRequest) -> ElectronicStructureResult:
        """A regular evaluation of `request` plus the Hessian of the ground state at its geometry.

        PySEQM's autodiff second derivatives (orbital response included, `scf_backward`; CVX switches
        to its implicit 'autograd' states), on this provider's surface: for a tracked CASCI the active
        space of the regular evaluation is pinned (`seqm_parameters(around=...)`), with AVAS if
        configured.  Hessians are cached per molecule and geometry, so ensemble members starting from
        the same reference share one calculation.
        """
        if request.active_state != 0:
            raise ElectronicStructureError(
                "seqm provides the Hessian of the ground state only", retryable=False
            )
        _seqm, ElectronicStructure, Molecule, *_ = _imports()
        plain = dataclasses.replace(
            request, properties=request.properties - {ElectronicProperties.HESSIAN}
        )
        result = self.evaluate_batch([plain])[0]
        numbers = request.atomic_numbers.tolist()
        key = bytes(str(numbers), "ascii") + B.to_numpy(request.geometry).round(10).tobytes()
        if key not in self._hessians:
            pin = self.excited_method == "casci" and self.state_tracking
            parameters = self.seqm_parameters(numbers, around=result if pin else None)
            parameters["hessian"] = True
            device = request.device
            order = sorted(range(len(numbers)), key=lambda atom: (-numbers[atom], atom))
            order_t = torch.tensor(order, dtype=B.INDEX, device=device)
            molecule = Molecule(
                self._constants_on(device),
                parameters,
                (request.geometry.index_select(0, order_t) / BOHR_PER_ANGSTROM)[None].clone(),
                torch.tensor([numbers[atom] for atom in order], device=device)[None],
                charges=self.charge,
                mult=self.mult_target if self.excited_method == "casci" else 1,
            )
            computed = ElectronicStructure(parameters).compute(molecule, hessian=True)
            if computed.not_converged is not None and bool(torch.any(computed.not_converged)):
                raise ElectronicStructureError(
                    "seqm: the Hessian calculation did not converge", retryable=False
                )
            sorted_hessian = computed.hessian[0].detach()  # eV/A^2, PySEQM atom order
            cartesian = (3 * order_t[:, None] + torch.arange(3, device=device)).reshape(-1)
            hessian = torch.empty_like(sorted_hessian)
            hessian[cartesian[:, None], cartesian[None, :]] = sorted_hessian
            hessian = hessian / (HARTREE_EV * BOHR_PER_ANGSTROM**2)
            self._hessians[key] = 0.5 * (hessian + hessian.T)
        result.hessian = self._hessians[key].to(device=request.device, dtype=B.REAL)
        return result.validate(request)

    def _evaluate_within_memory(
        self, numbers: tuple[int, ...], warm: bool, requests: list[ElectronicStructureRequest]
    ) -> list[ElectronicStructureResult | ElectronicStructureError]:
        """`_evaluate_molecules` in consecutive PySEQM calls that fit ``memory_limit``.

        The planner sizes each call from the peak memory of earlier calls of the same kind
        (molecule, warm start, gradients, couplings); a call that runs out of memory anyway is
        retried in halves.  On the CPU the group stays one call."""
        device = requests[0].device
        key = _MemoryKey(
            numbers,
            warm,
            any(ElectronicProperties.GRADIENTS in request.properties for request in requests),
            any(ElectronicProperties.NACS in request.properties for request in requests),
        )
        outputs: list[ElectronicStructureResult | ElectronicStructureError] = []
        start = 0
        while start < len(requests):
            chunk = requests[
                start : start + self.memory.next_chunk(key, device, len(requests) - start)
            ]
            failed = None
            try:
                with self.memory.measure(key, device, len(chunk)):
                    values = self._evaluate_molecules(numbers, chunk)
            except OUT_OF_MEMORY:
                failed = len(chunk)
            if failed is None:
                outputs.extend(values)
                start += len(chunk)
                continue
            # Handled outside the except block, so the traceback's tensors are freed first.
            if failed == 1:
                raise ElectronicStructureError(
                    f"seqm: one molecule ({key.label}) does not fit in the GPU memory "
                    f"({self.memory.limit}, {self.memory.budget(device) / 1e9:.3g} GB free)",
                    retryable=False,
                )
            self.memory.record_out_of_memory(key, device, failed)
        return outputs

    def _evaluate_molecules(
        self, numbers: tuple[int, ...], requests: list[ElectronicStructureRequest]
    ) -> list[ElectronicStructureResult | ElectronicStructureError]:
        _seqm, _es, Molecule, _constants, state_overlaps, wavefunctions, build_reference = (
            _imports()
        )
        started = time.perf_counter()
        device = requests[0].device
        parameters, engine = self._engine(numbers)
        count = len(requests)
        nstate = len(requests[0].states)
        natom = len(numbers)

        # seqm requires atoms in descending atomic number within each molecule.
        z = torch.tensor(numbers, dtype=B.INDEX)
        order = sorted(range(natom), key=lambda atom: (-numbers[atom], atom))
        order_t = torch.tensor(order, dtype=B.INDEX, device=device)
        species = z[order].to(device).repeat(count, 1)
        coordinates = (
            torch.stack([request.geometry.index_select(0, order_t) for request in requests])
            / BOHR_PER_ANGSTROM
        )

        gradient_states = sorted(
            {
                int(state)
                for request in requests
                if ElectronicProperties.GRADIENTS in request.properties
                for state in (request.gradient_states or request.states)
            }
        )
        # All pairs of the (small) manifold are evaluated whenever any coupling is
        # requested: state tracking may relabel requested pairs, and the extra
        # pairs reuse the same CI solution.
        wants_nacs = any(ElectronicProperties.NACS in request.properties for request in requests)
        nac_pairs = (
            [(bra, ket) for bra in range(nstate) for ket in range(bra + 1, nstate)]
            if wants_nacs
            else []
        )

        # Stored states may live on another device (restart, electronic_device).
        previous = [
            None if payload is None else _detach_tree(payload, device)
            for payload in (self._previous_payload(request.previous) for request in requests)
        ]
        density_guess = None
        if self.warm_start_density:
            available = [p["density"] for p in previous if p is not None and "density" in p]
            if available:
                # PySEQM takes one guess tensor for the whole batch; members without
                # a density of their own borrow another molecule's.  This makes the SCF
                # start (not the converged answer) batch dependent, one reason the
                # option is off by default.
                filler = available[0]
                density_guess = torch.stack(
                    [
                        (p["density"] if p is not None and "density" in p else filler).to(device)
                        for p in previous
                    ]
                )

        references = None
        sources: list[str] = ["static"] * count
        selections: list[dict[str, Any] | None] = [None] * count
        if self.state_tracking:
            # Always passed (False = untracked molecule): PySEQM keeps per-call options
            # on the engine, so omitting it would reuse the previous call's references.
            references = []
            for slot, (payload, request) in enumerate(zip(previous, requests)):
                reference = _payload_reference(payload)
                if reference is not None:
                    references.append(reference)
                    sources[slot] = "previous"
                    continue
                # No history of its own: start from a relative's tracked space
                # (spawn parent, or a TBF of a new centroid pair) when there is one.
                seed = (
                    None if request.previous is not None else self._previous_payload(request.seed)
                )
                reference = _payload_reference(seed)
                if reference is not None:
                    references.append(_detach_tree(reference, device))
                    sources[slot] = "seed"
                else:
                    references.append(False)
            if self.active_space_target == "pi_axes":
                # The target replaces the stored active space; the CI part stays for the root
                # tracking, with the orbitals its vectors refer to.
                target = self._pi_axes_reference(numbers)
                for slot, value in enumerate(references):
                    if value is False:
                        references[slot] = target
                        sources[slot] = "pi_axes"
                    else:
                        references[slot] = {
                            **value,
                            "C_active_ci": value.get("C_active_ci", value["C_active"]),
                            **target,
                        }
            elif self.active_space_selection == "pi":
                unseeded = [slot for slot, value in enumerate(references) if value is False]
                if unseeded:
                    for slot, (reference, selection) in zip(
                        unseeded,
                        self._pi_selection(numbers, order, coordinates, species, unseeded),
                    ):
                        references[slot] = reference
                        selections[slot] = selection
                        sources[slot] = "pi_selection"
            if self.active_space_rotation == "avas":
                # Tracked members match their reference space by block rotation
                # (stored references are left untouched).
                references = [
                    value if value is False else {**value, **self._avas_flags()}
                    for value in references
                ]
            if self.excited_method == "cvx" and not all(references):
                references = False  # CVX tracks all members or none (and this clears it)
        warm_start = (
            self._stack_warm_start(
                [_detach_tree(self._warm_payload(request), device) for request in requests]
            )
            if self.warm_start
            else None
        )
        result, seqm_batch = self._compute(
            Molecule,
            engine,
            parameters,
            coordinates,
            species,
            gradient_states,
            nac_pairs,
            density_guess,
            references,
            warm_start,
        )
        not_converged = (
            torch.zeros(count, dtype=torch.bool, device=device)
            if result.not_converged is None
            else result.not_converged.to(device).reshape(-1).bool()
        )
        if density_guess is not None and bool(torch.any(not_converged)):
            # Retry the whole group from the atomic guess; a stale density from a
            # distant geometry is the usual cause of SCF failure.
            result, seqm_batch = self._compute(
                Molecule,
                engine,
                parameters,
                coordinates,
                species,
                gradient_states,
                nac_pairs,
                None,
                references,
                warm_start,
            )
            not_converged = (
                torch.zeros(count, dtype=torch.bool, device=device)
                if result.not_converged is None
                else result.not_converged.to(device).reshape(-1).bool()
            )
        call_seconds = time.perf_counter() - started

        exc = result.exc_data
        # Which part did not converge: PySEQM's flag is the SCF's OR an unconverged required CI root.
        convergence = {key: (result.results or {}).get(key) for key in _CONVERGENCE_KEYS}
        energies_ev = exc["total_energy"][:, :nstate].detach()
        energies = energies_ev / HARTREE_EV
        inverse = torch.empty_like(order_t)
        inverse[order_t] = torch.arange(natom, device=device)

        gradients = None
        if gradient_states:
            forces = result.forces.detach()
            if forces.dim() == 3:
                forces = forces[:, None]
            gradients = torch.full(
                (count, nstate, natom, 3), float("nan"), dtype=B.REAL, device=device
            )
            gradients[:, gradient_states] = -forces[:, :, inverse] * _GRADIENT_TO_AU

        nacs = None
        nac_mask = None
        if nac_pairs:
            nacs = torch.zeros((count, nstate, nstate, natom, 3), dtype=B.COMPLEX, device=device)
            nac_mask = torch.zeros((count, nstate, nstate), dtype=torch.bool, device=device)
            vectors = exc["nac_vectors"].detach()[:, :, inverse] * _NAC_TO_AU
            effective = exc.get("nac_pairs")
            pair_index = (
                effective.tolist()
                if torch.is_tensor(effective)
                else [[list(pair) for pair in nac_pairs]] * count
            )
            for molecule in range(count):
                for slot, (bra, ket) in enumerate(pair_index[molecule]):
                    if bra < 0 or ket < 0:
                        continue
                    vector = vectors[molecule, slot].to(B.COMPLEX)
                    nacs[molecule, bra, ket] = vector
                    nacs[molecule, ket, bra] = -vector
                    nac_mask[molecule, bra, ket] = nac_mask[molecule, ket, bra] = True

        current_wavefunctions = wavefunctions(
            exc, result.mo_coeff, seqm_batch.nocc, exc.get("nac_phase_signs")
        )
        densities = exc.get("hf_dm", result.dm)
        multiplicities = exc.get("multiplicities")
        new_warm = [None] * count
        if self.warm_start:
            from seqm.ElectronicStructure import WARM_START_KEYS

            for molecule in range(count):
                new_warm[molecule] = {
                    key: (value[molecule].detach() if torch.is_tensor(value) else value)
                    for key, value in exc.items()
                    if key in WARM_START_KEYS
                }
        new_references = [None] * count
        if self.state_tracking:
            built = build_reference(result.mo_coeff, exc, seqm_batch)
            new_references = [_detach_tree(built[molecule]) for molecule in range(count)]
        state_order = exc.get("state_order")
        state_order_host = None if state_order is None else state_order[:, :nstate].tolist()
        used_active = exc.get("active_mo_indices")
        used_active_host = (
            torch.atleast_2d(used_active).tolist() if torch.is_tensor(used_active) else None
        )
        active_space = [
            {
                "source": sources[molecule],
                "active_mo_indices": (
                    None if used_active_host is None else used_active_host[molecule]
                ),
                **({} if selections[molecule] is None else {"selection": selections[molecule]}),
            }
            for molecule in range(count)
        ]

        # Host copies of everything that drives per-molecule control flow, in one sync.
        energies_host = energies.tolist()
        multiplicity_host = None if multiplicities is None else multiplicities[:, :nstate].tolist()
        converged_host = (~not_converged).tolist()

        outputs: list[ElectronicStructureResult | ElectronicStructureError] = []
        for molecule, request in enumerate(requests):
            try:
                outputs.append(
                    self._molecule_result(
                        request,
                        molecule,
                        previous[molecule],
                        energies[molecule],
                        energies_host[molecule],
                        None if gradients is None else gradients[molecule],
                        gradient_states,
                        nacs,
                        nac_mask,
                        current_wavefunctions[molecule],
                        None if densities is None else densities[molecule],
                        None if multiplicity_host is None else multiplicity_host[molecule],
                        converged_host[molecule],
                        exc,
                        state_overlaps,
                        {"call_seconds": call_seconds, "batch_size": count},
                        new_references[molecule],
                        new_warm[molecule],
                        None if state_order_host is None else state_order_host[molecule],
                        active_space[molecule],
                        warm_start is not None,
                        convergence,
                    )
                )
            except ElectronicStructureError as molecule_error:
                outputs.append(molecule_error)
        return outputs

    def _convergence_failure(
        self,
        exc_data: dict[str, Any],
        molecule: int,
        warm_started: bool = False,
        convergence: dict[str, Any] | None = None,
    ) -> str:
        """What did not converge for `molecule`.  CVX runs no SCF (C0 comes from the guess Fock
        matrix): its flag covers the CVX-HF reference optimization and the final CVX states.
        For CASCI the flag is the SCF's or that of a required CI root (`convergence`: PySEQM's
        ``scf_not_converged`` and ``ci_*`` results)."""
        if self.excited_method == "casci":
            return self._casci_convergence_failure(convergence or {}, molecule)
        if self.excited_method != "cvx":
            return "seqm SCF did not converge"
        reasons = []
        reference = exc_data.get("converged")
        if reference is not None and not bool(reference[molecule]):
            start = "the previous step's solution" if warm_started else "scratch (no warm start)"
            iterations = exc_data.get("iterations")
            done = "" if iterations is None else f" in {int(iterations[molecule])} iterations"
            reasons.append(
                "the CVX-HF reference (projected orbital optimization) did not converge"
                f"{done}, started from {start}"
            )
        states = exc_data.get("states_not_converged")
        if states is not None and bool(states[molecule].any()):
            failed = torch.nonzero(states[molecule]).flatten().tolist()
            reasons.append(f"CVX states {failed} did not converge (final diagonalization)")
        gap = exc_data.get("initial_orbital_gap")
        if gap is not None:
            value = float(gap[molecule])
            limit = float(self._base_parameters[BLOCKS["cvx"]].get("c0_gap_warning", 0.2))
            reasons.append(
                f"guess-Fock HOMO-LUMO gap {value:.3f} eV"
                + (
                    f" (below {limit:g} eV: C0, and the CVX result, ill-conditioned)"
                    if value < limit
                    else ""
                )
            )
        return "seqm CVX did not converge: " + ("; ".join(reasons) or "no failure flag reported")

    def _casci_convergence_failure(self, convergence: dict[str, Any], molecule: int) -> str:
        """The SCF, or which required CASCI roots, did not converge (with their residuals)."""
        scf = convergence.get("scf_not_converged")
        if scf is None:  # a PySEQM without the separate flags
            return "seqm SCF or CASCI did not converge"
        if bool(torch.as_tensor(scf).reshape(-1)[molecule]):
            return "seqm SCF did not converge"
        flags = convergence.get("ci_not_converged")
        if flags is None:
            return "seqm CASCI did not converge (the SCF converged)"
        failed = torch.as_tensor(flags)[molecule].bool().cpu()
        required = convergence.get("ci_required_roots")
        if required is not None:
            failed &= torch.as_tensor(required).bool().cpu()
        roots = torch.nonzero(failed).flatten().tolist()
        detail = ""
        residuals = convergence.get("ci_residuals")
        if residuals is not None and roots:
            row = torch.as_tensor(residuals)[molecule].cpu()
            values = ", ".join(f"{float(row[root]):.1e}" for root in roots)
            tol = float(self._base_parameters[BLOCKS["casci"]].get("davidson_tol", 1.0e-9))
            detail = f" (squared residuals {values}, davidson_tol {tol:g})"
        return (
            f"seqm CASCI roots {roots} (energy order) did not converge{detail}; the SCF converged"
        )

    def _warm_payload(self, request: ElectronicStructureRequest) -> dict[str, Any] | None:
        """The PySEQM warm start of a request: that of its own previous step or, for a basis
        function without history, that of its seed (spawn parent, or a TBF of a new centroid
        pair), so that it starts from its relative's solution (for CVX: its kappa, followed
        Hessian modes r and C0) instead of from scratch."""
        source = request.previous if request.previous is not None else request.seed
        payload = self._previous_payload(source)
        return None if payload is None else payload.get("warm_start")

    @staticmethod
    def _stack_warm_start(warm: list[dict[str, Any] | None]) -> dict[str, Any] | None:
        """One PySEQM warm start for a batch whose members all carry one."""
        if not warm or any(w is None for w in warm):
            return None
        stacked: dict[str, Any] = {}
        for key, value in warm[0].items():
            if torch.is_tensor(value):
                values = [w.get(key) for w in warm]
                if any(v is None or v.shape != value.shape for v in values):
                    return None
                stacked[key] = torch.stack(values)
            else:
                stacked[key] = value
        return stacked

    def _compute(
        self,
        Molecule,
        engine,
        parameters,
        coordinates,
        species,
        states,
        nac_pairs,
        guess,
        references=None,
        warm_start=None,
    ):
        self.engine_calls += 1
        constants = self._constants_on(coordinates.device)
        seqm_batch = Molecule(
            constants,
            parameters,
            coordinates.clone(),
            species,
            charges=self.charge,
            mult=self.mult_target if self.excited_method == "casci" else 1,
        )
        # Disable PySEQM's batch-positional cross-call tracking; continuity is
        # handled per TBF from ``request.previous``.
        if hasattr(engine.conservative_force, "_nac_phase_ref"):
            engine.conservative_force._nac_phase_ref = None
        if self.fomo_kT is not None:
            # PySEQM caches the per-molecule FOMO window on first use; batches
            # change size, so let it re-derive the window from the active space.
            engine.conservative_force.energy.hamiltonian.smearing_idx = torch.tensor([False])
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*nac_pairs.*")
            result = engine.compute(
                seqm_batch,
                forces=bool(states),
                states=states if states else None,
                nac_pairs=[list(pair) for pair in nac_pairs] if nac_pairs else None,
                P0=guess,
                **(
                    {}
                    if references is None
                    else {"update_excited_states": {"state_reference": references}}
                ),
                **({} if warm_start is None else {"warm_start": warm_start}),
            )
        return result, seqm_batch

    def _molecule_result(
        self,
        request: ElectronicStructureRequest,
        molecule: int,
        previous: dict[str, Any] | None,
        energies: torch.Tensor,
        energies_host: list[float],
        gradients: torch.Tensor | None,
        gradient_states: list[int],
        nacs_all: torch.Tensor | None,
        nac_mask_all: torch.Tensor | None,
        wavefunction: dict[str, Any],
        density: torch.Tensor | None,
        multiplicities: list[float] | None,
        converged: bool,
        exc_data: dict[str, Any],
        state_overlaps,
        timing: dict[str, Any],
        state_reference: dict[str, Any] | None = None,
        warm: dict[str, Any] | None = None,
        state_order: list[int] | None = None,
        active_space: dict[str, Any] | None = None,
        warm_started: bool = False,
        convergence: dict[str, Any] | None = None,
    ) -> ElectronicStructureResult:
        nstate = len(request.states)
        if not converged:
            raise ElectronicStructureError(
                self._convergence_failure(exc_data, molecule, warm_started, convergence),
                retryable=False,
            )
        if (
            multiplicities is not None
            and any(abs(value - self.mult_target) > 1.0e-6 for value in multiplicities)
            and self.excited_method == "casci"
        ):
            raise ElectronicStructureError(
                f"seqm returned non-target multiplicities {multiplicities}", retryable=False
            )
        # Root phases: keep energy order, fix each root's sign by its overlap with
        # the same root of this TBF's previous step (as the PySCF provider does).
        phases = torch.ones(nstate, dtype=B.REAL, device=energies.device)
        diagonal = None
        if previous is not None and previous.get("wavefunction") is not None:
            overlap = state_overlaps([previous["wavefunction"]], [wavefunction])[0][
                :nstate, :nstate
            ]
            diagonal_t = torch.diagonal(overlap)
            phases = torch.where(diagonal_t < 0, -1.0, 1.0).to(B.REAL)
            diagonal = diagonal_t.abs().tolist()
        wavefunction = _phase_wavefunction(wavefunction, phases)

        # Report exactly the requested gradients.  A batch computes the union of all
        # members' gradient states; exposing the extras would make the result (and
        # the driver's continuity checks) depend on which other TBFs share the batch.
        gradient_mask = None
        if gradients is not None and ElectronicProperties.GRADIENTS in request.properties:
            requested_states = list(request.gradient_states or request.states)
            gradient_mask = torch.zeros(nstate, dtype=torch.bool, device=energies.device)
            gradient_mask[requested_states] = True
            gradients = torch.where(gradient_mask[:, None, None], gradients, float("nan"))
        else:
            gradients = None

        nacs = nac_mask = None
        evaluated_pairs: list[list[int]] = []
        screened_pairs: list[list[int]] = []
        if nacs_all is not None and ElectronicProperties.NACS in request.properties:
            nacs = nacs_all[molecule] * (phases[:, None] * phases[None, :])[..., None, None]
            nac_mask = nac_mask_all[molecule].clone()
            pairs = request.nac_pairs
            if pairs is None:
                pairs = tuple(
                    (bra, ket)
                    for offset, bra in enumerate(request.states)
                    for ket in request.states[offset + 1 :]
                )
            requested = {(min(a, b), max(a, b)) for a, b in pairs}
            for bra in range(nstate):
                for ket in range(bra + 1, nstate):
                    gap = abs(energies_host[bra] - energies_host[ket])
                    screened = (
                        request.nac_gap_threshold is not None and gap > request.nac_gap_threshold
                    )
                    if (bra, ket) not in requested or screened:
                        nac_mask[bra, ket] = nac_mask[ket, bra] = False
                        nacs[bra, ket] = nacs[ket, bra] = 0
                        if (bra, ket) in requested:
                            screened_pairs.append([bra, ket])
                    elif bool(nac_mask[bra, ket]):
                        evaluated_pairs.append([bra, ket])

        cvx_record = (
            _cvx_diagnostics(exc_data, molecule, warm_started)
            if self.excited_method == "cvx"
            else None
        )
        projection_change = _projection_change(previous, cvx_record)
        root_change = _lowest_root_change(cvx_record)
        identifier = uuid.uuid4().hex
        payload: dict[str, Any] = {
            "wavefunction": wavefunction,
            "geometry": request.geometry.detach().clone(),
        }
        if density is not None and self.warm_start_density:
            payload["density"] = density.detach()
        if warm:
            payload["warm_start"] = warm
        if state_reference is not None:
            payload["state_reference"] = _stored_reference(state_reference)
        if cvx_record is not None:
            payload["cvx_n_proj"] = cvx_record["n_proj"]
        self._states[identifier] = payload
        # A basis function starting its tracked active space records how it was chosen; without
        # tracking every call uses the static list and there is nothing to record.
        provider_events = []
        if (
            self.state_tracking
            and active_space is not None
            and active_space["source"] != "previous"
        ):
            provider_events.append({"kind": "seqm_active_space", **active_space})
        for change, note in (
            (projection_change, _projection_change_note),
            (root_change, _lowest_root_change_note),
        ):
            if change is not None:
                provider_events.append({**change, "continuity_hint": note(change)})
        return ElectronicStructureResult(
            energies=energies,
            gradients=gradients,
            nacs=nacs,
            gradient_mask=gradient_mask,
            nac_mask=nac_mask,
            wavefunction=WavefunctionState(identifier, payload),
            metadata={
                "provider": "seqm",
                "excited_method": self.excited_method,
                "ci_root_diagonal_overlaps": diagonal,
                "evaluated_gradient_states": (
                    [] if gradient_mask is None else torch.nonzero(gradient_mask).flatten().tolist()
                ),
                "tracked_state_order": state_order,
                "active_space": active_space,
                "cvx": cvx_record,
                "provider_events": provider_events,
                "evaluated_nac_pairs": evaluated_pairs,
                "screened_nac_pairs": screened_pairs,
                "batch_size": timing["batch_size"],
                "timings": {"scf_seconds": timing["call_seconds"] / timing["batch_size"]},
            },
        ).validate(request)


_CONVERGENCE_KEYS = (
    "scf_not_converged",
    "ci_not_converged",
    "ci_not_converged_required",
    "ci_residuals",
    "ci_required_roots",
)


class _MemoryKey(NamedTuple):
    """What the memory of a PySEQM call depends on, besides the number of molecules."""

    numbers: tuple[int, ...]
    warm: bool
    gradients: bool
    nacs: bool

    @property
    def label(self) -> str:
        from collections import Counter

        from ..geometry import ATOMIC_NUMBERS

        symbols = {number: symbol for symbol, number in ATOMIC_NUMBERS.items()}
        counts = Counter(self.numbers)
        formula = "".join(  # Hill order: C, H, then alphabetical
            f"{symbols.get(z, f'Z{z}')}{counts[z] if counts[z] > 1 else ''}"
            for z in sorted(counts, key=lambda z: (z != 6, z != 1, symbols.get(z, "")))
        )
        flags = (("gradients", self.gradients), ("NACs", self.nacs), ("warm start", self.warm))
        parts = [name for name, flag in flags if flag]
        return f"{formula} ({', '.join(parts) or 'energies'})"


def _cvx_diagnostics(exc_data: dict[str, Any], molecule: int, warm_started: bool) -> dict[str, Any]:
    """How the CVX-HF reference of `molecule` was found, for the run's records.

    ``projects_lowest``: the projected orbital-Hessian vectors are the lowest roots at the solution
    (CVX's definition); the root following of the optimization can end on a higher one, which is a
    different solution of the same equations.
    """
    host = {
        key: exc_data[key][molecule].tolist()
        for key in (
            "iterations",
            "converged",
            "n_proj",
            "gradient_norm",
            "initial_orbital_gap",
            "hessian_eigenvalues",
            "projected_eigenvalues",
            "r_valid",
            "lowest_root_reselected",
        )
        if torch.is_tensor(exc_data.get(key))
    }
    projected = [
        value
        for value, valid in zip(host.get("projected_eigenvalues", []), host.get("r_valid", []))
        if valid
    ]
    lowest = sorted(host.get("hessian_eigenvalues", []))[: len(projected)]
    return {
        "warm_started": warm_started,
        "iterations": host.get("iterations"),
        "reference_converged": host.get("converged"),
        "n_proj": host.get("n_proj"),
        "gradient_norm_eV": host.get("gradient_norm"),
        "initial_orbital_gap_eV": host.get("initial_orbital_gap"),
        "projected_eigenvalues_eV": projected,
        "lowest_hessian_eigenvalues_eV": host.get("hessian_eigenvalues"),
        "projects_lowest": bool(projected)
        and all(abs(a - b) < 1.0e-6 for a, b in zip(sorted(projected), lowest)),
        "lowest_root_reselected": bool(host.get("lowest_root_reselected", False)),
    }


def _projection_change(
    previous: dict[str, Any] | None, cvx_record: dict[str, Any] | None
) -> dict[str, Any] | None:
    """The number of projected CVX vectors changed since this basis function's previous step.

    PySEQM decides it per call (two when lambda_2 - lambda_1 < gap_threshold), so the CVX surfaces
    jump at both changes, from one to two vectors and back; the step's energy/gradient residual
    measures the jump.
    """
    if previous is None or cvx_record is None or previous.get("cvx_n_proj") is None:
        return None
    before, after = int(previous["cvx_n_proj"]), cvx_record["n_proj"]
    if after is None or before == after:
        return None
    lowest = sorted(cvx_record["lowest_hessian_eigenvalues_eV"] or [])
    return {
        "kind": "seqm_cvx_projection_change",
        "from_n_proj": before,
        "to_n_proj": int(after),
        "hessian_gap_eV": lowest[1] - lowest[0] if len(lowest) > 1 else None,
    }


def _projection_change_note(change: dict[str, Any]) -> str:
    gap = change["hessian_gap_eV"]
    return (
        f"the number of projected CVX vectors changed {change['from_n_proj']} -> "
        f"{change['to_n_proj']} at this step"
        + ("" if gap is None else f" (lambda_2 - lambda_1 = {gap:.3f} eV)")
        + ", which makes the CVX surfaces jump: project two vectors throughout "
        "(cvx_ci: {n_proj: 2} in the seqm settings) to keep them continuous"
    )


def _lowest_root_change(cvx_record: dict[str, Any] | None) -> dict[str, Any] | None:
    """PySEQM re-selected the lowest orbital-Hessian roots of a warm start (cvx_ci warm_root_check):
    the roots followed from the previous step were not the lowest any more, so the lowest mode changed
    since then. The surfaces stay those of the lowest roots; whether they jump is for the continuity
    gate to say."""
    if cvx_record is None or not cvx_record.get("lowest_root_reselected"):
        return None
    lowest = sorted(cvx_record["lowest_hessian_eigenvalues_eV"] or [])
    return {
        "kind": "seqm_cvx_lowest_root_change",
        "n_proj": cvx_record["n_proj"],
        "hessian_gap_eV": lowest[1] - lowest[0] if len(lowest) > 1 else None,
    }


def _lowest_root_change_note(change: dict[str, Any]) -> str:
    gap = change["hessian_gap_eV"]
    return (
        "the lowest orbital-Hessian mode of the CVX reference changed at this step (PySEQM "
        "re-selected it"
        + ("" if gap is None else f"; lambda_2 - lambda_1 = {gap:.3f} eV")
        + "), so the CVX surfaces jump: project more vectors "
        f"(cvx_ci: {{n_proj: {int(change['n_proj'] or 1) + 1}}} in the seqm settings) to keep "
        "them continuous"
    )


def _phase_wavefunction(wavefunction: dict[str, Any], phases: torch.Tensor) -> dict[str, Any]:
    """Apply real root signs to a PySEQM wavefunction entry (detached copy)."""
    phased = dict(wavefunction)
    if wavefunction.get("kind") == "casci":
        vectors = wavefunction["vectors"]
        phased["vectors"] = vectors * phases[: vectors.shape[-1]].to(vectors.dtype)
    elif wavefunction.get("kind") == "singles":
        count = wavefunction["weights"].shape[0]
        signs = phases[:count].to(wavefunction["weights"].dtype)
        phased["weights"] = wavefunction["weights"] * signs
        phased["amplitudes"] = wavefunction["amplitudes"] * signs[:, None, None]
        if wavefunction.get("doubles") is not None:  # CVX window doubles
            doubles = wavefunction["doubles"]
            phased["doubles"] = {**doubles, "psi": doubles["psi"] * signs[:, None]}
    return phased


def _stored_reference(reference: dict[str, Any]) -> dict[str, Any]:
    """A PySEQM state reference as stored in a step's payload.  CVX and CIS references track by
    overlap with the wavefunction of their states, which the payload already holds (with this
    provider's root phases): it is stored once, as the payload's ``wavefunction``."""
    if "wavefunction" in reference:
        return {**reference, "wavefunction": None}
    return reference


def _payload_reference(payload: dict[str, Any] | None) -> dict[str, Any] | None:
    """The PySEQM state reference of a stored payload (see `_stored_reference`), or None."""
    reference = None if payload is None else payload.get("state_reference")
    if not reference:
        return None
    if "wavefunction" in reference and reference["wavefunction"] is None:
        return {**reference, "wavefunction": payload["wavefunction"]}
    return reference


INTERFACE_KEYS = frozenset(
    {
        "state_tracking",
        "warm_start",
        "warm_start_density",
        "active_space_selection",
        "active_space_pi_atoms",
        "active_space_pi_ranking",
        "active_space_pi_min_weight",
        "active_space_rotation",
        "active_space_target",
        "active_space_window",
    }
)
_PROVIDER_SET = ("elements",)  # per molecule


def _plain_data(value: Any) -> Any:
    """Plain dicts and lists (from a frozen configuration) for PySEQM."""
    if isinstance(value, Mapping):
        return {str(key): _plain_data(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain_data(item) for item in value]
    return value


# The excited-state block of PySEQM's parameters for each method this provider gives, and the
# names PySEQM also accepts for one (its former names; ``excited_states`` with a ``method``).
BLOCKS = {"casci": "casci", "cvx": "cvx_ci"}
_FORMER_BLOCKS = {"casci_info": "casci", "cvx_info": "cvx"}
_BLOCK_METHODS = {**{name: method for method, name in BLOCKS.items()}, **_FORMER_BLOCKS}
_METHOD_NAMES = {"casci": "casci", "cvx": "cvx", "cvx-hf": "cvx"}


def _enabled(block: Any) -> bool:
    """As in PySEQM: a block is used unless it is None, False or has ``enable: false``."""
    if block is None or block is False:
        return False
    return not (isinstance(block, Mapping) and not block.get("enable", True))


def _native_parameters(parameters: Mapping[str, Any] | None, states: int) -> tuple[dict, str]:
    """PySEQM's parameters with this setup's defaults, and the excited-state method they select.

    The method's block is returned under its name in `BLOCKS` (``casci`` or ``cvx_ci``), whichever
    name PySEQM accepts it under was given; disabled blocks, which PySEQM ignores, are dropped.
    """
    native = _plain_data(dict(parameters or {}))
    given = sorted(set(native) & set(_PROVIDER_SET))
    if given:
        raise ElectronicStructureError(
            f"seqm parameters: {given} are set by the provider per molecule", retryable=False
        )
    present = [name for name in ("excited_states", *_BLOCK_METHODS) if name in native]
    enabled = [name for name in present if _enabled(native[name])]
    if len(enabled) > 1:
        raise ElectronicStructureError(
            f"seqm parameters: one enabled excited-state block, got {enabled}", retryable=False
        )
    if present and not enabled:
        raise ElectronicStructureError(
            f"seqm parameters: no enabled excited-state block ({present} are disabled)",
            retryable=False,
        )
    blocks = {name: native.pop(name) for name in present}
    if not enabled:
        method, block = "casci", {"enable": True}
    else:
        name = enabled[0]
        block = dict(blocks[name]) if isinstance(blocks[name], Mapping) else {}
        if name == "excited_states":
            requested = str(block.pop("method", "cis")).lower()
            method = _METHOD_NAMES.get(requested, requested)
        else:
            method = _BLOCK_METHODS[name]
    if method not in BLOCKS:
        raise ElectronicStructureError(
            f"seqm provides CASCI and CVX states, got {method!r}", retryable=False
        )
    if block.get("n_states", states) != states:
        raise ElectronicStructureError(
            f"seqm parameters: {BLOCKS[method]} n_states {block['n_states']} differs from the "
            f"{states} states of electronic.states",
            retryable=False,
        )
    block["n_states"] = states
    native[BLOCKS[method]] = block
    native.setdefault("method", "OM3")
    native.setdefault("scf_eps", 1.0e-10)
    # Damped linear mixing by default: PySEQM's accelerated converger [4, {}] was seen to land on
    # a higher-energy SCF solution of twisted ethylene.
    native.setdefault("scf_converger", [0, 0.2])
    if method == "casci":
        block.setdefault("mult_target", 1)
        block.setdefault("active_mo_indices", "homo:lumo")
        native.setdefault("scf_backward", 1)
    else:
        block.setdefault("gradients", "analytic")
    if int(native.get("occ_mode", 0)) == 2:
        native.setdefault("smearing", "erfc")
    return native, method


def _converger_option(value: Any) -> list[Any] | None:
    """``provider_option scf_converger 0 0.2`` -> ``[0, 0.2]``; ``4`` -> ``[4, {}]``."""
    if value is None:
        return None
    values = list(value) if isinstance(value, (tuple, list)) else [value]
    kind = int(values[0])
    if kind == 4:
        return [4, {}]
    return [kind, *values[1:]]


def legacy_settings(options: Mapping[str, Any], excited_method: str) -> tuple[dict, dict]:
    """PySEQM parameters and interface settings from the provider options of the keyword format
    (and of older stored configurations)."""
    parameters: dict[str, Any] = {}
    interface: dict[str, Any] = {}
    block: dict[str, Any] = {}
    fomo = options.get("fomo_kT")
    for key, value in options.items():
        if key in ("method", "scf_eps", "scf_backward"):
            parameters[key] = value
        elif key == "scf_converger":
            parameters[key] = _converger_option(value)
        elif key in ("active_mo_indices", "mult_target"):
            if excited_method == "casci":
                block[key] = [int(i) for i in value] if isinstance(value, (tuple, list)) else value
        elif key.startswith("cvx_"):
            if excited_method == "cvx":
                block[key[len("cvx_") :]] = value
        elif key == "fomo_kT":
            if fomo not in (None, False, "none"):
                parameters.update(occ_mode=2, occ_kT=float(fomo))
        elif key == "fomo_smearing":
            if fomo not in (None, False, "none"):
                parameters["smearing"] = str(value)
        elif key == "excited_method":
            continue
        elif key in INTERFACE_KEYS:
            interface[key] = value
        else:
            raise ElectronicStructureError(f"unknown seqm provider option {key!r}", retryable=False)
    parameters[BLOCKS[excited_method]] = {"enable": True, **block}
    return parameters, interface


def from_config(config) -> SeqmProvider:
    """The provider of the electronic section: PySEQM's parameters (``electronic.seqm``), the
    interface settings and the molecule's charge."""
    electronic = config.electronic
    return SeqmProvider(
        states=electronic.states,
        parameters=electronic.settings,
        interface=electronic.interface,
        charge=config.system.charge,
        memory_limit=electronic.memory_limit,
    )
