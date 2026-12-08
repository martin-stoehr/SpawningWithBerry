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

Units: PySEQM works in eV and Angstrom; results are converted to Hartree and bohr.
"""

from __future__ import annotations

import os
import time
import uuid
import warnings
from pathlib import Path
from typing import Any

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
)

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
    state.  Continuity gates follow the PySCF provider: ``ci_root_overlap_min``
    rejects a step whose energy-ordered roots lose overlap with the previous step of
    the same TBF, and ``energy_gradient_consistency_tolerance`` rejects a step whose
    energy change disagrees with the trapezoidal gradient prediction.  Both raise
    errors the dynamics treat as refinable (it halves the nuclear step).
    """

    capabilities = ProviderCapabilities(energies=True, gradients=True, nacs=True)

    def __init__(
        self,
        *,
        num_states: int,
        method: str = "OM3",
        excited_method: str = "casci",
        active_mo_indices: str = "homo:lumo",
        mult_target: int = 1,
        scf_eps: float = 1.0e-10,
        scf_converger: Any = None,
        charge: int = 0,
        options: dict[str, Any] | None = None,
    ) -> None:
        self.options = dict(options or {})
        self.num_states = int(num_states)
        self.excited_method = excited_method.lower()
        if self.excited_method not in {"casci", "cvx"}:
            raise ElectronicStructureError(
                "seqm excited_method must be casci or cvx", retryable=False
            )
        self.charge = int(charge)
        self.mult_target = int(mult_target)
        self.continuity_policy = str(self.options.get("continuity_policy", "error")).lower()
        if self.continuity_policy not in {"error", "record"}:
            raise ElectronicStructureError(
                "seqm continuity_policy must be 'error' or 'record'", retryable=False
            )
        self.ci_root_overlap_min = float(self.options.get("ci_root_overlap_min", 0.0))
        self.energy_gradient_tolerance = float(
            self.options.get("energy_gradient_consistency_tolerance", float("inf"))
        )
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
        fomo = self.options.get("fomo_kT")
        self.fomo_kT = None if fomo in (None, False, "none") else float(fomo)
        if self.fomo_kT is not None and self.excited_method != "casci":
            raise ElectronicStructureError("fomo_kT applies to CASCI only", retryable=False)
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
        seqm, ElectronicStructure, *_ = _imports()
        parameters: dict[str, Any] = {
            "method": method,
            "scf_eps": float(scf_eps),
            # Damped linear mixing by default: PySEQM's accelerated converger [4, {}]
            # was seen to land on a higher-energy SCF solution of twisted ethylene.
            "scf_converger": list(scf_converger) if scf_converger is not None else [0, 0.2],
            "elements": [0],  # completed per species set in _engine
            "learned": [],
            "parameter_file_dir": os.path.join(os.path.dirname(seqm.__file__), "params", ""),
        }
        if self.excited_method == "casci":
            parameters["scf_backward"] = int(self.options.get("scf_backward", 1))
            if self.fomo_kT is not None:
                parameters["occ_mode"] = 2
                parameters["occ_kT"] = self.fomo_kT
                parameters["smearing"] = str(self.options.get("fomo_smearing", "erfc"))
            parameters["casci_info"] = {
                "n_states": self.num_states,
                "mult_target": self.mult_target,
                "active_mo_indices": active_mo_indices,
            }
        else:
            parameters["cvx_info"] = {
                "n_states": self.num_states,
                "gradients": str(self.options.get("cvx_gradients", "analytic")),
            }
        self._base_parameters = parameters
        self._ElectronicStructure = ElectronicStructure
        self._engines: dict[tuple[int, ...], tuple[dict[str, Any], Any]] = {}
        self._constants: dict[str, Any] = {}
        self._states: dict[str, dict[str, Any]] = {}
        self._checkpoint_references: frozenset[str] | None = None
        self.engine_calls = 0  # PySEQM compute calls (diagnostics)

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
        if previous is None:
            return None
        if isinstance(previous.payload, dict):
            return previous.payload
        return self._states.get(previous.identifier)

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
        aborting the whole batch.
        """
        groups: dict[tuple[Any, ...], list[int]] = {}
        for index, request in enumerate(requests):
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
            warm = self.warm_start and self._warm_payload(request.previous) is not None
            key = (
                tuple(request.atomic_numbers.tolist()),
                str(request.device),
                warm,
            )
            groups.setdefault(key, []).append(index)
        outputs: list[Any] = [None] * len(requests)
        for (numbers, _device, _warm), members in groups.items():
            group = [requests[index] for index in members]
            for index, value in zip(members, self._evaluate_molecules(numbers, group)):
                if isinstance(value, ElectronicStructureError) and not return_exceptions:
                    raise value
                outputs[index] = value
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
        if self.state_tracking:
            # Always passed (False = untracked molecule): PySEQM keeps per-call options
            # on the engine, so omitting it would reuse the previous call's references.
            references = [
                p["state_reference"] if p is not None and p.get("state_reference") else False
                for p in previous
            ]
            if self.excited_method == "cvx" and not all(references):
                references = False  # CVX tracks all members or none (and this clears it)
        warm_start = self._stack_warm_start(previous) if self.warm_start else None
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
                        state_overlaps,
                        {"call_seconds": call_seconds, "batch_size": count},
                        new_references[molecule],
                        new_warm[molecule],
                        None if state_order_host is None else state_order_host[molecule],
                    )
                )
            except ElectronicStructureError as molecule_error:
                outputs.append(molecule_error)
        return outputs

    def _warm_payload(self, previous: WavefunctionState | None) -> dict[str, Any] | None:
        payload = self._previous_payload(previous)
        return None if payload is None else payload.get("warm_start")

    @staticmethod
    def _stack_warm_start(previous: list[dict[str, Any] | None]) -> dict[str, Any] | None:
        """One PySEQM warm start for a batch whose members all carry their own."""
        warm = [None if p is None else p.get("warm_start") for p in previous]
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
        state_overlaps,
        timing: dict[str, Any],
        state_reference: dict[str, Any] | None = None,
        warm: dict[str, Any] | None = None,
        state_order: list[int] | None = None,
    ) -> ElectronicStructureResult:
        nstate = len(request.states)
        if not converged:
            raise ElectronicStructureError("seqm SCF did not converge", retryable=False)
        if (
            multiplicities is not None
            and any(abs(value - self.mult_target) > 1.0e-6 for value in multiplicities)
            and self.excited_method == "casci"
        ):
            raise ElectronicStructureError(
                f"seqm returned non-target multiplicities {multiplicities}", retryable=False
            )
        continuity_warnings: list[dict[str, Any]] = []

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
            if diagonal and min(diagonal) < self.ci_root_overlap_min:
                warning = {
                    "kind": "ci_root_overlap",
                    "diagonal_overlaps": diagonal,
                    "minimum": self.ci_root_overlap_min,
                }
                if self.continuity_policy == "error":
                    raise ElectronicStructureError(
                        "seqm CI-root continuity failure: "
                        f"diagonal_overlaps={diagonal}, minimum={self.ci_root_overlap_min}",
                        retryable=False,
                    )
                continuity_warnings.append(warning)
        wavefunction = _phase_wavefunction(wavefunction, phases)

        # Report exactly the requested gradients.  A batch computes the union of all
        # members' gradient states; exposing the extras would make the result (and
        # the continuity gate below) depend on which other TBFs share the batch.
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

        residuals = None
        if (
            gradients is not None
            and previous is not None
            and previous.get("gradients") is not None
            and previous.get("geometry") is not None
        ):
            available = previous["gradient_mask"].to(energies.device) & gradient_mask
            if bool(torch.any(available)):
                displacement = request.geometry - previous["geometry"].to(energies.device)
                predicted = 0.5 * torch.sum(
                    (previous["gradients"].to(energies.device)[available] + gradients[available])
                    * displacement[None],
                    dim=(1, 2),
                )
                actual = energies[available] - previous["energies"].to(energies.device)[available]
                residual_values = (actual - predicted).tolist()
                residuals = [float("nan")] * nstate
                for slot, state in enumerate(torch.nonzero(available).flatten().tolist()):
                    residuals[state] = residual_values[slot]
                worst = max(abs(value) for value in residual_values)
                if worst > self.energy_gradient_tolerance:
                    if self.continuity_policy == "error":
                        raise ElectronicStructureError(
                            "seqm energy/gradient continuity failure: "
                            f"residuals={residuals}, tolerance={self.energy_gradient_tolerance}",
                            retryable=False,
                        )
                    continuity_warnings.append(
                        {
                            "kind": "energy_gradient_residual",
                            "residuals": residuals,
                            "tolerance": self.energy_gradient_tolerance,
                        }
                    )

        identifier = uuid.uuid4().hex
        payload: dict[str, Any] = {
            "wavefunction": wavefunction,
            "geometry": request.geometry.detach().clone(),
            "energies": energies.clone(),
            "gradients": None if gradients is None else gradients.clone(),
            "gradient_mask": None if gradient_mask is None else gradient_mask.clone(),
        }
        if density is not None and self.warm_start_density:
            payload["density"] = density.detach()
        if warm:
            payload["warm_start"] = warm
        if state_reference is not None:
            payload["state_reference"] = state_reference
        self._states[identifier] = payload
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
                "energy_gradient_residuals": residuals,
                "continuity_policy": self.continuity_policy,
                "continuity_warnings": continuity_warnings,
                "evaluated_gradient_states": (
                    [] if gradient_mask is None else torch.nonzero(gradient_mask).flatten().tolist()
                ),
                "tracked_state_order": state_order,
                "evaluated_nac_pairs": evaluated_pairs,
                "screened_nac_pairs": screened_pairs,
                "batch_size": timing["batch_size"],
                "timings": {"scf_seconds": timing["call_seconds"] / timing["batch_size"]},
            },
        ).validate(request)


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
    return phased


def _converger_option(value: Any) -> list[Any] | None:
    """``provider_option scf_converger 0 0.2`` -> ``[0, 0.2]``; ``4`` -> ``[4, {}]``."""
    if value is None:
        return None
    values = list(value) if isinstance(value, (tuple, list)) else [value]
    kind = int(values[0])
    if kind == 4:
        return [4, {}]
    return [kind, *values[1:]]


def from_config(config) -> SeqmProvider:
    options = config.provider_option_dict()
    excited = str(options.get("excited_method", config.electronic_method)).lower()
    if excited not in {"casci", "cvx"}:
        excited = "casci"
    return SeqmProvider(
        num_states=config.num_states,
        method=str(options.get("method", "OM3")),
        excited_method=excited,
        active_mo_indices=str(options.get("active_mo_indices", "homo:lumo")),
        mult_target=int(options.get("mult_target", 1)),
        scf_eps=float(options.get("scf_eps", 1.0e-10)),
        scf_converger=_converger_option(options.get("scf_converger")),
        charge=config.charge,
        options=options,
    )
