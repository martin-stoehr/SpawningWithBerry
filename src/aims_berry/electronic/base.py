"""Backend-neutral electronic-structure interfaces."""

from __future__ import annotations

import dataclasses
import enum
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import torch

from .. import backend as B


class ElectronicProperties(enum.StrEnum):
    ENERGIES = "energies"
    GRADIENTS = "gradients"
    NACS = "nacs"
    STATE_OVERLAPS = "state_overlaps"
    HESSIAN = "hessian"  # of the active state, (3N, 3N); used for Wigner initial conditions
    DIPOLES = "dipoles"
    CHARGES = "charges"


@dataclasses.dataclass(frozen=True)
class ProviderCapabilities:
    energies: bool = True
    gradients: bool = True
    nacs: bool = False
    state_overlaps: bool = False
    npi_tdc: bool = False
    complex_values: bool = False
    berry_connection: bool = False
    berry_curvature: bool = False
    hessian: bool = False
    dipoles: bool = False
    charges: bool = False

    def require(self, properties: frozenset[ElectronicProperties]) -> None:
        missing = [p.value for p in properties if not getattr(self, p.value)]
        if missing:
            raise ProviderCapabilityError(f"provider lacks: {', '.join(sorted(missing))}")


@dataclasses.dataclass(frozen=True)
class WavefunctionState:
    """Serializable or provider-owned state used as the next electronic guess."""

    identifier: str
    payload: Any = None
    artifacts: tuple[Path, ...] = ()


@dataclasses.dataclass(frozen=True)
class ElectronicStructureRequest:
    """One electronic-structure evaluation.

    ``previous`` is the wavefunction of the *same* basis function (TBF or centroid
    pair) at its last evaluation; providers use it for guesses, root/phase continuity,
    and continuity gates.  ``seed`` is set only when there is no ``previous``: it is the
    wavefunction of a *related* basis function at a nearby geometry (the parent TBF for
    a newly spawned child, one of the two TBFs for a new centroid).  A provider may use
    it to choose orbitals, an active space, or state labels consistent with that
    relative, but must not treat it as this basis function's history (no continuity
    gates against it).  Providers that ignore ``seed`` behave exactly as before.
    """

    atoms: tuple[str, ...]
    atomic_numbers: torch.Tensor
    geometry: torch.Tensor
    states: tuple[int, ...]
    properties: frozenset[ElectronicProperties]
    active_state: int
    time: float
    previous: WavefunctionState | None = None
    gradient_states: tuple[int, ...] | None = None
    nac_pairs: tuple[tuple[int, int], ...] | None = None
    nac_gap_threshold: float | None = None
    seed: WavefunctionState | None = None

    def __post_init__(self) -> None:
        xyz = B.real(self.geometry)
        numbers = B.index(self.atomic_numbers, device=xyz.device)
        object.__setattr__(self, "geometry", xyz)
        object.__setattr__(self, "atomic_numbers", numbers)
        if tuple(xyz.shape) != (len(self.atoms), 3):
            raise ValueError("geometry must have shape (natom, 3)")
        if tuple(numbers.shape) != (len(self.atoms),):
            raise ValueError("atomic_numbers must have shape (natom,)")
        if self.active_state not in self.states:
            raise ValueError("active_state must be requested")
        requested = set(self.states)
        if self.gradient_states is not None and not set(self.gradient_states) <= requested:
            raise ValueError("gradient_states must be a subset of states")
        if self.nac_pairs is not None:
            for bra, ket in self.nac_pairs:
                if bra not in requested or ket not in requested or bra == ket:
                    raise ValueError("nac_pairs must contain distinct requested states")
        if self.nac_gap_threshold is not None and self.nac_gap_threshold <= 0:
            raise ValueError("nac_gap_threshold must be positive")

    def numpy(self) -> ElectronicStructureRequest:
        """Return a view whose arrays are host NumPy copies, for NumPy-native backends."""
        view = object.__new__(type(self))
        for field in dataclasses.fields(self):
            object.__setattr__(view, field.name, getattr(self, field.name))
        object.__setattr__(view, "geometry", B.to_numpy(self.geometry))
        object.__setattr__(view, "atomic_numbers", B.to_numpy(self.atomic_numbers))
        return view

    @property
    def device(self) -> torch.device:
        geometry = self.geometry
        return geometry.device if isinstance(geometry, torch.Tensor) else B.get_device()


def _optional(value, convert, device):
    return None if value is None else convert(value, device=device)


@dataclasses.dataclass
class ElectronicStructureResult:
    energies: torch.Tensor
    gradients: torch.Tensor | None = None
    nacs: torch.Tensor | None = None
    state_overlaps: torch.Tensor | None = None
    dipoles: torch.Tensor | None = None
    charges: torch.Tensor | None = None
    wavefunction: WavefunctionState | None = None
    metadata: dict[str, Any] = dataclasses.field(default_factory=dict)
    gradient_mask: torch.Tensor | None = None
    nac_mask: torch.Tensor | None = None
    hessian: torch.Tensor | None = None  # Cartesian Hessian of the active state, Eh/bohr^2

    def __post_init__(self) -> None:
        # Tensors keep their device; NumPy/array-likes land on the simulation device.
        self.to(None)

    def to(self, device: str | torch.device | None) -> ElectronicStructureResult:
        """Convert every array field to a tensor on ``device`` (in place) and return ``self``.

        ``device=None`` keeps existing tensors where they are.
        """
        self.energies = B.real(self.energies, device=device)
        self.gradients = _optional(self.gradients, B.real, device)
        self.nacs = _optional(self.nacs, B.cplx, device)
        self.state_overlaps = _optional(self.state_overlaps, B.cplx, device)
        self.dipoles = _optional(self.dipoles, B.real, device)
        self.charges = _optional(self.charges, B.real, device)
        self.gradient_mask = _optional(self.gradient_mask, B.boolean, device)
        self.nac_mask = _optional(self.nac_mask, B.boolean, device)
        self.hessian = _optional(self.hessian, B.real, device)
        return self

    def gradient_at_state(self, state_index: int) -> torch.Tensor:
        if (
            self.gradients is None
            or self.gradient_mask is None
            or not bool(self.gradient_mask[state_index])
        ):
            raise ElectronicStructureError(f"gradient for state index {state_index} is unavailable")
        return self.gradients[state_index]

    def nac_between(self, bra_index: int, ket_index: int) -> torch.Tensor:
        if (
            self.nacs is None
            or self.nac_mask is None
            or not bool(self.nac_mask[bra_index, ket_index])
        ):
            raise ElectronicStructureError(
                f"NAC for state indices ({bra_index}, {ket_index}) is unavailable"
            )
        return self.nacs[bra_index, ket_index]

    def validate(
        self, request: ElectronicStructureRequest, atol: float = 1.0e-8
    ) -> ElectronicStructureResult:
        nstate, natom = len(request.states), len(request.atoms)
        device = request.device
        self.to(device)
        if tuple(self.energies.shape) != (nstate,):
            raise ElectronicStructureError(f"energies must have shape {(nstate,)}")
        if not bool(torch.all(torch.isfinite(self.energies))):
            raise ElectronicStructureError("energies contain non-finite values")
        if self.gradients is not None:
            if tuple(self.gradients.shape) != (nstate, natom, 3):
                raise ElectronicStructureError(f"gradients must have shape {(nstate, natom, 3)}")
            if self.gradient_mask is None:
                self.gradient_mask = torch.ones(nstate, dtype=torch.bool, device=device)
            if tuple(self.gradient_mask.shape) != (nstate,):
                raise ElectronicStructureError(f"gradient_mask must have shape {(nstate,)}")
            if not bool(torch.all(torch.isfinite(self.gradients[self.gradient_mask]))):
                raise ElectronicStructureError("requested gradients contain non-finite values")
        if self.nacs is not None:
            if tuple(self.nacs.shape) != (nstate, nstate, natom, 3):
                raise ElectronicStructureError(f"nacs must have shape {(nstate, nstate, natom, 3)}")
            if not bool(torch.all(torch.isfinite(self.nacs))):
                raise ElectronicStructureError("NACs contain non-finite values")
            if self.nac_mask is None:
                self.nac_mask = ~torch.eye(nstate, dtype=torch.bool, device=device)
            if tuple(self.nac_mask.shape) != (nstate, nstate):
                raise ElectronicStructureError(f"nac_mask must have shape {(nstate, nstate)}")
            if not bool(torch.equal(self.nac_mask, self.nac_mask.T)):
                raise ElectronicStructureError("nac_mask must be symmetric")
            residual = self.nacs + self.nacs.transpose(0, 1).conj()
            norms = torch.stack(
                (torch.linalg.norm(residual), torch.linalg.norm(self.nacs))
            ).tolist()
            if norms[0] > atol * max(1.0, norms[1]):
                raise ElectronicStructureError(
                    "NAC tensor is not anti-Hermitian in its state indices"
                )
        if self.state_overlaps is not None and tuple(self.state_overlaps.shape) != (nstate, nstate):
            raise ElectronicStructureError(f"state_overlaps must have shape {(nstate, nstate)}")
        requested = request.properties
        if ElectronicProperties.GRADIENTS in requested:
            if self.gradients is None:
                raise ElectronicStructureError("provider omitted requested gradients")
            required = request.gradient_states or request.states
            indices = [request.states.index(state) for state in required]
            if not bool(torch.all(self.gradient_mask[indices])):
                raise ElectronicStructureError("provider omitted a requested state gradient")
        if ElectronicProperties.NACS in requested:
            if self.nacs is None:
                raise ElectronicStructureError("provider omitted requested NACs")
            pairs = request.nac_pairs
            if pairs is None:
                pairs = tuple(
                    (bra, ket)
                    for offset, bra in enumerate(request.states)
                    for ket in request.states[offset + 1 :]
                )
            energies = self.energies.tolist()
            mask = self.nac_mask.tolist()
            for bra, ket in pairs:
                i, j = request.states.index(bra), request.states.index(ket)
                gap = abs(energies[i] - energies[j])
                screened = request.nac_gap_threshold is not None and gap > request.nac_gap_threshold
                if not screened and not mask[i][j]:
                    raise ElectronicStructureError("provider omitted a requested NAC pair")
        if ElectronicProperties.STATE_OVERLAPS in requested and self.state_overlaps is None:
            raise ElectronicStructureError("provider omitted requested state overlaps")
        if ElectronicProperties.HESSIAN in requested:
            if self.hessian is None:
                raise ElectronicStructureError("provider omitted the requested Hessian")
            if tuple(self.hessian.shape) != (3 * natom, 3 * natom):
                raise ElectronicStructureError(f"hessian must have shape {(3 * natom, 3 * natom)}")
            if not bool(torch.all(torch.isfinite(self.hessian))):
                raise ElectronicStructureError("the Hessian contains non-finite values")
        return self


class ElectronicStructureError(RuntimeError):
    def __init__(self, message: str, *, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable

    def __reduce__(self):
        # Keep keyword state (retryable, refinement flags) across process boundaries.
        return (_rebuild_error, (type(self), str(self), dict(self.__dict__)))


def _rebuild_error(cls, message, state):
    error = cls.__new__(cls)
    RuntimeError.__init__(error, message)
    error.__dict__.update(state)
    return error


def legacy_provider_options(config) -> dict[str, Any]:
    """The provider's settings with the driver's continuity settings under the names the providers
    read them by (until the continuity checks run in the driver)."""
    continuity = config.continuity
    return {
        **dict(config.electronic.settings),
        "ci_root_overlap_min": continuity.ci_root_overlap_min,
        "energy_gradient_consistency_tolerance": continuity.energy_gradient_tolerance,
        "continuity_policy": continuity.policy,
    }


def stored_payload(
    states: dict[str, Any], wavefunction: WavefunctionState | None, provider: str
) -> dict[str, Any] | None:
    """Payload of ``wavefunction``: the one it carries or, when only its identifier travelled
    (process ensembles, restarts), the provider's stored one.

    A wavefunction that is named but missing from the store is an error: evaluating without it
    would silently restart the basis function's electronic structure from scratch (no warm start,
    no state tracking, no continuity gates against its previous step).
    """
    if wavefunction is None:
        return None
    if isinstance(wavefunction.payload, dict):
        return wavefunction.payload
    payload = states.get(wavefunction.identifier)
    if payload is None:
        raise ElectronicStructureError(
            f"{provider}: wavefunction {wavefunction.identifier} is not in the provider's store "
            "(its history is lost; evaluating would restart this basis function from scratch, "
            "without warm start, state tracking or continuity gates)",
            retryable=False,
        )
    return payload


def request_on_device(request: ElectronicStructureRequest, device) -> ElectronicStructureRequest:
    """The same request with its tensors on ``device``."""
    device = torch.device(device)
    if isinstance(request.geometry, torch.Tensor) and request.geometry.device == device:
        return request
    return dataclasses.replace(
        request,
        geometry=B.real(request.geometry, device=device),
        atomic_numbers=B.index(request.atomic_numbers, device=device),
    )


class ProviderCapabilityError(ElectronicStructureError):
    pass


@runtime_checkable
class ElectronicStructureProvider(Protocol):
    @property
    def capabilities(self) -> ProviderCapabilities: ...

    def evaluate(self, request: ElectronicStructureRequest) -> ElectronicStructureResult: ...

    def dump_state(self, directory: Path) -> dict[str, Any]: ...

    def load_state(self, directory: Path, metadata: dict[str, Any]) -> None: ...


class BaseProvider:
    capabilities = ProviderCapabilities()

    def evaluate_batch(
        self,
        requests: list[ElectronicStructureRequest],
        *,
        return_exceptions: bool = False,
    ) -> list[ElectronicStructureResult | ElectronicStructureError]:
        """Evaluate several independent requests.

        The default evaluates them one by one; batched backends (e.g. seqm) override
        this to run all requests in one device call.  With ``return_exceptions`` a
        failing request yields its :class:`ElectronicStructureError` in place.
        """
        outputs: list[ElectronicStructureResult | ElectronicStructureError] = []
        for request in requests:
            try:
                outputs.append(self.evaluate(request))
            except ElectronicStructureError as exc:
                if not return_exceptions:
                    raise
                outputs.append(exc)
        return outputs

    def dump_state(self, directory: Path) -> dict[str, Any]:
        return {}

    def load_state(self, directory: Path, metadata: dict[str, Any]) -> None:
        return None
