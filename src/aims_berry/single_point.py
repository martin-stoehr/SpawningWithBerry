"""The electronic section of an input on its own: one provider evaluation at a geometry.

    aims-berry single-point INPUT [--geometry XYZ]

The provider is built from the input's ``system`` and ``electronic`` sections alone, exactly as the
dynamics build it, so this is the electronic structure a run starts from (and what a standalone
calculation with the same settings gives).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import backend as B
from .config import SimulationConfig
from .electronic.base import ElectronicProperties, ElectronicStructureRequest
from .geometry import atomic_numbers, read_xyz


def single_point(config: SimulationConfig, geometry: str | Path | None = None) -> dict[str, Any]:
    """Energies of all states (Eh) and the gradient of the initial state (Eh/bohr) at the input's
    geometry or at ``geometry`` (an XYZ file in the input's units)."""
    from .simulation import _provider_from_config

    path = Path(geometry) if geometry is not None else config.system.geometry
    atoms, positions = read_xyz(path, config.system.units)
    B.set_device(config.provider_device)
    state = config.initial_conditions.state
    request = ElectronicStructureRequest(
        atoms=atoms,
        atomic_numbers=atomic_numbers(atoms),
        geometry=B.real(positions, device=config.provider_device),
        states=tuple(range(config.electronic.states)),
        properties=frozenset({ElectronicProperties.ENERGIES, ElectronicProperties.GRADIENTS}),
        active_state=state,
        time=0.0,
        gradient_states=(state,),
    )
    result = _provider_from_config(config).evaluate(request)
    gradient = B.to_numpy(result.gradients[state])
    return {
        "provider": config.electronic.provider,
        "geometry": str(path),
        "energies_hartree": B.to_numpy(result.energies).tolist(),
        "gradient_state": state,
        "gradient_hartree_per_bohr": gradient.tolist(),
        "gradient_norm": float((gradient**2).sum() ** 0.5),
        "metadata": result.metadata,
    }
