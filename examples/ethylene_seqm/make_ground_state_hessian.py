"""Optimize the S0 geometry and compute its Hessian with the dynamics' own method.

    python examples/ethylene_seqm/make_ground_state_hessian.py [aims.in]

Uses the electronic-structure settings of the input (default: OM3 FOMO-CASCI(2,2)), so
that Wigner initial conditions are sampled from the same ground-state surface the
dynamics runs on.  Writes ``ethylene_om3_<method>.xyz`` (Angstrom) and
``ethylene_om3_<method>_hessian.txt`` (Eh/bohr^2, 3N x 3N, the format read by
``sample_wigner``), with ``<method>`` the input's ``electronic_method``.
The Hessian is a central difference of analytic gradients; all 6N displaced gradients
are one batched electronic-structure call.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from aims_berry import backend as B
from aims_berry import load_config
from aims_berry.config import BOHR_PER_ANGSTROM
from aims_berry.electronic.base import ElectronicProperties, ElectronicStructureRequest
from aims_berry.electronic.seqm import from_config
from aims_berry.geometry import AMU_TO_ELECTRON_MASS, ATOMIC_MASSES_AMU, atomic_numbers, read_xyz

HARTREE_TO_WAVENUMBER = 219474.6313632
HERE = Path(__file__).resolve().parent


def main(input_path: Path) -> None:
    config = load_config(input_path)
    B.set_device(config.device)
    provider = from_config(config)
    atoms, start = read_xyz(config.geometry, config.geometry_units)
    numbers = atomic_numbers(atoms)
    properties = frozenset({ElectronicProperties.ENERGIES, ElectronicProperties.GRADIENTS})

    def request(geometry: np.ndarray) -> ElectronicStructureRequest:
        return ElectronicStructureRequest(
            atoms=atoms,
            atomic_numbers=numbers,
            geometry=geometry.reshape(-1, 3),
            states=tuple(range(config.num_states)),
            properties=properties,
            active_state=0,
            time=0.0,
            gradient_states=(0,),
        )

    def energy_and_gradient(flat: np.ndarray) -> tuple[float, np.ndarray]:
        result = provider.evaluate(request(flat))
        return float(result.energies[0]), B.to_numpy(result.gradients[0]).reshape(-1)

    optimum = minimize(
        energy_and_gradient,
        start.reshape(-1),
        jac=True,
        method="BFGS",
        options={"gtol": 1e-7, "maxiter": 500},
    )
    geometry = optimum.x.reshape(-1, 3)
    residual = float(np.max(np.abs(optimum.jac)))
    print(f"S0 optimization: E = {optimum.fun:.10f} Eh, max |gradient| = {residual:.2e} Eh/bohr")
    if residual > 1e-5:
        raise SystemExit("geometry optimization did not converge")

    step = 1e-3  # bohr
    displaced = []
    for coordinate in range(geometry.size):
        for sign in (1.0, -1.0):
            point = geometry.reshape(-1).copy()
            point[coordinate] += sign * step
            displaced.append(request(point))
    gradients = np.array(
        [
            B.to_numpy(result.gradients[0]).reshape(-1)
            for result in provider.evaluate_batch(displaced)
        ]
    ).reshape(geometry.size, 2, geometry.size)
    hessian = (gradients[:, 0] - gradients[:, 1]) / (2 * step)
    asymmetry = float(np.max(np.abs(hessian - hessian.T)))
    hessian = 0.5 * (hessian + hessian.T)

    masses = np.repeat([ATOMIC_MASSES_AMU[a] * AMU_TO_ELECTRON_MASS for a in atoms], 3)
    weighted = hessian / np.sqrt(masses[:, None] * masses[None, :])
    eigenvalues = np.linalg.eigvalsh(weighted)
    wavenumbers = np.sign(eigenvalues) * np.sqrt(np.abs(eigenvalues)) * HARTREE_TO_WAVENUMBER
    print(f"Hessian asymmetry before symmetrization: {asymmetry:.2e} Eh/bohr^2")
    print("harmonic wavenumbers (cm^-1):", np.round(wavenumbers, 1).tolist())
    if np.sort(wavenumbers)[6] <= 0:
        raise SystemExit("the optimized geometry is not a minimum")

    stem = f"ethylene_om3_{config.electronic_method}"
    xyz = HERE / f"{stem}.xyz"
    lines = [
        str(len(atoms)),
        f"OM3 {config.electronic_method} S0 minimum (angstrom), make_ground_state_hessian.py",
    ]
    for atom, row in zip(atoms, geometry / BOHR_PER_ANGSTROM):
        lines.append(f"{atom} {row[0]: .12f} {row[1]: .12f} {row[2]: .12f}")
    xyz.write_text("\n".join(lines) + "\n")
    np.savetxt(HERE / f"{stem}_hessian.txt", hessian, fmt="%.15e")
    print(f"wrote {xyz.name} and {stem}_hessian.txt")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "aims.in")
