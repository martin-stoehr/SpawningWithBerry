"""Geometry, masses, widths, and initial-condition helpers."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .config import BOHR_PER_ANGSTROM, ConfigError

ATOMIC_NUMBERS = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9, "S": 16, "Cl": 17}
ATOMIC_MASSES_AMU = {
    "H": 1.00784,
    "C": 12.011,
    "N": 14.007,
    "O": 15.999,
    "F": 18.998403163,
    "S": 32.06,
    "Cl": 35.45,
}
GAUSSIAN_WIDTHS = {"H": 6.0, "C": 30.0, "N": 22.0, "O": 22.0, "F": 22.0, "S": 18.0, "Cl": 18.0}
AMU_TO_ELECTRON_MASS = 1822.888486209

# Single-bond covalent radii in Angstrom (Pyykko & Atsumi 2009).
COVALENT_RADII = {
    1: 0.32,
    5: 0.85,
    6: 0.75,
    7: 0.71,
    8: 0.63,
    9: 0.64,
    14: 1.16,
    15: 1.11,
    16: 1.03,
    17: 0.99,
    35: 1.14,
    53: 1.33,
}
BOND_SCALE = 1.25


def bonded_neighbours(
    atomic_numbers: Sequence[int], coordinates: np.ndarray, scale: float = BOND_SCALE
) -> list[list[int]]:
    """Neighbour lists from covalent radii; ``coordinates`` in Angstrom."""
    numbers = [int(z) for z in atomic_numbers]
    try:
        radii = np.array([COVALENT_RADII[z] for z in numbers])
    except KeyError as exc:
        raise ValueError(f"no covalent radius for Z = {exc.args[0]}") from None
    xyz = np.asarray(coordinates, dtype=float)
    distances = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
    bonded = distances < scale * (radii[:, None] + radii[None])
    np.fill_diagonal(bonded, False)
    return [np.flatnonzero(row).tolist() for row in bonded]


def read_xyz(path: str | Path, units: str = "angstrom") -> tuple[tuple[str, ...], np.ndarray]:
    lines = [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]
    try:
        natom = int(lines[0])
    except (IndexError, ValueError) as exc:
        raise ConfigError(f"{path}: invalid XYZ atom count") from exc
    rows = lines[2 : 2 + natom]
    if len(rows) != natom:
        raise ConfigError(f"{path}: expected {natom} atom rows")
    atoms: list[str] = []
    coords: list[list[float]] = []
    for row in rows:
        fields = row.split()
        if len(fields) < 4:
            raise ConfigError(f"{path}: invalid XYZ row {row!r}")
        atoms.append(fields[0])
        coords.append(list(map(float, fields[1:4])))
    xyz = np.asarray(coords, dtype=float)
    if units == "angstrom":
        xyz *= BOHR_PER_ANGSTROM
    elif units != "bohr":
        raise ConfigError(f"unsupported geometry_units {units!r}")
    return tuple(atoms), xyz


def atomic_numbers(atoms: tuple[str, ...]) -> np.ndarray:
    try:
        return np.asarray([ATOMIC_NUMBERS[a] for a in atoms], dtype=int)
    except KeyError as exc:
        raise ConfigError(f"unsupported element {exc.args[0]!r}; supply a custom provider") from exc


def masses_and_widths(
    atoms: tuple[str, ...],
    explicit_widths: tuple[float, ...] = (),
    explicit_masses: tuple[float, ...] = (),
) -> tuple[np.ndarray, np.ndarray]:
    try:
        masses = np.repeat([ATOMIC_MASSES_AMU[a] * AMU_TO_ELECTRON_MASS for a in atoms], 3)
        default_widths = np.repeat([GAUSSIAN_WIDTHS[a] for a in atoms], 3)
    except KeyError as exc:
        raise ConfigError(f"no mass/width default for element {exc.args[0]!r}") from exc
    if explicit_masses:
        masses = np.asarray(explicit_masses, dtype=float)
        if masses.size not in (len(atoms), 3 * len(atoms)):
            raise ConfigError("nuclear_masses must have natom or 3*natom entries")
        if masses.size == len(atoms):
            masses = np.repeat(masses, 3)
    if explicit_widths:
        widths = np.asarray(explicit_widths, dtype=float)
        if widths.size not in (len(atoms), 3 * len(atoms)):
            raise ConfigError("gaussian_widths must have natom or 3*natom entries")
        if widths.size == len(atoms):
            widths = np.repeat(widths, 3)
    else:
        widths = default_widths
    if np.any(widths <= 0):
        raise ConfigError("Gaussian widths must be positive")
    if np.any(~np.isfinite(masses)) or np.any(masses <= 0):
        raise ConfigError("nuclear masses must be positive and finite")
    return masses.astype(float), widths.astype(float)


def read_momenta(path: str | Path, natom: int) -> np.ndarray:
    values: list[list[float]] = []
    for line in Path(path).read_text().splitlines():
        fields = line.split()
        if not fields or fields[0].startswith("#"):
            continue
        if len(fields) == 4:
            fields = fields[1:]
        if len(fields) != 3:
            raise ConfigError(f"{path}: expected three momentum components per line")
        values.append(list(map(float, fields)))
    if len(values) != natom:
        raise ConfigError(f"{path}: expected {natom} momentum rows")
    return np.asarray(values, dtype=float)


class InitialConditionError(ConfigError):
    """A sampled initial condition is implausible (it would start the dynamics far off the surface)."""


# Hessian file units -> Eh/bohr^2
HESSIAN_UNITS = {
    "hartree/bohr^2": 1.0,
    "ev/angstrom^2": 1.0 / (27.211386245988 * BOHR_PER_ANGSTROM**2),
    "kcal/mol/angstrom^2": 1.0 / (627.509474063 * BOHR_PER_ANGSTROM**2),
}
HARTREE_TO_WAVENUMBER = 219474.6313632
STATIONARY_GRADIENT = (
    1.0e-3  # Eh/bohr: largest gradient at a reference requested as a Wigner minimum
)
KELVIN_PER_HARTREE = 315775.02480407


def read_hessian(path: str | Path, units: str, natom: int) -> np.ndarray:
    """Cartesian (not mass-weighted) Hessian in Eh/bohr^2 from a text matrix or a NumPy ``.npy`` file.

    Rows and columns run over x1, y1, z1, x2, ... in the atom order of the geometry. ``units`` must name
    the units of the file (one of ``HESSIAN_UNITS``); nothing is guessed.
    """
    key = str(units).lower()
    if key not in HESSIAN_UNITS:
        raise ConfigError(f"hessian_units must be one of {sorted(HESSIAN_UNITS)}, got {units!r}")
    path = Path(path)
    raw = np.load(path) if path.suffix == ".npy" else np.loadtxt(path, dtype=float)
    n = 3 * natom
    if raw.size != n * n:
        raise ConfigError(
            f"{path}: expected a {n} x {n} Hessian for {natom} atoms, got {raw.size} values"
        )
    hessian = raw.reshape(n, n) * HESSIAN_UNITS[key]
    if not np.all(np.isfinite(hessian)):
        raise ConfigError(f"{path}: the Hessian contains non-finite values")
    asymmetry = float(np.max(np.abs(hessian - hessian.T)))
    if asymmetry > 1.0e-6 * max(float(np.max(np.abs(hessian))), 1.0e-12):
        raise ConfigError(
            f"{path}: the Hessian is not symmetric (max |H - H^T| = {asymmetry:.2e} Eh/bohr^2)"
        )
    return 0.5 * (hessian + hessian.T)


def rigid_body_basis(geometry: np.ndarray, masses_flat: np.ndarray) -> np.ndarray:
    """Orthonormal mass-weighted translations and rotations about the centre of mass, (3N, 6) or (3N, 5)."""
    xyz = geometry.reshape(-1, 3)
    masses = masses_flat.reshape(-1, 3)[:, 0]
    centred = xyz - np.average(xyz, axis=0, weights=masses)
    sqrt_m = np.sqrt(masses)[:, None]
    vectors = [np.tile(axis, (len(xyz), 1)) * sqrt_m for axis in np.eye(3)]
    vectors += [np.cross(axis, centred) * sqrt_m for axis in np.eye(3)]
    basis, singular, _ = np.linalg.svd(
        np.array([v.reshape(-1) for v in vectors]).T, full_matrices=False
    )
    return basis[:, singular > 1.0e-8 * singular[0]]  # a linear molecule has one rotation fewer


def canonical_modes(
    curvatures: np.ndarray, vectors: np.ndarray, degeneracy: float = 1.0e-10
) -> np.ndarray:
    """Eigenvectors ``vectors`` (columns, ascending ``curvatures``) in a basis fixed by the matrix
    alone, so that a seed gives the same sample on every machine.

    An eigensolver returns each eigenvector up to its sign, and a degenerate eigenspace in any
    orthonormal basis; which one depends on the LAPACK build. A Wigner sample draws its normal
    coordinates along these vectors, so the same random numbers gave different initial
    conditions on different machines. Here each set of equal eigenvalues (within ``degeneracy``
    times the largest magnitude; most often a single mode) is rotated onto the orthonormal basis
    of its space closest to fixed reference vectors: the polar factor of ``V^T W``, for ``W`` the
    columns of a fixed generic matrix (PCG64 seed 0, portable). For one mode this is the sign
    for which ``v . w > 0``.
    """
    n = vectors.shape[0]
    reference = np.random.Generator(np.random.PCG64(0)).normal(size=(n, vectors.shape[1]))
    scale = max(float(np.max(np.abs(curvatures))), 1.0e-300)
    canonical = vectors.copy()
    start = 0
    while start < len(curvatures):
        stop = start + 1
        while (
            stop < len(curvatures) and curvatures[stop] - curvatures[stop - 1] <= degeneracy * scale
        ):
            stop += 1
        block = vectors[:, start:stop]
        u, _, vt = np.linalg.svd(block.T @ reference[:, start:stop])
        canonical[:, start:stop] = block @ (u @ vt)
        start = stop
    return canonical


@dataclasses.dataclass(frozen=True)
class WignerSample:
    """A Wigner initial condition (bohr, atomic-unit momenta) and the modes it was drawn from."""

    positions: np.ndarray
    momenta: np.ndarray
    wavenumbers: np.ndarray  # sampled modes, cm^-1
    excluded_wavenumbers: np.ndarray  # modes left at the reference (imaginary, near zero), cm^-1
    rigid_body_projected: bool


def sample_wigner(
    geometry: np.ndarray,
    masses_flat: np.ndarray,
    hessian: np.ndarray,
    rng: np.random.Generator,
    temperature: float = 0.0,
    *,
    min_wavenumber: float = 1.0,
) -> WignerSample:
    """Sample the harmonic Wigner distribution at ``temperature`` (K) from a Hessian in Eh/bohr^2.

    For a molecule, translations and rotations are projected out before the mass-weighted Hessian is
    diagonalized, and only the real modes above ``min_wavenumber`` (cm^-1) are sampled; positions and
    momenta stay at the reference along all others.  Otherwise residual rigid-body curvature of a
    numerical Hessian (a few cm^-1) is sampled as a vibration of enormous amplitude, and a linearized
    rotation of order one radian stretches every bond perpendicular to its axis.  A single particle (a
    model in its own coordinates) has no rigid-body motion to remove; all three coordinates are sampled.
    The modes are in the basis `canonical_modes` fixes, so a seed gives the same sample everywhere.
    """
    natom = geometry.size // 3
    inv_sqrt_m = 1.0 / np.sqrt(masses_flat)
    mass_weighted = hessian * inv_sqrt_m[:, None] * inv_sqrt_m[None, :]
    projected = natom > 1
    if projected:  # the internal coordinates: the orthogonal complement of the rigid-body motion
        rigid = rigid_body_basis(geometry, masses_flat)
        internal = np.linalg.svd(rigid, full_matrices=True)[0][:, rigid.shape[1] :]
    else:
        internal = np.eye(geometry.size)
    curvatures, vectors = np.linalg.eigh(internal.T @ mass_weighted @ internal)
    modes = canonical_modes(curvatures, internal @ vectors)
    wavenumbers = np.sign(curvatures) * np.sqrt(np.abs(curvatures)) * HARTREE_TO_WAVENUMBER
    keep = wavenumbers > min_wavenumber
    if not np.any(keep):
        raise ConfigError(f"the Hessian has no vibrational mode above {min_wavenumber:g} cm^-1")
    omega = np.sqrt(curvatures[keep])
    q_sigma = 1.0 / np.sqrt(2.0 * omega)
    p_sigma = np.sqrt(omega / 2.0)
    if temperature > 0:
        coth = 1.0 / np.tanh(0.5 * KELVIN_PER_HARTREE / temperature * omega)
        q_sigma *= np.sqrt(coth)
        p_sigma *= np.sqrt(coth)
    q = rng.normal(size=omega.size) * q_sigma
    p = rng.normal(size=omega.size) * p_sigma
    displacement = inv_sqrt_m * (modes[:, keep] @ q)
    momentum = np.sqrt(masses_flat) * (modes[:, keep] @ p)
    return WignerSample(
        positions=(geometry.reshape(-1) + displacement).reshape(geometry.shape),
        momenta=momentum.reshape(geometry.shape),
        wavenumbers=wavenumbers[keep],
        excluded_wavenumbers=wavenumbers[~keep],
        rigid_body_projected=projected,
    )


@dataclasses.dataclass(frozen=True)
class BondStrain:
    """The most stretched or compressed bond of a sample relative to its reference."""

    atoms: tuple[int, int]
    reference_length: float  # Angstrom
    length: float  # Angstrom

    @property
    def strain(self) -> float:
        return abs(self.length - self.reference_length) / self.reference_length


def largest_bond_strain(
    atoms: tuple[str, ...], reference: np.ndarray, sample: np.ndarray
) -> BondStrain | None:
    """Largest relative length change of a bond of the reference geometry (both in bohr); None if no bonds."""
    reference_angstrom = reference.reshape(-1, 3) / BOHR_PER_ANGSTROM
    sample_angstrom = sample.reshape(-1, 3) / BOHR_PER_ANGSTROM
    neighbours = bonded_neighbours(atomic_numbers(atoms), reference_angstrom)
    worst = None
    for i, bonded in enumerate(neighbours):
        for j in (j for j in bonded if j > i):
            strain = BondStrain(
                (i, j),
                float(np.linalg.norm(reference_angstrom[i] - reference_angstrom[j])),
                float(np.linalg.norm(sample_angstrom[i] - sample_angstrom[j])),
            )
            if worst is None or strain.strain > worst.strain:
                worst = strain
    return worst
