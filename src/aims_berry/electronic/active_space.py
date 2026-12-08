"""Geometry-aware active-space selection from semiempirical (ZDO) MO coefficients.

A CASCI active space given by MO indices is only valid at the geometry it was chosen
at whenever the orbitals of interest are not a contiguous frontier block: sigma
orbitals interleave with the pi orbitals and their order changes with the geometry.
The functions here pick the space by orbital *character* instead, at the geometry
of the calculation:

* every pi atom gets a local p_perp axis, the normal of the plane through its three
  bonded neighbours, which stays well defined however the molecule is twisted
  (a best-fit plane through a twisted fragment does not);
* the pi weight of MO ``i`` is ``sum_A (n_A . c_p(A, i))^2`` over the pi atoms
  ``A``, with ``c_p(A, i)`` the (px, py, pz) coefficients of atom ``A``.  This is a
  population because NDDO methods treat the AO basis as orthonormal (ZDO), so
  ``C^T C = 1`` without an overlap matrix;
* the space is the ``n_occupied`` occupied and ``n_virtual`` virtual MOs ranked by
  pi weight (``ranking="weight"``; the natural rule for a *complete* pi valence
  space, where the pi subspace has exactly that many occupied and virtual
  dimensions), or the pi MOs (weight >= ``min_weight``) closest to the Fermi level
  (``ranking="frontier"``; for a truncated pi space).

Coefficients use PySEQM's compact s,p layout: atoms sorted by descending atomic
number, (s, px, py, pz) per heavy atom and (s) per hydrogen.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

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


def default_pi_atoms(atomic_numbers: Sequence[int], neighbours: list[list[int]]) -> list[int]:
    """Heavy atoms with exactly three bonded neighbours (trigonal, sp2-like)."""
    return [a for a, z in enumerate(atomic_numbers) if int(z) > 1 and len(neighbours[a]) == 3]


def pi_axes(
    coordinates: np.ndarray, neighbours: list[list[int]], pi_atoms: Sequence[int]
) -> np.ndarray:
    """Unit p_perp axis of each pi atom: the normal of its three neighbours' plane."""
    xyz = np.asarray(coordinates, dtype=float)
    axes = []
    for atom in pi_atoms:
        bonded = neighbours[atom]
        if len(bonded) != 3:
            raise ValueError(
                f"pi atom {atom} has {len(bonded)} bonded neighbours; the local pi axis "
                "needs exactly three"
            )
        a, b, c = xyz[bonded]
        normal = np.cross(b - a, c - a)
        norm = np.linalg.norm(normal)
        if norm < 1.0e-8:
            raise ValueError(f"the neighbours of pi atom {atom} are collinear")
        axes.append(normal / norm)
    return np.array(axes).reshape(-1, 3)


def p_rows(atomic_numbers_sorted: Sequence[int]) -> list[list[int] | None]:
    """AO rows of (px, py, pz) per atom in PySEQM's compact s,p layout (None for H)."""
    rows: list[list[int] | None] = []
    start = 0
    for z in atomic_numbers_sorted:
        if int(z) == 1:
            rows.append(None)
            start += 1
        else:
            rows.append([start + 1, start + 2, start + 3])
            start += 4
    return rows


def pi_weights(
    mo_coefficients: np.ndarray,
    atomic_numbers_sorted: Sequence[int],
    axes: np.ndarray,
    pi_atoms_sorted: Sequence[int],
) -> np.ndarray:
    """Pi population of every MO on the pi atoms (sums to len(pi_atoms) over all MOs)."""
    C = np.asarray(mo_coefficients, dtype=float)
    rows = p_rows(atomic_numbers_sorted)
    n_ao = sum(1 if int(z) == 1 else 4 for z in atomic_numbers_sorted)
    if C.shape[0] != n_ao:
        raise ValueError(
            f"MO coefficients have {C.shape[0]} AO rows, the s,p layout needs {n_ao} "
            "(pi selection does not support d shells)"
        )
    weights = np.zeros(C.shape[1])
    for axis, atom in zip(axes, pi_atoms_sorted):
        if rows[atom] is None:
            raise ValueError("a hydrogen cannot be a pi atom")
        weights += (axis @ C[rows[atom]]) ** 2
    return weights


def pi_target_orbitals(
    atomic_numbers_sorted: Sequence[int], axes: np.ndarray, pi_atoms_sorted: Sequence[int]
) -> np.ndarray:
    """(n_ao, n_pi) local p_perp AOs, one per pi atom (orthonormal: distinct atoms)."""
    rows = p_rows(atomic_numbers_sorted)
    n_ao = sum(1 if int(z) == 1 else 4 for z in atomic_numbers_sorted)
    target = np.zeros((n_ao, len(pi_atoms_sorted)))
    for column, (axis, atom) in enumerate(zip(axes, pi_atoms_sorted)):
        if rows[atom] is None:
            raise ValueError("a hydrogen cannot be a pi atom")
        target[rows[atom], column] = axis
    return target


def avas_pi_orbitals(
    mo_coefficients: np.ndarray,
    n_occ: int,
    target: np.ndarray,
    n_occupied: int,
    n_virtual: int,
) -> tuple[np.ndarray, np.ndarray]:
    """AVAS pi orbitals: per block, the rotations with the largest pi population.

    The occupied and the virtual block are diagonalized separately in the projector
    onto the ``target`` p_perp AOs (Sayfutyarova et al., JCTC 13, 4063 (2017)); the
    leading ``n_occupied`` / ``n_virtual`` eigenvectors are the active orbitals.  They
    capture at least as much pi character as any choice of canonical MOs, which
    matters away from planarity, where sigma/pi mixing spreads the pi character
    over many canonical MOs.  Returns the (n_ao, n_occupied + n_virtual) orbitals and
    their pi populations (the eigenvalues).
    """
    C = np.asarray(mo_coefficients, dtype=float)
    orbitals, populations = [], []
    for block, count in ((slice(0, n_occ), n_occupied), (slice(n_occ, C.shape[1]), n_virtual)):
        projected = C[:, block].T @ target
        values, vectors = np.linalg.eigh(projected @ projected.T)
        keep = np.argsort(-values, kind="stable")[:count]
        orbitals.append(C[:, block] @ vectors[:, keep])
        populations.append(values[keep])
    return np.concatenate(orbitals, axis=1), np.concatenate(populations)


def select_pi_space(
    weights: np.ndarray,
    n_occ: int,
    n_occupied: int,
    n_virtual: int,
    *,
    ranking: str = "weight",
    min_weight: float = 0.5,
) -> list[int]:
    """Indices of the selected active MOs, ascending (occupied first)."""
    w = np.asarray(weights, dtype=float)
    occupied = np.arange(n_occ)
    virtual = np.arange(n_occ, w.size)
    if ranking == "weight":
        occ = occupied[np.argsort(-w[occupied], kind="stable")[:n_occupied]]
        vir = virtual[np.argsort(-w[virtual], kind="stable")[:n_virtual]]
    elif ranking == "frontier":
        occ = [i for i in occupied[::-1] if w[i] >= min_weight][:n_occupied]
        vir = [i for i in virtual if w[i] >= min_weight][:n_virtual]
        if len(occ) < n_occupied or len(vir) < n_virtual:
            raise ValueError(
                f"only {len(occ)} occupied / {len(vir)} virtual MOs reach pi weight "
                f"{min_weight}; need {n_occupied} / {n_virtual}"
            )
    else:
        raise ValueError("ranking must be 'weight' or 'frontier'")
    if len(occ) < n_occupied or len(vir) < n_virtual:
        raise ValueError("not enough occupied or virtual MOs for the requested space")
    return sorted(int(i) for i in occ) + sorted(int(i) for i in vir)
