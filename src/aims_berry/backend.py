"""Torch tensor conventions shared by every numerical kernel.

All dynamical quantities are ``torch.float64`` / ``torch.complex128`` tensors on one
simulation device.  NumPy appears only at boundaries (file I/O, JSON payloads, and
providers whose backends are NumPy-native); :func:`to_numpy` is the single exit.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
import torch

REAL = torch.float64
COMPLEX = torch.complex128
INDEX = torch.int64

_DEVICE = torch.device("cpu")


def set_device(device: str | torch.device | None) -> torch.device:
    """Select the default device for tensors created from non-tensor data."""
    global _DEVICE
    resolved = torch.device("cpu" if device is None else device)
    if resolved.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"device {resolved} requested but CUDA is unavailable")
        if resolved.index is None:
            resolved = torch.device("cuda", torch.cuda.current_device())
    _DEVICE = resolved
    return _DEVICE


def get_device() -> torch.device:
    return _DEVICE


def _target(value: Any, device: str | torch.device | None) -> torch.device:
    if device is not None:
        return torch.device(device)
    if isinstance(value, torch.Tensor):
        return value.device
    return _DEVICE


def _as(value: Any, dtype: torch.dtype, device: str | torch.device | None) -> torch.Tensor:
    target = _target(value, device)
    if isinstance(value, torch.Tensor):
        if dtype != COMPLEX and value.is_complex():
            raise TypeError("cannot convert a complex tensor to a real dtype")
        return value.to(device=target, dtype=dtype)
    array = np.asarray(value)
    if dtype != COMPLEX and np.iscomplexobj(array):
        raise TypeError("cannot convert complex data to a real dtype")
    return torch.as_tensor(array, dtype=dtype, device=target)


def real(value: Any, device: str | torch.device | None = None) -> torch.Tensor:
    return _as(value, REAL, device)


def cplx(value: Any, device: str | torch.device | None = None) -> torch.Tensor:
    return _as(value, COMPLEX, device)


def boolean(value: Any, device: str | torch.device | None = None) -> torch.Tensor:
    return _as(value, torch.bool, device)


def index(value: Any, device: str | torch.device | None = None) -> torch.Tensor:
    return _as(value, INDEX, device)


def to_numpy(value: Any) -> Any:
    """Return a host NumPy copy of a tensor; pass other values through ``np.asarray``."""
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def scalar(value: Any) -> float:
    return float(value.item() if isinstance(value, torch.Tensor) else value)


def vdot(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """``conj(left) . right`` over all elements, like :func:`numpy.vdot`."""
    return torch.sum(left.conj() * right) if left.is_complex() else torch.sum(left * right)


def hermitian_part(matrix: torch.Tensor) -> torch.Tensor:
    return 0.5 * (matrix + matrix.mH)


def polar(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Right polar decomposition ``A = U P`` (SciPy ``polar`` convention)."""
    left, values, right_h = torch.linalg.svd(matrix)
    unitary = left @ right_h
    positive = (right_h.mH * values.to(matrix.dtype)) @ right_h
    return unitary, positive


def logm_unitary(unitary: torch.Tensor) -> torch.Tensor:
    """Principal matrix logarithm of a (numerically) unitary matrix.

    A unitary matrix is normal, so its eigendecomposition is a valid functional
    calculus; inverting the eigenvector matrix (rather than taking its adjoint)
    keeps the result correct inside degenerate eigenspaces.
    """
    values, vectors = torch.linalg.eig(unitary.to(COMPLEX))
    logs = torch.log(values)
    return torch.linalg.solve(vectors.mT, (vectors * logs).mT).mT


def _cost_assignment_numpy(score: np.ndarray) -> np.ndarray:
    from scipy.optimize import linear_sum_assignment

    row, col = linear_sum_assignment(-score)
    return col[np.argsort(row)]


_PERMUTATIONS: dict[tuple[int, str], torch.Tensor] = {}


def maximum_assignment(score: torch.Tensor) -> torch.Tensor:
    """Permutation ``perm`` maximizing ``sum_i score[i, perm[i]]``.

    Electronic manifolds are small, so the exact optimum is found by enumerating
    permutations on the tensor's device.  Ties resolve to the lexicographically
    first permutation, which is the identity whenever it is optimal.
    """
    size = int(score.shape[0])
    if score.ndim != 2 or score.shape[1] != size:
        raise ValueError("assignment score must be square")
    if size > 8:
        return index(_cost_assignment_numpy(to_numpy(score)), device=score.device)
    key = (size, str(score.device))
    if key not in _PERMUTATIONS:
        _PERMUTATIONS[key] = torch.tensor(
            list(itertools.permutations(range(size))), dtype=INDEX, device=score.device
        )
    permutations = _PERMUTATIONS[key]
    rows = torch.arange(size, device=score.device)
    totals = score[rows, permutations].sum(dim=1)
    best = torch.max(totals)
    # First permutation within a few ulps of the optimum: deterministic ties.
    tolerance = 64 * torch.finfo(score.dtype).eps * torch.clamp(best.abs(), min=1.0)
    choice = int(torch.nonzero(totals >= best - tolerance)[0, 0])
    return permutations[choice].clone()


def angle_phase(value: torch.Tensor) -> torch.Tensor:
    """``exp(-i angle(value))``, with the NumPy ``angle(0) == 0`` convention."""
    return torch.exp(-1j * torch.angle(value))


PI = math.pi
