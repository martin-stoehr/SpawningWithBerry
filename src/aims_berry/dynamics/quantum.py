"""Stable propagation in a nonorthogonal Gaussian basis."""

from __future__ import annotations

import dataclasses
import math

import torch

from .. import backend as B
from ..core import MatrixSet


@dataclasses.dataclass(frozen=True)
class QuantumStepResult:
    """Accepted coefficients and diagnostics for one outer nuclear interval."""

    amplitudes: torch.Tensor
    substeps: int
    norm_before: float
    norm_after_raw: float
    convergence_error: float
    metric_residual: float
    retained_overlap_eigenvalues: torch.Tensor


class QuantumPropagationError(RuntimeError):
    """Raised when adaptive coefficient propagation cannot satisfy its gates."""

    def __init__(self, message: str, result: QuantumStepResult) -> None:
        super().__init__(message)
        self.result = result


class MetricRegularizationError(torch.linalg.LinAlgError):
    """Every overlap eigenvalue fell below the regularization cutoff."""


def _retained_subspace(
    overlap: torch.Tensor, threshold: float
) -> tuple[torch.Tensor, torch.Tensor]:
    values, vectors = torch.linalg.eigh(B.hermitian_part(overlap))
    cutoff = threshold * max(float(values.max()), 1.0)
    keep = values > cutoff
    if not bool(torch.any(keep)):
        raise MetricRegularizationError("all overlap eigenvalues were removed by regularization")
    return vectors[:, keep], values[keep]


def regularized_metric(
    overlap: torch.Tensor, threshold: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    overlap = B.cplx(overlap)
    vectors, values = _retained_subspace(overlap, threshold)
    root = torch.sqrt(values).to(B.COMPLEX)
    s_half = (vectors * root) @ vectors.mH
    s_minus_half = (vectors / root) @ vectors.mH
    return s_half, s_minus_half, values


def _midpoint(start: MatrixSet, end: MatrixSet | None) -> MatrixSet:
    if end is None:
        return start
    if start.overlap.shape != end.overlap.shape:
        raise ValueError("start and end matrices must have the same shape")
    return MatrixSet(
        overlap=0.5 * (start.overlap + end.overlap),
        hamiltonian=0.5 * (start.hamiltonian + end.hamiltonian),
        sdot=0.5 * (start.sdot + end.sdot),
    )


def _reference_operator(matrices: MatrixSet, reference: str) -> torch.Tensor:
    """Operator whose Rayleigh quotient is removed as a global phase.

    ``hamiltonian``: ``H`` (frozen Gaussian phases, where the large electronic
    energy sits on the diagonal of ``H - i tau``).  ``effective``: ``H - i tau``
    itself; with Lagrangian phases its diagonal already vanishes, and removing
    ``<H>`` instead would reintroduce the electronic energy as a stiff shift.
    """
    if reference == "hamiltonian":
        return matrices.hamiltonian
    if reference == "effective":
        return matrices.hamiltonian - 1j * matrices.sdot
    raise ValueError("energy reference must be 'hamiltonian' or 'effective'")


def _energy_reference(
    coefficients: torch.Tensor, matrices: MatrixSet, reference: str = "hamiltonian"
) -> float:
    metric_norm0 = B.vdot(coefficients, matrices.overlap @ coefficients)
    operator = _reference_operator(matrices, reference)
    energy = B.vdot(coefficients, operator @ coefficients) / metric_norm0
    norm_value, energy_value = torch.stack((metric_norm0.abs(), energy.real)).tolist()
    if norm_value < 1.0e-14:
        raise ValueError("cannot propagate a zero-metric-norm coefficient vector")
    return energy_value


def _projected_cayley(
    midpoint: MatrixSet, dt: float, threshold: float, energy_reference: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (retained vectors, retained eigenvalues, projected Cayley transfer)."""
    effective = midpoint.hamiltonian - energy_reference * midpoint.overlap - 1j * midpoint.sdot
    vectors, values = _retained_subspace(midpoint.overlap, threshold)
    projected_s = torch.diag(values.to(B.COMPLEX))
    projected_k = vectors.mH @ effective @ vectors
    left = projected_s + 0.5j * dt * projected_k
    right = projected_s - 0.5j * dt * projected_k
    return vectors, values, torch.linalg.solve(left, right)


def _phase(energy_reference: float, dt: float) -> complex:
    return complex(math.cos(energy_reference * dt), -math.sin(energy_reference * dt))


def cayley_step(
    amplitudes: torch.Tensor,
    matrices: MatrixSet,
    dt: float,
    threshold: float = 1.0e-8,
    end_matrices: MatrixSet | None = None,
) -> torch.Tensor:
    """Generalized midpoint Crank--Nicolson for ``S c_dot + tau c = -i H c``.

    A scalar energy reference is removed before the rational step and restored as a
    global phase.  This is essential for molecular Hamiltonians: otherwise a large,
    physically irrelevant electronic-energy offset suppresses interstate transfer.
    ``MatrixSet.sdot`` is the full right-acting derivative ``tau``, not ``dS/dt``.
    """

    midpoint = _midpoint(matrices, end_matrices)
    coefficients = B.cplx(amplitudes, device=midpoint.overlap.device)
    energy_reference = _energy_reference(coefficients, midpoint)
    vectors, _values, transfer = _projected_cayley(midpoint, dt, threshold, energy_reference)
    propagated = transfer @ (vectors.mH @ coefficients)
    return _phase(energy_reference, dt) * (vectors @ propagated)


def _metric_unitary_cayley_step(
    amplitudes: torch.Tensor,
    start: MatrixSet,
    end: MatrixSet,
    dt: float,
    threshold: float,
) -> torch.Tensor:
    """Apply the endpoint-metric polar factor of a generalized Cayley map.

    For ``tau + tau**H = dS/dt`` the exact coefficient propagator is an
    isometry from the start metric to the end metric.  Finite midpoint steps
    only satisfy that identity approximately.  Taking the polar factor of the
    *linear propagator* enforces the equation's metric-unitary structure for
    every coefficient vector; this is not amplitude-dependent renormalization.

    If regularization removes a direction, the rectangular/rank-deficient map
    cannot be made unitary.  In that case retain the raw projected result so the
    norm gate can reject it and try the next regularization threshold.
    """

    midpoint = _midpoint(start, end)
    coefficients = B.cplx(amplitudes, device=midpoint.overlap.device)
    energy_reference = _energy_reference(coefficients, midpoint)
    vectors, values, transfer = _projected_cayley(midpoint, dt, threshold, energy_reference)
    raw_map = _phase(energy_reference, dt) * (vectors @ transfer @ vectors.mH)

    dimension = start.overlap.shape[0]
    start_values = _retained_subspace(start.overlap, threshold)[1]
    end_values = _retained_subspace(end.overlap, threshold)[1]
    if len(values) != dimension or len(start_values) != dimension or len(end_values) != dimension:
        return raw_map @ coefficients

    # Cholesky coordinates avoid the extra eigendecomposition reconstruction
    # error of symmetric square roots: S=L L**H and y=L**H c.
    start_cholesky = torch.linalg.cholesky(B.hermitian_part(start.overlap))
    end_cholesky = torch.linalg.cholesky(B.hermitian_part(end.overlap))
    identity = torch.eye(dimension, dtype=B.COMPLEX, device=coefficients.device)
    start_inverse_adjoint = torch.linalg.solve(start_cholesky.mH, identity)
    end_inverse_adjoint = torch.linalg.solve(end_cholesky.mH, identity)
    whitened = end_cholesky.mH @ raw_map @ start_inverse_adjoint
    left_vectors, _singular_values, right_vectors = torch.linalg.svd(whitened)
    unitary = left_vectors @ right_vectors
    corrected_map = end_inverse_adjoint @ unitary @ start_cholesky.mH
    return corrected_map @ coefficients


def _interpolated_metric_matrices(
    start: MatrixSet,
    end: MatrixSet,
    dt: float,
    fraction: float,
) -> MatrixSet:
    """Interpolate endpoints while enforcing ``tau + tau**H == dS/dt``."""

    overlap = (1.0 - fraction) * start.overlap + fraction * end.overlap
    hamiltonian = (1.0 - fraction) * start.hamiltonian + fraction * end.hamiltonian
    raw_tau = (1.0 - fraction) * start.sdot + fraction * end.sdot
    metric_derivative = (end.overlap - start.overlap) / dt
    tau = 0.5 * (raw_tau - raw_tau.mH) + 0.5 * metric_derivative
    return MatrixSet(overlap, hamiltonian, tau)


def _retained_counts(values: torch.Tensor, threshold: float) -> torch.Tensor:
    """Number of retained eigenvalues per batch entry (``values`` ascending)."""
    cutoff = threshold * torch.clamp(values[..., -1], min=1.0)
    return (values > cutoff[..., None]).sum(dim=-1)


@dataclasses.dataclass(frozen=True)
class GaussianPhases:
    """Per-TBF Gaussian phases and their rates at the two ends of an interval."""

    start: torch.Tensor
    end: torch.Tensor
    start_rate: torch.Tensor
    end_rate: torch.Tensor

    def at(self, fractions: torch.Tensor, dt: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Cubic Hermite ``gamma(t)`` and ``gamma_dot(t)`` at interval fractions, (K, N)."""
        s = fractions.reshape(-1, 1)
        h00, h10 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s
        h01, h11 = -2 * s**3 + 3 * s**2, s**3 - s**2
        gamma = (
            h00 * self.start
            + h10 * dt * self.start_rate
            + h01 * self.end
            + h11 * dt * self.end_rate
        )
        d00, d10 = 6 * s**2 - 6 * s, 3 * s**2 - 4 * s + 1
        d01, d11 = -6 * s**2 + 6 * s, 3 * s**2 - 2 * s
        rate = (
            (d00 * self.start + d01 * self.end) / dt + d10 * self.start_rate + d11 * self.end_rate
        )
        return gamma, rate


def _to_frozen_gauge(matrices: MatrixSet, gamma: torch.Tensor, rate: torch.Tensor):
    """(S~, H~, tau~) of the same basis with its Gaussian phases removed.

    With ``Phi = diag(exp(i gamma))``: ``S = Phi^H S~ Phi`` (same for H) and
    ``tau = Phi^H (tau~ + i S~ diag(gamma_dot)) Phi``.
    """
    phi = torch.exp(1j * gamma)
    rotate = phi[:, None] * phi.conj()[None, :]
    overlap = matrices.overlap * rotate
    return (
        overlap,
        matrices.hamiltonian * rotate,
        matrices.sdot * rotate - 1j * overlap * rate[None, :],
    )


class _RefinementLevel:
    """All coefficient-independent work for ``substeps`` interpolated Cayley steps.

    Interpolated node and midpoint matrices, their eigendecompositions, and the
    node Cholesky factors are formed as batched tensors.  Only the energy
    reference and the Cayley solve depend on the coefficients and remain
    sequential.  Arithmetic follows :func:`_metric_unitary_cayley_step` applied to
    :func:`_interpolated_metric_matrices` nodes.
    """

    def __init__(
        self,
        start: MatrixSet,
        end: MatrixSet,
        dt: float,
        substeps: int,
        threshold: float,
        reference: str = "hamiltonian",
        phases: GaussianPhases | None = None,
    ):
        self.reference = reference
        device = start.overlap.device
        fractions = (torch.arange(substeps + 1, dtype=B.REAL, device=device) / substeps)[
            :, None, None
        ]
        weights = 1.0 - fractions
        if phases is None:
            s0, h0, t0 = start.overlap, start.hamiltonian, start.sdot
            s1, h1, t1 = end.overlap, end.hamiltonian, end.sdot
        else:
            # Interpolate the smooth phase-free matrices, as frozen phases would,
            # then re-attach the (Hermite-interpolated) phases at every node.
            s0, h0, t0 = _to_frozen_gauge(start, phases.start, phases.start_rate)
            s1, h1, t1 = _to_frozen_gauge(end, phases.end, phases.end_rate)
        overlap = weights * s0 + fractions * s1
        hamiltonian = weights * h0 + fractions * h1
        raw_tau = weights * t0 + fractions * t1
        metric_derivative = (s1 - s0) / dt
        tau = 0.5 * (raw_tau - raw_tau.mH) + 0.5 * metric_derivative
        if phases is not None:
            gamma, rate = phases.at(fractions, dt)
            phi = torch.exp(1j * gamma)  # (K, N)
            rotate = phi.conj()[:, :, None] * phi[:, None, :]  # Phi^H M Phi
            tau = (tau + 1j * overlap * rate[:, None, :]) * rotate
            overlap = overlap * rotate
            hamiltonian = hamiltonian * rotate
        self.dt = dt / substeps
        self.substeps = substeps
        self.threshold = threshold
        self.mid_overlap = 0.5 * (overlap[:-1] + overlap[1:])
        self.mid_hamiltonian = 0.5 * (hamiltonian[:-1] + hamiltonian[1:])
        self.mid_tau = 0.5 * (tau[:-1] + tau[1:])
        self.mid_values, self.mid_vectors = torch.linalg.eigh(B.hermitian_part(self.mid_overlap))
        node_metric = B.hermitian_part(overlap)
        node_values = torch.linalg.eigvalsh(node_metric)
        dimension = overlap.shape[-1]
        mid_counts = _retained_counts(self.mid_values, threshold)
        node_counts = _retained_counts(node_values, threshold)
        full = (
            (mid_counts == dimension)
            & (node_counts[:-1] == dimension)
            & (node_counts[1:] == dimension)
        )
        self.full_rank = full.tolist()
        self.mid_counts = mid_counts.tolist()
        self.node_cholesky = None
        self.node_inverse_adjoint = None
        if any(self.full_rank):
            cholesky, info = torch.linalg.cholesky_ex(node_metric)
            identity = torch.eye(dimension, dtype=B.COMPLEX, device=device).expand_as(cholesky)
            self.node_cholesky = cholesky
            self.node_inverse_adjoint = torch.linalg.solve(cholesky.mH, identity)
            if bool(torch.any(info != 0)):
                failed = (info != 0).tolist()
                self.full_rank = [
                    ok and not failed[k] and not failed[k + 1]
                    for k, ok in enumerate(self.full_rank)
                ]

    def step(self, coefficients: torch.Tensor, index: int) -> torch.Tensor:
        overlap = self.mid_overlap[index]
        hamiltonian = self.mid_hamiltonian[index]
        dt = self.dt
        metric_norm0 = B.vdot(coefficients, overlap @ coefficients)
        operator = (
            hamiltonian
            if self.reference == "hamiltonian"
            else hamiltonian - 1j * self.mid_tau[index]
        )
        energy = (B.vdot(coefficients, operator @ coefficients) / metric_norm0).real
        effective = hamiltonian - energy * overlap - 1j * self.mid_tau[index]
        count = self.mid_counts[index]
        if count == 0:
            raise MetricRegularizationError(
                "all overlap eigenvalues were removed by regularization"
            )
        vectors = self.mid_vectors[index][:, -count:]
        values = self.mid_values[index][-count:]
        projected_s = torch.diag(values.to(B.COMPLEX))
        projected_k = vectors.mH @ effective @ vectors
        transfer = torch.linalg.solve(
            projected_s + 0.5j * dt * projected_k, projected_s - 0.5j * dt * projected_k
        )
        phase = torch.exp(-1j * energy * dt)
        raw_map = phase * (vectors @ transfer @ vectors.mH)
        if not self.full_rank[index]:
            return raw_map @ coefficients
        whitened = self.node_cholesky[index + 1].mH @ raw_map @ self.node_inverse_adjoint[index]
        left_vectors, _singular_values, right_vectors = torch.linalg.svd(whitened)
        corrected_map = (
            self.node_inverse_adjoint[index + 1]
            @ (left_vectors @ right_vectors)
            @ self.node_cholesky[index].mH
        )
        return corrected_map @ coefficients


def _phase_aligned_metric_error(
    coarse: torch.Tensor,
    fine: torch.Tensor,
    overlap: torch.Tensor,
) -> float:
    overlap = B.cplx(overlap, device=fine.device)
    inner = B.vdot(coarse, overlap @ fine)
    magnitude = float(inner.abs())
    if magnitude < 1.0e-15:
        return float("inf")
    aligned_coarse = coarse * (inner / magnitude)
    difference = fine - aligned_coarse
    return math.sqrt(max(metric_norm(difference, overlap), 0.0))


def adaptive_cayley_step(
    amplitudes: torch.Tensor,
    start: MatrixSet,
    end: MatrixSet,
    dt: float,
    *,
    threshold: float = 1.0e-8,
    convergence_tolerance: float = 1.0e-6,
    norm_tolerance: float = 1.0e-10,
    min_time_step: float | None = None,
    energy_reference: str = "hamiltonian",
    phases: GaussianPhases | None = None,
) -> QuantumStepResult:
    """Adaptively converge generalized Cayley propagation between endpoints.

    Refinement changes only the coefficient solve and requests no midpoint
    electronic evaluations.  Material norm drift is rejected, never hidden by
    unconditional normalization.

    ``phases`` (moving Gaussian phases) makes the interpolation phase-aware: the
    endpoint matrices are interpolated without their rapidly rotating phase factors,
    which are restored exactly at every substep node.
    """

    if dt <= 0:
        raise ValueError("dt must be positive")
    if convergence_tolerance <= 0 or norm_tolerance <= 0:
        raise ValueError("adaptive tolerances must be positive")
    floor = dt / 4096.0 if min_time_step is None else float(min_time_step)
    if floor <= 0:
        raise ValueError("min_time_step must be positive")
    # A simulation endpoint can leave an interval a few ulps shorter than the
    # configured absolute floor.  Treat that residual as its own interval with
    # the normal relative refinement budget; using floor=dt would permit no
    # fine solution against which to test the first Cayley map.
    if floor > dt:
        floor = dt / 4096.0
    maximum = max(1, math.floor(dt / floor + 1.0e-12))
    maximum_power = 1 << math.floor(math.log2(maximum))

    coefficients = B.cplx(amplitudes, device=start.overlap.device)
    norm_before = metric_norm(coefficients, start.overlap)
    if norm_before <= 0:
        raise ValueError("cannot propagate a non-positive metric norm")
    if phases is None:
        s0, t0, s1, t1 = start.overlap, start.sdot, end.overlap, end.sdot
    else:
        s0, _h0, t0 = _to_frozen_gauge(start, phases.start, phases.start_rate)
        s1, _h1, t1 = _to_frozen_gauge(end, phases.end, phases.end_rate)
    raw_mid_tau = 0.5 * (t0 + t1)
    metric_derivative = (s1 - s0) / dt
    metric_residual = float(torch.max(torch.abs(metric_derivative - raw_mid_tau - raw_mid_tau.mH)))
    retained = _retained_subspace(end.overlap, threshold)[1]

    previous: torch.Tensor | None = None
    last: QuantumStepResult | None = None
    substeps = 1
    _energy_reference(coefficients, start, energy_reference)  # rejects zero metric norm
    while substeps <= maximum_power:
        propagated = coefficients.clone()
        level = _RefinementLevel(start, end, dt, substeps, threshold, energy_reference, phases)
        for index in range(substeps):
            propagated = level.step(propagated, index)
        norm_after = metric_norm(propagated, end.overlap)
        convergence_error = (
            float("inf")
            if previous is None
            else _phase_aligned_metric_error(previous, propagated, end.overlap)
        )
        last = QuantumStepResult(
            amplitudes=propagated,
            substeps=substeps,
            norm_before=norm_before,
            norm_after_raw=norm_after,
            convergence_error=convergence_error,
            metric_residual=metric_residual,
            retained_overlap_eigenvalues=retained.clone(),
        )
        if (
            previous is not None
            and convergence_error <= convergence_tolerance
            and abs(norm_after - norm_before) <= norm_tolerance
        ):
            # Preserve the raw accepted solution.  A material norm error is a
            # propagation failure; rescaling would conceal its accumulation and
            # make the recorded populations look better than the actual solve.
            return last
        previous = propagated
        substeps *= 2

    assert last is not None
    raise QuantumPropagationError(
        "adaptive quantum propagation failed: "
        f"substeps={last.substeps}, convergence_error={last.convergence_error}, "
        f"norm_before={last.norm_before}, norm_after={last.norm_after_raw}, "
        f"metric_residual={last.metric_residual}",
        last,
    )


def rk45_step(
    amplitudes: torch.Tensor,
    matrices: MatrixSet,
    dt: float,
    threshold: float = 1.0e-8,
    end_matrices: MatrixSet | None = None,
    energy_reference: str = "hamiltonian",
    phases: GaussianPhases | None = None,
) -> torch.Tensor:
    """Propagate with the frozen midpoint generator ``-i S^{-1} (H - E_ref S - i tau)``.

    The generator is constant over the interval, so the exact flow is its matrix
    exponential; this replaces the former adaptive Runge--Kutta (RK45) quadrature of
    the same linear ODE (``rtol=1e-9``) with its exact solution.
    """
    if phases is not None and end_matrices is not None:
        # Average the phase-free matrices, then attach the midpoint phases.
        s0, h0, t0 = _to_frozen_gauge(matrices, phases.start, phases.start_rate)
        s1, h1, t1 = _to_frozen_gauge(end_matrices, phases.end, phases.end_rate)
        half = torch.tensor([0.5], dtype=B.REAL, device=s0.device)
        gamma, rate = phases.at(half, dt)
        phi = torch.exp(1j * gamma[0])
        rotate = phi.conj()[:, None] * phi[None, :]
        overlap = 0.5 * (s0 + s1)
        midpoint = MatrixSet(
            overlap * rotate,
            0.5 * (h0 + h1) * rotate,
            (0.5 * (t0 + t1) + 1j * overlap * rate[0][None, :]) * rotate,
        )
    else:
        midpoint = _midpoint(matrices, end_matrices)
    coefficients = B.cplx(amplitudes, device=midpoint.overlap.device)
    energy_reference = _energy_reference(coefficients, midpoint, energy_reference)
    _, s_minus_half, _ = regularized_metric(midpoint.overlap, threshold)
    sinv = s_minus_half @ s_minus_half
    effective = midpoint.hamiltonian - energy_reference * midpoint.overlap - 1j * midpoint.sdot
    generator = -1j * sinv @ effective
    propagated = torch.linalg.matrix_exp(dt * generator) @ coefficients
    return _phase(energy_reference, dt) * propagated


def metric_norm(amplitudes: torch.Tensor, overlap: torch.Tensor) -> float:
    amplitudes = B.cplx(amplitudes)
    overlap = B.cplx(overlap, device=amplitudes.device)
    return float(B.vdot(amplitudes, overlap @ amplitudes).real)


def normalize(amplitudes: torch.Tensor, overlap: torch.Tensor) -> torch.Tensor:
    amplitudes = B.cplx(amplitudes)
    norm = metric_norm(amplitudes, overlap)
    if norm <= 0:
        raise ValueError("non-positive wavefunction norm")
    return amplitudes / math.sqrt(norm)
