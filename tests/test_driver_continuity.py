"""The dynamics driver's continuity checks (``continuity`` section), run on every provider's
results: root overlaps, provider-reported violations, and the energy/gradient residual."""

import itertools

import numpy as np
import pytest

from aims_berry import CallableProvider, SimulationConfig, run
from aims_berry.config import (
    ContinuityConfig,
    DynamicsConfig,
    ElectronicConfig,
    InitialConditionsConfig,
    OutputConfig,
    SpawningConfig,
    SystemConfig,
)
from aims_berry.electronic.base import ElectronicStructureError, WavefunctionState
from aims_berry.simulation import SimulationRunner

_IDS = itertools.count()


def _config(tmp_path, time_step=4.0, **continuity):
    xyz = tmp_path / "h.xyz"
    xyz.write_text("1\ncontinuity\nH 0.3 0 0\n")
    return SimulationConfig(
        system=SystemConfig(geometry=xyz, units="bohr"),
        initial_conditions=InitialConditionsConfig(state=0),
        electronic=ElectronicConfig(provider="custom", states=1, method="custom"),
        continuity=ContinuityConfig(**continuity),
        dynamics=DynamicsConfig(
            time_step=time_step, simulation_time=2 * time_step, minimum_nuclear_time_step=1.0
        ),
        spawning=SpawningConfig(threshold=1e9),
        output=OutputConfig(run_directory=tmp_path / "run"),
    )


def _provider(scale=1.0, **metadata):
    """A harmonic surface whose gradient is ``scale`` times the true one (scale 1: consistent)."""

    def evaluate(request):
        geometry = np.asarray(request.geometry)
        return {
            "energies": np.asarray([0.5 * geometry[0, 0] ** 2]),
            "gradients": scale * geometry[None, :, :] * np.asarray([1.0, 0.0, 0.0]),
            "wavefunction": WavefunctionState(f"wf-{next(_IDS)}"),
            "metadata": {"provider": "toy", **metadata},
        }

    return CallableProvider(evaluate)


def _step(runner, displacement=0.2):
    trajectory = runner.state.trajectories[0]
    first = runner._evaluate(trajectory.positions, 0, 0.0)
    moved = trajectory.positions.clone()
    moved[0, 0] += displacement
    return runner._evaluate(moved, 0, 1.0, first.wavefunction)


def test_a_consistent_step_passes_and_reports_its_residual(tmp_path):
    runner = SimulationRunner(_config(tmp_path, energy_gradient_tolerance=1e-8), _provider())
    result = _step(runner)
    # Trapezoidal integration of a linear gradient is exact.
    assert abs(result.metadata["energy_gradient_residuals"][0]) < 1e-12
    runner.close()


def test_an_inconsistent_gradient_fails_the_energy_gradient_check(tmp_path):
    hint = "the toy surface was swapped"
    provider = _provider(
        scale=1.5, provider_events=[{"kind": "toy_change", "continuity_hint": hint}]
    )
    runner = SimulationRunner(_config(tmp_path, energy_gradient_tolerance=1e-4), provider)
    with pytest.raises(ElectronicStructureError, match="toy energy/gradient continuity failure"):
        try:
            _step(runner)
        except ElectronicStructureError as error:
            assert not error.retryable and str(error).endswith(f"; {hint}")
            assert SimulationRunner._is_refinable_electronic_failure(error)
            raise
    runner.close()

    recording = SimulationRunner(
        _config(tmp_path, energy_gradient_tolerance=1e-4, policy="record"), provider
    )
    result = _step(recording)
    residual = result.metadata["energy_gradient_residuals"][0]
    # E(0.5) - E(0.3) - 0.5 * 1.5 * (0.3 + 0.5) * 0.2 = 0.08 - 0.12
    assert residual == pytest.approx(-0.04)
    (warning,) = [e for e in recording.state.events if e["kind"] == "electronic_continuity_warning"]
    assert warning["continuity_kind"] == "energy_gradient_residual"
    # The toy reports its event at every call; the first had no previous step to compare with.
    first, second = [e for e in recording.state.events if e["kind"] == "toy_change"]
    assert first["energy_gradient_residuals"] is None
    assert second["energy_gradient_residuals"] == [pytest.approx(-0.04)]
    recording.close()


def test_root_overlaps_and_provider_violations_are_checked_by_the_driver(tmp_path):
    provider = _provider(ci_root_diagonal_overlaps=[0.2], root_assignment_suggestion=[0])
    runner = SimulationRunner(_config(tmp_path, ci_root_overlap_min=0.7), provider)
    with pytest.raises(ElectronicStructureError, match=r"CI-root continuity failure.*0\.2"):
        _step(runner)
    # No previous step: nothing to compare against.
    runner._evaluate(runner.state.trajectories[0].positions, 0, 0.0)
    runner.close()

    violation = {"kind": "toy_overlap", "value": 0.1, "message": "toy active-space failure"}
    runner = SimulationRunner(_config(tmp_path), _provider(continuity_violations=[violation]))
    with pytest.raises(ElectronicStructureError, match="toy active-space failure"):
        _step(runner)
    runner.close()


def test_a_restarted_basis_function_is_checked_against_its_restored_step(tmp_path):
    runner = SimulationRunner(_config(tmp_path, energy_gradient_tolerance=1e-4), _provider(1.5))
    trajectory = runner.state.trajectories[0]
    trajectory.electronic = runner._evaluate(trajectory.positions, 0, 0.0)
    trajectory.previous_wavefunction = WavefunctionState(
        trajectory.electronic.wavefunction.identifier
    )
    runner.continuity_references.clear()  # as after loading a checkpoint
    moved = trajectory.positions.clone()
    moved[0, 0] += 0.2
    with pytest.raises(ElectronicStructureError, match="energy/gradient continuity failure"):
        runner._evaluate(moved, 0, 1.0, trajectory.previous_wavefunction)
    runner.close()


def test_failed_checks_refine_the_nuclear_step(tmp_path):
    """A slightly wrong gradient: the residual scales as dt^2, so smaller steps pass."""
    # An H atom from rest moves ~0.13 bohr in 40 au: residual ~2e-3 Eh, ~1e-4 at a quarter step.
    config = _config(tmp_path, time_step=40.0, energy_gradient_tolerance=2e-4)
    result = run(config, _provider(scale=1.05))
    refinements = [e for e in result.events if e["kind"] == "tbf_step_refinement"]
    assert refinements
    assert all("energy/gradient continuity failure" in e["reason"] for e in refinements)
    assert result.state.quantum_time == pytest.approx(80.0)
