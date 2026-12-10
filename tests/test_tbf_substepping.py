"""Per-TBF adaptive substepping inside batched outer steps."""

import numpy as np
import pytest

from aims_berry import CallableProvider, ProviderCapabilities, SimulationConfig
from aims_berry import backend as B
from aims_berry.config import (
    DynamicsConfig,
    ElectronicConfig,
    InitialConditionsConfig,
    OutputConfig,
    SpawningConfig,
    SystemConfig,
)
from aims_berry.core import TrajectoryBasisFunction
from aims_berry.electronic.base import (
    ElectronicProperties,
    ElectronicStructureError,
    WavefunctionState,
)
from aims_berry.simulation import SimulationRunner

LIMIT = 0.004  # largest displacement the toy calculator accepts on the right


def make_calculator(calls):
    def calculate(request):
        x = np.asarray(request.geometry)
        calls.append(float(x[0, 0]))
        previous = request.previous.payload if request.previous is not None else None
        tbf = ElectronicProperties.GRADIENTS in request.properties  # centroids never fail
        if tbf and previous is not None and x[0, 0] > 0 and abs(x[0, 0] - previous[0, 0]) > LIMIT:
            raise ElectronicStructureError(
                "toy energy/gradient continuity failure", retryable=False
            )
        energies = np.array([0.5 * 0.02 * x[0, 0] ** 2, 0.1 + 0.5 * 0.02 * x[0, 0] ** 2])
        gradients = np.zeros((2, 1, 3))
        gradients[:, 0, 0] = 0.02 * x[0, 0]
        return {
            "energies": energies,
            "gradients": gradients,
            "nacs": np.zeros((2, 2, 1, 3), complex),
            "wavefunction": WavefunctionState(f"{x[0, 0]:.15f}", x.copy()),
        }

    return calculate


def _runner(tmp_path, substepping, calls):
    xyz = tmp_path / "h.xyz"
    xyz.write_text("1\ntoy\nH -1.0 0 0\n")
    config = SimulationConfig(
        system=SystemConfig(
            geometry=xyz,
            units="bohr",
        ),
        initial_conditions=InitialConditionsConfig(
            state=0,
        ),
        electronic=ElectronicConfig(
            provider="custom",
            states=2,
            method="custom",
        ),
        dynamics=DynamicsConfig(
            time_step=4.0,
            simulation_time=8.0,
            coupling_mode="nac",
            minimum_nuclear_time_step=0.25,
            nuclear_substepping=substepping,
        ),
        spawning=SpawningConfig(
            threshold=1e9,
        ),
        output=OutputConfig(
            readable=False,
            run_directory=tmp_path / substepping,
        ),
    )
    runner = SimulationRunner(
        config,
        CallableProvider(make_calculator(calls), capabilities=ProviderCapabilities(nacs=True)),
    )
    # A second TBF on the right, moving fast enough to need refined substeps there.
    left = runner.state.trajectories[0]
    left.momenta = B.real([[0.5, 0.0, 0.0]])
    right = TrajectoryBasisFunction(
        positions=[[1.0, 0.0, 0.0]],
        momenta=[[5.0, 0.0, 0.0]],
        widths=left.widths,
        masses=left.masses,
        state=0,
        label="right",
        identifier="right",
    )
    runner.state.add_trajectory(right, 0.0)
    return runner


def test_only_the_rough_tbf_is_refined(tmp_path):
    calls = []
    runner = _runner(tmp_path, "tbf", calls)
    result = runner.propagate()
    refinements = [e for e in result.events if e.get("kind") == "tbf_step_refinement"]
    global_refinements = [e for e in result.events if e.get("kind") == "nuclear_step_refinement"]
    assert refinements and not global_refinements
    assert {e["trajectory"] for e in refinements} == {"right"}
    assert result.state.quantum_time == pytest.approx(8.0)
    assert all(t.time == pytest.approx(8.0) for t in result.state.trajectories)
    # The left TBF needed one evaluation per outer step; refinement happened on the right.
    left_calls = [x for x in calls if x < -0.5]
    assert len(left_calls) == 1 + 2  # initial + one per outer step
    runner.close()


def test_global_mode_refines_the_whole_step_instead(tmp_path):
    calls = []
    runner = _runner(tmp_path, "global", calls)
    result = runner.propagate()
    assert any(e.get("kind") == "nuclear_step_refinement" for e in result.events)
    assert not any(e.get("kind") == "tbf_step_refinement" for e in result.events)
    runner.close()


def test_substepping_without_failures_matches_global_exactly(tmp_path):
    results = {}
    for mode in ("global", "tbf"):
        calls = []
        runner = _runner(tmp_path, mode, calls)
        runner.state.trajectories[1].momenta = B.real([[0.5, 0.0, 0.0]])
        results[mode] = runner.propagate()
        runner.close()
    for a, b in zip(results["global"].state.trajectories, results["tbf"].state.trajectories):
        assert np.array_equal(B.to_numpy(a.positions), B.to_numpy(b.positions))
        assert np.array_equal(B.to_numpy(a.momenta), B.to_numpy(b.momenta))
    assert np.array_equal(
        B.to_numpy(results["global"].state.amplitudes), B.to_numpy(results["tbf"].state.amplitudes)
    )


def test_exhausted_refinement_stops_without_global_retry(tmp_path):
    calls = []
    runner = _runner(tmp_path, "tbf", calls)
    runner.config = runner.config.with_changes(dynamics={"minimum_nuclear_time_step": 2.0})
    with pytest.raises(ElectronicStructureError, match="continuity failure") as caught:
        runner.propagate()
    assert getattr(caught.value, "refinement_exhausted", False)
    runner.close()
