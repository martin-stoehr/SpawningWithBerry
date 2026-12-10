"""Device placement and cross-device checkpoint restart."""

import numpy as np
import pytest
import torch

from aims_berry import CallableProvider, ProviderCapabilities, SimulationConfig, run
from aims_berry import backend as B
from aims_berry.config import (
    ConfigError,
    DynamicsConfig,
    ElectronicConfig,
    EnergyConfig,
    InitialConditionsConfig,
    OutputConfig,
    SpawningConfig,
    SystemConfig,
)
from aims_berry.simulation import SimulationRunner, restart_from_checkpoint


def localized_coupling_provider(request):
    coordinate = request.geometry[0, 0]
    coupling = 2.0 * np.exp(-((coordinate / 0.18) ** 2))
    nacs = np.zeros((2, 2, 1, 3), complex)
    nacs[1, 0, 0, 0] = coupling
    nacs[0, 1] = -nacs[1, 0].conj()
    return {
        "energies": np.array([0.0, 0.01]),
        "gradients": np.zeros((2, 1, 3)),
        "nacs": nacs,
    }


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _config(tmp_path, device):
    xyz = tmp_path / "h.xyz"
    momenta = tmp_path / "momenta.txt"
    xyz.write_text("1\nlocalized coupling\nH -0.6 0 0\n")
    momenta.write_text("185 0 0\n")
    return SimulationConfig(
        system=SystemConfig(
            geometry=xyz,
            units="bohr",
        ),
        initial_conditions=InitialConditionsConfig(
            state=1,
            method="file",
            momenta=momenta,
        ),
        electronic=ElectronicConfig(
            provider="custom",
            states=2,
            method="custom",
        ),
        dynamics=DynamicsConfig(
            time_step=1.0,
            simulation_time=12.0,
            coupling_mode="nac",
            device=device,
        ),
        spawning=SpawningConfig(
            threshold=0.03,
            population=0.05,
            cooldown=100.0,
            overlap_max=0.99,
            max_trajectories=2,
        ),
        energy=EnergyConfig(
            norm_tolerance=1e-4,
        ),
        output=OutputConfig(
            run_directory=tmp_path / "resumed",
            readable=False,
        ),
    )


def _provider():
    return CallableProvider(
        localized_coupling_provider, capabilities=ProviderCapabilities(nacs=True)
    )


def test_device_keyword_is_validated(tmp_path):
    with pytest.raises(ConfigError):
        _config(tmp_path, "tpu")
    assert _config(tmp_path, "cuda:1").dynamics.device == "cuda:1"


@pytest.mark.parametrize("first", DEVICES)
@pytest.mark.parametrize("second", DEVICES)
def test_restart_on_another_device_matches_uninterrupted_run(tmp_path, first, second):
    """Interrupt inside an open spawn window on one device and resume on another."""
    config = _config(tmp_path, first)
    runner = SimulationRunner(config, _provider())
    partial = runner.propagate(stop_after_step=5)
    assert partial.state.step == 5
    assert partial.state.amplitudes.device.type == first
    runner.close()

    resumed = restart_from_checkpoint(
        config.output.run_directory / "checkpoint", _provider(), device=second
    )
    assert resumed.state.amplitudes.device.type == second
    assert all(t.positions.device.type == second for t in resumed.state.trajectories)
    uninterrupted = run(
        config.with_changes(output={"run_directory": tmp_path / "uninterrupted"}), _provider()
    )
    assert [t.identifier for t in resumed.state.trajectories] == [
        t.identifier for t in uninterrupted.state.trajectories
    ]
    assert len(resumed.state.trajectories) == 2
    assert np.allclose(
        B.to_numpy(resumed.state.amplitudes),
        B.to_numpy(uninterrupted.state.amplitudes),
        atol=1e-12,
    )
    B.set_device("cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cpu_dynamics_with_gpu_electronic_structure(tmp_path):
    config = _config(tmp_path, "cpu")
    reference = run(config, _provider())
    split = run(
        config.with_changes(
            electronic={"device": "cuda"}, output={"run_directory": tmp_path / "split"}
        ),
        _provider(),
    )
    assert split.state.amplitudes.device.type == "cpu"
    assert np.allclose(
        B.to_numpy(split.state.amplitudes), B.to_numpy(reference.state.amplitudes), atol=1e-12
    )
    B.set_device("cpu")
