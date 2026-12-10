"""Thread-transport ensembles: shared batches, unchanged member trajectories."""

import threading

import numpy as np
import pytest

from aims_berry import CallableProvider, ProviderCapabilities, SimulationConfig, run
from aims_berry import backend as B
from aims_berry.config import (
    DynamicsConfig,
    ElectronicConfig,
    EnergyConfig,
    InitialConditionsConfig,
    OutputConfig,
    SpawningConfig,
    SystemConfig,
)
from aims_berry.electronic.base import BaseProvider, ElectronicStructureError
from aims_berry.ensemble import member_configs, run_ensemble


def localized_coupling(request):
    coordinate = request.geometry[0, 0]
    coupling = 2.0 * np.exp(-((coordinate / 0.18) ** 2))
    nacs = np.zeros((2, 2, 1, 3), complex)
    nacs[1, 0, 0, 0] = coupling
    nacs[0, 1] = -nacs[1, 0].conj()
    return {"energies": np.array([0.0, 0.01]), "gradients": np.zeros((2, 1, 3)), "nacs": nacs}


class CountingProvider(BaseProvider):
    """Batched toy provider that records its batch sizes and the calling thread."""

    capabilities = ProviderCapabilities(nacs=True)

    def __init__(self, fail_at=None):
        self.inner = CallableProvider(localized_coupling, capabilities=self.capabilities)
        self.sizes, self.threads, self.fail_at = [], set(), fail_at

    def evaluate(self, request):
        if self.fail_at is not None and float(request.geometry[0, 0]) > self.fail_at:
            raise ElectronicStructureError("toy hard failure", retryable=False)
        return self.inner.evaluate(request)

    def evaluate_batch(self, requests, *, return_exceptions=False):
        self.sizes.append(len(requests))
        self.threads.add(threading.current_thread().name)
        return super().evaluate_batch(requests, return_exceptions=return_exceptions)


def _base(tmp_path):
    xyz = tmp_path / "h.xyz"
    xyz.write_text("1\nlocalized coupling\nH -0.6 0 0\n")
    return SimulationConfig(
        system=SystemConfig(
            geometry=xyz,
            units="bohr",
        ),
        initial_conditions=InitialConditionsConfig(
            state=1,
            method="wigner",
            hessian=_hessian(tmp_path),
            hessian_units="hartree/bohr^2",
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
            readable=False,
            run_directory=tmp_path / "ensemble",
        ),
    )


def _hessian(tmp_path):
    path = tmp_path / "hessian.txt"
    np.savetxt(path, np.diag([0.02, 0.02, 0.02]))
    return path


def test_members_share_batches_and_match_solo_runs(tmp_path):
    configs = member_configs(_base(tmp_path), seeds=[3, 4, 5])
    provider = CountingProvider()
    ensemble = run_ensemble(configs, provider, max_wait=5.0)
    assert not ensemble.failed
    assert provider.threads == {"aims-batching-dispatcher"}
    assert max(ensemble.members_per_call) == 3  # all three members in one call
    assert max(ensemble.requests_per_call) >= 3
    for config, result in zip(configs, ensemble.results):
        solo = run(
            config.with_changes(
                output={
                    "run_directory": config.output.run_directory.with_name(
                        "solo-" + config.output.run_directory.name
                    )
                }
            ),
            CountingProvider(),
        )
        assert [t.identifier for t in result.state.trajectories] == [
            t.identifier for t in solo.state.trajectories
        ]
        assert np.array_equal(
            B.to_numpy(result.state.amplitudes), B.to_numpy(solo.state.amplitudes)
        )
        for a, b in zip(result.state.trajectories, solo.state.trajectories):
            assert np.array_equal(B.to_numpy(a.positions), B.to_numpy(b.positions))


def test_a_failing_member_does_not_stop_the_others(tmp_path):
    configs = member_configs(_base(tmp_path), seeds=[3, 4])
    configs[1] = configs[1].with_changes(
        system={"geometry": configs[1].system.geometry}
    )  # same start, distinct seed
    provider = CountingProvider(fail_at=-0.45)
    ensemble = run_ensemble(configs, provider, max_wait=5.0)
    # The toy failure triggers for any member reaching x > -0.45; both are reported, none hangs.
    for value in ensemble.results:
        assert isinstance(
            value, ElectronicStructureError
        ) or value.state.quantum_time == pytest.approx(12.0)


def test_ensemble_restart_continues_every_member(tmp_path):
    configs = member_configs(
        _base(tmp_path).with_changes(dynamics={"simulation_time": 6.0}), seeds=[3, 4]
    )
    first = run_ensemble(configs, CountingProvider(), max_wait=5.0)
    assert not first.failed
    extended = [c.with_changes(dynamics={"simulation_time": 12.0}) for c in configs]
    resumed = run_ensemble(extended, CountingProvider(), max_wait=5.0, restart=True)
    assert not resumed.failed
    assert all(r.state.quantum_time == pytest.approx(12.0) for r in resumed.results)


def test_serial_transport_matches_threads(tmp_path):
    configs = member_configs(_base(tmp_path), seeds=[3, 4])
    threaded = run_ensemble(configs, CountingProvider(), max_wait=5.0)
    serial_configs = member_configs(_base(tmp_path), seeds=[3, 4], root=tmp_path / "serial")
    serial = run_ensemble(serial_configs, CountingProvider(), transport="serial")
    for a, b in zip(threaded.results, serial.results):
        assert np.array_equal(B.to_numpy(a.state.amplitudes), B.to_numpy(b.state.amplitudes))


def test_unknown_transport_is_rejected(tmp_path):
    with pytest.raises(NotImplementedError):
        run_ensemble(
            member_configs(_base(tmp_path), seeds=[1]), CountingProvider(), transport="mpi"
        )


def test_input_file_and_script_interfaces(tmp_path):
    from aims_berry import load_config
    from aims_berry.cli import main
    from aims_berry.config import (
        ConfigError,
        parse_seeds,
    )

    assert parse_seeds("3:6") == (3, 4, 5)
    assert parse_seeds(["1,4", "7:9"]) == (1, 4, 7, 8)
    (tmp_path / "h.xyz").write_text("1\nlocalized coupling\nH -0.6 0 0\n")
    np.savetxt(tmp_path / "hessian.txt", np.diag([0.02, 0.02, 0.02]))
    calculator = tmp_path / "toy.py"
    calculator.write_text(
        "import numpy as np\n"
        "from aims_berry import CallableProvider, ProviderCapabilities\n"
        "def calc(request):\n"
        "    nacs = np.zeros((2, 2, 1, 3), complex)\n"
        "    return {'energies': np.array([0.0, 0.01]), 'gradients': np.zeros((2, 1, 3)), 'nacs': nacs}\n"
        "def make(config):\n"
        "    return CallableProvider(calc, capabilities=ProviderCapabilities(nacs=True))\n"
    )
    (tmp_path / "aims.in").write_text(
        "provider custom\nprovider_option factory toy:make\ngeometry h.xyz\ngeometry_units bohr\n"
        "num_states 2\ninitial_state 1\ntime_step 1.0 au\nsimulation_time 3.0 au\n"
        "initial_condition wigner\nhessian hessian.txt\nhessian_units hartree/bohr^2\n"
        "electronic_method custom\n"
        "write_readable false\nrun_directory runs\n"
        "ensemble_seeds 5:8\nensemble_transport threads\nensemble_max_wait 2.5\n"
    )
    config = load_config(tmp_path / "aims.in")
    assert config.ensemble.seeds == (5, 6, 7) and config.ensemble.max_wait == 2.5
    scripted = run_ensemble(tmp_path / "aims.in")  # script interface: path or config
    assert not scripted.failed and len(scripted.results) == 3
    assert {r.run_directory.name for r in scripted.results} == {"seed-5", "seed-6", "seed-7"}
    assert main(["run", str(tmp_path / "aims.in")]) == 0  # `aims-berry run` on an ensemble input
    assert (
        main(["ensemble", str(tmp_path / "aims.in"), "--seeds", "9", "--transport", "serial"]) == 0
    )
    assert (tmp_path / "runs" / "seed-9" / "simulation.h5").is_file()
    with pytest.raises(ConfigError):
        (tmp_path / "bad.in").write_text(
            (tmp_path / "aims.in").read_text() + "ensemble_seeds 1,1\n"
        )
        load_config(tmp_path / "bad.in")


def test_process_transport_matches_threads_with_bounded_workers(tmp_path):
    configs = member_configs(_base(tmp_path), seeds=[3, 4, 5, 6, 7], root=tmp_path / "threads")
    threaded = run_ensemble(configs, CountingProvider(), max_wait=5.0)
    process_configs = member_configs(
        _base(tmp_path), seeds=[3, 4, 5, 6, 7], root=tmp_path / "processes"
    )
    provider = CountingProvider()
    processed = run_ensemble(
        process_configs,
        provider,
        transport="processes",
        max_wait=5.0,
        cpu_workers=2,
        member_threads=1,
        server_threads=1,
    )
    assert not processed.failed, processed.results
    assert processed.resources.workers == 2
    assert processed.resources.members_per_worker == [3, 2]
    assert processed.resources.compute_threads == 3
    assert set(processed.member_threads_observed) == {1}
    assert provider.threads == {"aims-batching-dispatcher"}
    assert max(processed.members_per_call) == 2  # the server sees one client per worker
    for a, b in zip(threaded.results, processed.results):
        assert [t.identifier for t in a.state.trajectories] == [
            t.identifier for t in b.state.trajectories
        ]
        assert np.array_equal(B.to_numpy(a.state.amplitudes), B.to_numpy(b.state.amplitudes))
        assert b.state.amplitudes.device.type == "cpu"


def test_process_transport_restart(tmp_path):
    configs = member_configs(
        _base(tmp_path).with_changes(dynamics={"simulation_time": 6.0}), seeds=[3, 4, 5]
    )
    first = run_ensemble(
        configs, CountingProvider(), transport="processes", cpu_workers=2, max_wait=5.0
    )
    assert not first.failed, first.results
    extended = [c.with_changes(dynamics={"simulation_time": 12.0}) for c in configs]
    resumed = run_ensemble(
        extended,
        CountingProvider(),
        transport="processes",
        cpu_workers=3,
        max_wait=5.0,
        restart=True,
    )
    assert not resumed.failed, resumed.results
    assert all(r.state.quantum_time == pytest.approx(12.0) for r in resumed.results)


def test_resource_plan_stays_within_the_cpu_budget(monkeypatch):
    from aims_berry import ensemble

    monkeypatch.setattr(ensemble, "available_cpus", lambda: 8)
    plan = ensemble.plan_resources(members=40, member_threads=2, server_threads=2)
    assert (plan.workers, plan.compute_threads) == (3, 8)
    assert sum(plan.members_per_worker) == 40
    assert ensemble.plan_resources(members=2).workers == 2  # never more workers than members
    monkeypatch.setattr(ensemble, "available_cpus", lambda: 256)
    assert ensemble.plan_resources(members=100).workers == ensemble.DEFAULT_MAX_WORKERS
    assert ensemble.plan_resources(members=100, cpu_workers=40).workers == 40
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "6")
    monkeypatch.undo()
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "6")
    assert ensemble.available_cpus() == 6
    with pytest.warns(RuntimeWarning):
        ensemble.plan_resources(members=40, cpu_workers=8, member_threads=2)


def test_auto_transport_follows_the_electronic_device(tmp_path):
    from aims_berry.ensemble import resolve_transport

    base = _base(tmp_path)
    assert resolve_transport("auto", [base]) == "threads"
    assert (
        resolve_transport("auto", [base.with_changes(electronic={"device": "cuda"})]) == "processes"
    )
    assert (
        resolve_transport("auto", [base.with_changes(dynamics={"device": "cuda"})]) == "processes"
    )
    assert resolve_transport("serial", [base.with_changes(dynamics={"device": "cuda"})]) == "serial"
