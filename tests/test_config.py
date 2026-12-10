import json
from pathlib import Path

import numpy as np
import pytest

from aims_berry.config import (
    AU_TIME_PER_FS,
    ConfigError,
    ElectronicConfig,
    SystemConfig,
    load_config,
)
from aims_berry.geometry import masses_and_widths, read_hessian, read_xyz, sample_wigner


def _write(tmp_path: Path, extra: str = "") -> Path:
    (tmp_path / "quoted geometry.xyz").write_text("1\ncomment\nH 0 0 0\n")
    path = tmp_path / "aims.in"
    path.write_text(
        "provider custom # comment\n"
        'geometry "quoted geometry.xyz"\n'
        "num_states 2\ninitial_state 1\ntime_step 0.5 fs\nsimulation_time 2 au\n"
        "electronic_method custom\n"
        "provider_option label first\nprovider_option scale 2.5\n"
        "observable bond impossible_but_parsed 0 1\n" + extra
    )
    return path


def test_parser_comments_quoting_units_and_repeated_records(tmp_path):
    config = load_config(
        _write(
            tmp_path,
            "write_xyz yes\nadaptive_classical_timestep on\n",
        )
    )
    assert config.system.geometry == tmp_path / "quoted geometry.xyz"
    assert config.dynamics.time_step == pytest.approx(0.5 * AU_TIME_PER_FS)
    assert dict(config.electronic.settings) == {"label": "first", "scale": 2.5}
    assert config.output.observables[0].atoms == (0, 1)
    assert config.output.xyz is True
    assert config.dynamics.adaptive_classical_timestep is True


def test_classical_energy_timestep_adaptation_is_enabled_by_default(tmp_path):
    assert load_config(_write(tmp_path)).dynamics.adaptive_classical_timestep is True
    adaptive = load_config(_write(tmp_path, "adaptive_classical_timestep false\n"))
    assert adaptive.dynamics.adaptive_classical_timestep is False


def test_readable_history_is_enabled_by_default(tmp_path):
    assert load_config(_write(tmp_path)).output.readable is True
    assert load_config(_write(tmp_path, "write_readable false\n")).output.readable is False


@pytest.mark.parametrize("keyword", ["write_xyz", "write_readable", "adaptive_classical_timestep"])
@pytest.mark.parametrize("value", ["maybe", "1", "banana"])
def test_boolean_controls_require_an_explicit_boolean(tmp_path, keyword, value):
    with pytest.raises(ConfigError, match="expected true/false"):
        load_config(_write(tmp_path, f"{keyword} {value}\n"))


def test_explicit_cartesian_nuclear_masses_are_parsed_and_validated(tmp_path):
    config = load_config(_write(tmp_path, "nuclear_masses 1822 1822 1e30\n"))
    masses, widths = masses_and_widths(
        ("H",), config.dynamics.gaussian_widths, config.system.masses
    )
    assert np.array_equal(masses, np.asarray((1822.0, 1822.0, 1.0e30)))
    assert np.array_equal(widths, np.asarray((6.0, 6.0, 6.0)))


@pytest.mark.parametrize(
    "extra, match",
    [
        ("num_states 3\n", "duplicate"),
        ("not_a_keyword 4\n", "unknown keyword"),
        ("state_weights 0.2 banana\n", "could not convert"),
    ],
)
def test_parser_reports_filename_and_line(tmp_path, extra, match):
    path = _write(tmp_path, extra)
    with pytest.raises(ConfigError, match=match) as caught:
        load_config(path)
    assert str(path.resolve()) in str(caught.value)


def test_ethylene_production_config_and_wigner_sample_are_reproducible():
    root = Path(__file__).parents[1]
    config = load_config(root / "examples/ethylene_pyscf/production.yaml")
    atoms, equilibrium = read_xyz(config.system.geometry, config.system.units)
    masses, _ = masses_and_widths(atoms, config.dynamics.gaussian_widths)
    hessian = read_hessian(
        config.initial_conditions.hessian, config.initial_conditions.hessian_units, len(atoms)
    )
    first = sample_wigner(
        equilibrium,
        masses,
        hessian,
        np.random.default_rng(config.initial_conditions.seed),
        config.initial_conditions.temperature,
    )
    second = sample_wigner(
        equilibrium,
        masses,
        hessian,
        np.random.default_rng(config.initial_conditions.seed),
        config.initial_conditions.temperature,
    )
    assert config.electronic.states == 3
    assert config.electronic.settings["state_weights"] == pytest.approx((1 / 3, 1 / 3, 1 / 3))
    assert config.electronic.settings["basis"] == "6-31g*"
    assert config.system.geometry.name == "ethylene.xyz"
    assert config.initial_conditions.hessian.name == "ethylene_mp2_631gstar_hessian.txt"
    assert config.dynamics.nsteps == 517
    assert config.dynamics.time_step == 20.0
    assert config.dynamics.coupling_time_step == 5.0
    assert config.dynamics.minimum_nuclear_time_step == 0.625
    assert config.energy.classical_tolerance == 5.0e-3
    assert config.energy.classical_policy == "record"
    assert config.energy.classical_numerical_margin == 1.0e-8
    assert config.energy.cumulative_norm_tolerance == 1.0e-8
    assert config.dynamics.min_time_step == 0.001220703125
    assert config.spawning.metric == "projected"
    assert config.spawning.threshold == pytest.approx(np.pi / 400.0)
    assert config.spawning.population == 1.0e-3
    assert config.spawning.pair_overlap_threshold == 1.0e-3
    assert config.dynamics.nac_gap_threshold == pytest.approx(0.6 / 27.211386245988)
    # the continuity provider options of the keyword format are the driver's continuity checks
    assert config.continuity.ci_root_overlap_min == 0.7
    assert config.continuity.policy == "record"
    assert config.continuity.energy_gradient_tolerance == 1.0e-4
    assert "ci_root_overlap_min" not in config.electronic.settings
    assert config.dynamics.simulation_time / AU_TIME_PER_FS == pytest.approx(249.9916951526321)
    assert np.array_equal(first.positions, second.positions)
    assert np.array_equal(first.momenta, second.momenta)
    assert np.all(np.isfinite(first.positions))
    assert np.all(np.isfinite(first.momenta))
    assert first.rigid_body_projected and first.wavenumbers.size == 12  # 3N - 6


def test_ethylene_protocol_manifest_matches_production_controls():
    root = Path(__file__).parents[1]
    config = load_config(root / "examples/ethylene_pyscf/production.yaml")
    manifest = json.loads((root / "examples/ethylene_pyscf/protocol-manifest.json").read_text())
    canonical = manifest["canonical_aims_controls"]
    assert canonical["normal_time_step_au"] == 20
    assert canonical["coupling_time_step_au"] == config.dynamics.coupling_time_step
    assert canonical["normal_time_step_au"] == config.dynamics.time_step
    assert (
        manifest["deliberate_deviations"]["minimum_nuclear_time_step_au"]
        == config.dynamics.minimum_nuclear_time_step
    )
    production_spawn = manifest["production_spawn_control"]
    assert production_spawn["threshold_au"] == config.spawning.threshold
    assert production_spawn["minimum_parent_population"] == config.spawning.population
    assert canonical["pair_overlap_threshold"] == config.spawning.pair_overlap_threshold
    assert manifest["reported_controls"]["electronic_method"].startswith(
        "equal-weight SA(3)-CAS(2e,2o)/6-31G*"
    )
    local_tolerance = manifest["deliberate_deviations"]["local_energy_gradient_consistency_hartree"]
    assert local_tolerance == config.continuity.energy_gradient_tolerance
    defect = json.loads(
        (root / "tests/data/ethylene_seed87066_classical_step_defect.json").read_text()
    )
    assert abs(defect["active_state_energy_gradient_residual_hartree"]) > local_tolerance
    assert abs(defect["active_state_energy_gradient_residual_hartree"]) < config.energy.tolerance
    assert (
        manifest["deliberate_deviations"]["classical_energy_tolerance_hartree"]
        == config.energy.classical_tolerance
    )
    assert (
        manifest["deliberate_deviations"]["classical_energy_numerical_margin_hartree"]
        == config.energy.classical_numerical_margin
    )


def test_new_defaults_and_legacy_checkpoint_configs(tmp_path):
    from aims_berry.config import SimulationConfig, config_from_dict

    xyz = tmp_path / "h.xyz"
    xyz.write_text("1\nh\nH 0 0 0\n")
    config = SimulationConfig(
        system=SystemConfig(
            geometry=xyz,
        ),
        electronic=ElectronicConfig(
            provider="custom",
            method="custom",
        ),
    )
    assert (config.dynamics.tbf_phase, config.dynamics.nuclear_substepping) == ("lagrangian", "tbf")
    assert config_from_dict(config.to_dict()) == config
    # the flat configurations of older histories and checkpoints, written before these keywords
    # existed, restart with the values they ran with
    legacy = {
        "provider": "custom",
        "geometry": str(xyz),
        "num_states": 1,
        "initial_state": 0,
        "time_step": 1.0,
        "simulation_time": 100.0,
        "electronic_method": "custom",
        "provider_options": [["label", "x"], ["continuity_policy", "record"]],
    }
    restored = config_from_dict(legacy)
    assert (restored.dynamics.tbf_phase, restored.dynamics.nuclear_substepping) == (
        "frozen",
        "global",
    )
    assert dict(restored.electronic.settings) == {"label": "x"}
    assert restored.continuity.policy == "record"
