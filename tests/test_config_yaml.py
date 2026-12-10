"""YAML inputs: one section per component, YAML 1.2 scalars, typed and located errors."""

import json
from pathlib import Path

import pytest

from aims_berry.cli import main
from aims_berry.config import (
    AU_TIME_PER_FS,
    ConfigError,
    config_from_dict,
    dump_yaml,
    load_config,
    load_yaml,
)

ROOT = Path(__file__).parents[1]
INPUT = """
system:
  geometry: h.xyz
  units: bohr
initial_conditions:
  method: wigner
  state: 1
  seed: 5
  hessian: provider
electronic:
  provider: custom
  states: 2
  custom:                 # the provider's own settings
    factory: toy:make
    scf_eps: 1e-10
continuity:
  energy_gradient_tolerance: 1e-4
dynamics:
  time_step: 0.5 fs
  simulation_time: 3
  nac_gap_threshold: .inf
ensemble:
  seeds: "5:8"
output:
  run_directory: runs
  readable: false
  observables:
    - {kind: bond, name: r, atoms: [0, 1]}
"""


def _write(tmp_path, text=INPUT, name="aims.yaml"):
    (tmp_path / "h.xyz").write_text("1\nh\nH -0.6 0 0\n")
    path = tmp_path / name
    path.write_text(text)
    return path


def test_scalars_follow_yaml_1_2():
    """PyYAML alone reads 1e-10 as a string, no/off as booleans, 0755 as octal and 1:30 as an integer."""
    values = load_yaml(
        "a: 1e-10\nb: 1.0E+3\nc: no\nd: off\ne: true\nf: 0755\ng: 0x1f\nh: 1:30\ni: ~\n"
    )
    assert values == {
        "a": 1e-10,
        "b": 1000.0,
        "c": "no",
        "d": "off",
        "e": True,
        "f": 755,
        "g": 31,
        "h": "1:30",
        "i": None,
    }


def test_a_sectioned_input(tmp_path):
    config = load_config(_write(tmp_path))
    assert config.system.geometry == tmp_path / "h.xyz" and config.system.units == "bohr"
    assert config.initial_conditions.hessian == "provider"  # the literal, not a path named so
    assert config.initial_conditions.hessian_units is None
    assert dict(config.electronic.settings) == {"factory": "toy:make", "scf_eps": 1e-10}
    assert config.continuity.energy_gradient_tolerance == 1e-4
    assert config.dynamics.time_step == pytest.approx(0.5 * AU_TIME_PER_FS)
    assert config.dynamics.simulation_time == 3.0 and config.dynamics.nac_gap_threshold == float(
        "inf"
    )
    assert config.ensemble.seeds == (5, 6, 7)
    assert config.output.run_directory == tmp_path / "runs"
    assert config.output.observables[0].atoms == (0, 1)
    assert config.source == tmp_path / "aims.yaml"
    assert config_from_dict(config.to_dict()) == config
    json.dumps(config.to_dict())  # stored with every history and checkpoint


MINIMAL = "system:\n  geometry: h.xyz\nelectronic:\n  provider: custom\n"


@pytest.mark.parametrize(
    "section, match",
    [
        ("dynamics:\n  substeps: 2\n", r"dynamics: unknown keys \['substeps'\]"),
        ("dynamics:\n  simulation_time: three\n", r"dynamics\.simulation_time"),
        ("output:\n  readable: no\n", r"output\.readable must be true or false, got 'no'"),
        ("ensemble:\n  seeds: [5, 5]\n", r"ensemble\.seeds must be distinct"),
        ("spawning:\n  metric: magic\n", r"spawning\.metric must be one of"),
        ("thermostat:\n  t: 300\n", "unknown sections"),
    ],
)
def test_errors_name_the_section_and_field(tmp_path, section, match):
    path = _write(tmp_path, MINIMAL + section)
    with pytest.raises(ConfigError, match=match) as caught:
        load_config(path)
    assert str(path) in str(caught.value)


def test_settings_are_read_only(tmp_path):
    config = load_config(_write(tmp_path))
    with pytest.raises(TypeError, match="read-only"):
        config.electronic.settings["scf_eps"] = 1.0  # type: ignore[index]
    changed = config.with_changes(electronic={"settings": {"factory": "toy:make", "scf_eps": 1e-8}})
    assert (
        changed.electronic.settings["scf_eps"] == 1e-8
        and config.electronic.settings["scf_eps"] == 1e-10
    )
    with pytest.raises(ConfigError, match=r"initial_conditions\.state"):
        config.with_changes(electronic={"states": 1})


EXAMPLES = sorted(str(path.relative_to(ROOT)) for path in (ROOT / "examples").glob("*/*.yaml"))
LEGACY = sorted((ROOT / "tests/data/legacy_examples").glob("*.in"))


@pytest.mark.parametrize("legacy", LEGACY, ids=lambda path: path.stem)
def test_each_example_is_its_former_keyword_input(legacy):
    """The examples were keyword inputs (tests/data/legacy_examples/<example>__<name>.in); read
    from the example's directory, each is the same configuration as its YAML replacement."""
    directory, name = legacy.stem.split("__")
    example = ROOT / "examples" / directory / f"{name}.yaml"
    beside = example.with_name(f".legacy-test-{name}.in")
    try:
        beside.write_text(legacy.read_text())
        keyword = load_config(beside)
    finally:
        beside.unlink(missing_ok=True)
    assert keyword.with_changes(source=None) == load_config(example).with_changes(source=None)


@pytest.mark.parametrize("example", EXAMPLES)
def test_an_input_and_its_yaml_are_the_same_configuration(tmp_path, example):
    original = load_config(ROOT / example)
    converted = tmp_path / "converted.yaml"
    converted.write_text(dump_yaml(original))
    assert load_config(converted).with_changes(source=original.source) == original
    # Only the fields that differ from their defaults, paths relative to the input's directory.
    beside = (ROOT / example).with_name("converted-test.yaml")
    text = dump_yaml(original, defaults=False, relative_to=beside.parent)
    assert str(ROOT) not in text
    try:
        beside.write_text(text)
        assert load_config(beside).with_changes(source=original.source) == original
    finally:
        beside.unlink(missing_ok=True)


def test_the_convert_command(tmp_path, capsys):
    (tmp_path / "h.xyz").write_text("1\nh\nH 0 0 0\n")
    keyword = tmp_path / "aims.in"
    keyword.write_text(
        "geometry h.xyz\nprovider pyscf\nnum_states 2\nbasis sto-3g\nspin 1\n"
        "active_electrons 1\nactive_orbitals 2\ninitial_state 1\ntime_step 1 au\n"
        "simulation_time 10 au\n"
        "provider_option ci_root_overlap_min 0.7\n"
    )
    assert main(["convert", str(keyword)]) == 0
    converted = tmp_path / "aims.yaml"
    assert capsys.readouterr().out.strip() == str(converted)
    data = load_yaml(converted.read_text())
    assert data["system"] == {"geometry": "h.xyz", "spin": 1}
    assert data["electronic"]["pyscf"]["basis"] == "sto-3g"
    assert data["continuity"] == {"ci_root_overlap_min": 0.7}
    assert load_config(converted).with_changes(source=None) == load_config(keyword).with_changes(
        source=None
    )
    with pytest.raises(SystemExit, match="exists"):
        main(["convert", str(keyword)])
    assert main(["convert", str(keyword), "-o", "-", "--defaults"]) == 0
    assert "dynamics:" in capsys.readouterr().out


def test_validate_reads_a_yaml_input(tmp_path, capsys):
    path = _write(tmp_path)
    (tmp_path / "toy.py").write_text(
        "import numpy as np\n"
        "from aims_berry import CallableProvider, ProviderCapabilities\n"
        "def make(config):\n"
        "    return CallableProvider(lambda r: {'energies': np.zeros(2), 'gradients': np.zeros((2, 1, 3)),"
        " 'nacs': np.zeros((2, 2, 1, 3))}, capabilities=ProviderCapabilities(nacs=True))\n"
    )
    assert main(["validate", str(path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["valid"] and report["states"] == 2


def test_the_input_reference_documents_every_field():
    import dataclasses

    from aims_berry.config import _SECTIONS

    text = (ROOT / "docs/input-reference.md").read_text()
    for name, cls in _SECTIONS.items():
        assert f"## `{name}`" in text
        for field in dataclasses.fields(cls):
            label = "`<provider>`" if (name, field.name) == ("electronic", "settings") else None
            assert f"| {label or f'`{field.name}`'} |" in text, f"{name}.{field.name}"


def test_the_provider_settings_select_the_method(tmp_path):
    (tmp_path / "h.xyz").write_text("1\nh\nH 0 0 0\n")
    path = tmp_path / "in.yaml"
    path.write_text("system:\n  geometry: h.xyz\nelectronic:\n  provider: seqm\n  method: cvx\n")
    with pytest.raises(ConfigError, match="cvx_info block"):
        load_config(path)
    keyword = tmp_path / "aims.in"
    common = "geometry h.xyz\nnum_states 2\ninitial_state 1\ntime_step 1 au\nsimulation_time 2 au\n"
    keyword.write_text(common + "provider seqm\nelectronic_method cvx\n")
    assert "cvx_info" in load_config(keyword).electronic.settings
    keyword.write_text(common + "provider pyscf\nelectronic_method casci\nactive_electrons 2\n")
    with pytest.raises(ConfigError, match="sa_casscf"):
        load_config(keyword)
    keyword.write_text(common + "provider pyscf\nelectronic_method sa_casscf\n")
    assert load_config(keyword).electronic.settings["method"] == "sa_casscf"


def test_the_pyscf_method_is_a_pyscf_setting(tmp_path):
    from aims_berry.electronic.base import ElectronicStructureError
    from aims_berry.electronic.pyscf import from_config

    (tmp_path / "h.xyz").write_text("1\nh\nH 0 0 0\n")
    path = tmp_path / "in.yaml"
    pyscf = "  pyscf: {method: METHOD, active_electrons: 1, active_orbitals: 2}\n"
    text = "system:\n  geometry: h.xyz\n  spin: 1\nelectronic:\n  provider: pyscf\n  states: 2\n"
    path.write_text(text + pyscf.replace("METHOD", "casscf"))
    with pytest.raises(ElectronicStructureError, match="provides sa_casscf"):
        from_config(load_config(path))
    path.write_text(text + pyscf.replace("METHOD", "sa_casscf"))
    assert "method" not in from_config(load_config(path)).options
