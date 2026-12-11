"""Wigner initial conditions: Hessian units, rigid-body projection, and the bond-strain check."""

import numpy as np
import pytest

from aims_berry import CallableProvider, ProviderCapabilities, SimulationConfig
from aims_berry.config import (
    BOHR_PER_ANGSTROM,
    ConfigError,
    ElectronicConfig,
    InitialConditionsConfig,
    OutputConfig,
    SystemConfig,
)
from aims_berry.electronic.base import ElectronicProperties
from aims_berry.geometry import (
    InitialConditionError,
    canonical_modes,
    largest_bond_strain,
    masses_and_widths,
    read_hessian,
    rigid_body_basis,
    sample_wigner,
)
from aims_berry.simulation import SimulationRunner

WATER_ATOMS = ("O", "H", "H")
WATER_ANGSTROM = np.array([[0.0, 0.0, 0.12], [0.76, 0.0, -0.47], [-0.76, 0.0, -0.47]])
WATER = WATER_ANGSTROM * BOHR_PER_ANGSTROM
EV_PER_HARTREE = 27.211386245988


def spring_hessian(geometry, springs):
    """Cartesian Hessian (Eh/bohr^2) of harmonic springs {(i, j): k} at their rest lengths."""
    hessian = np.zeros((geometry.size, geometry.size))
    for (i, j), k in springs.items():
        e = geometry[j] - geometry[i]
        block = k * np.outer(e, e) / e.dot(e)
        for a, b, sign in ((i, i, 1), (j, j, 1), (i, j, -1), (j, i, -1)):
            hessian[3 * a : 3 * a + 3, 3 * b : 3 * b + 3] += sign * block
    return hessian


WATER_HESSIAN = spring_hessian(WATER, {(0, 1): 0.5, (0, 2): 0.5, (1, 2): 0.05})


def water_masses():
    return masses_and_widths(WATER_ATOMS)[0]


def test_hessian_units_are_converted(tmp_path):
    np.savetxt(tmp_path / "au.txt", WATER_HESSIAN)
    np.save(tmp_path / "ev.npy", WATER_HESSIAN * EV_PER_HARTREE * BOHR_PER_ANGSTROM**2)
    au = read_hessian(tmp_path / "au.txt", "hartree/bohr^2", 3)
    ev = read_hessian(tmp_path / "ev.npy", "eV/angstrom^2", 3)
    np.testing.assert_allclose(ev, au, rtol=1e-12)
    with pytest.raises(ConfigError, match="hessian_units must be one of"):
        read_hessian(tmp_path / "au.txt", "eV/bohr^2", 3)
    with pytest.raises(ConfigError, match="expected a 6 x 6 Hessian for 2 atoms"):
        read_hessian(tmp_path / "au.txt", "hartree/bohr^2", 2)


def test_hessian_units_are_required(tmp_path):
    xyz = tmp_path / "w.xyz"
    xyz.write_text(
        "3\nwater\n"
        + "".join(f"{a} {x} {y} {z}\n" for a, (x, y, z) in zip(WATER_ATOMS, WATER_ANGSTROM))
    )
    np.savetxt(tmp_path / "h.txt", WATER_HESSIAN)
    with pytest.raises(ConfigError, match="hessian_units is required"):
        SimulationConfig(
            system=SystemConfig(
                geometry=xyz,
            ),
            initial_conditions=InitialConditionsConfig(
                method="wigner",
                hessian=tmp_path / "h.txt",
            ),
            electronic=ElectronicConfig(
                provider="custom",
            ),
        )


def test_rigid_body_contamination_is_not_sampled():
    """A numerical Hessian with residual rotational curvature (~8 cm^-1) still gives 3N-6 modes, and the
    samples carry no net translation or rotation (the azobenzene failure: a sampled 'rotation' of order
    one radian stretched every bond)."""
    masses = water_masses()
    rotation = rigid_body_basis(WATER, masses)[:, 4]
    curvature = (8.0 / 219474.6313632) ** 2  # (8 cm^-1)^2, mass-weighted atomic units
    sqrt_m = np.sqrt(masses)
    contaminated = WATER_HESSIAN + curvature * np.outer(sqrt_m * rotation, sqrt_m * rotation)
    rng = np.random.default_rng(3)
    samples = [sample_wigner(WATER, masses, contaminated, rng, 423.0) for _ in range(200)]
    assert all(s.wavenumbers.size == 3 and s.rigid_body_projected for s in samples)
    reference = sample_wigner(WATER, masses, WATER_HESSIAN, np.random.default_rng(3), 423.0)
    np.testing.assert_allclose(samples[0].wavenumbers, reference.wavenumbers, rtol=1e-10)
    centre = np.average(WATER, axis=0, weights=masses[::3])
    for sample in samples:
        momenta = sample.momenta
        assert np.abs(momenta.sum(0)).max() < 1e-10
        assert np.abs(np.cross(WATER - centre, momenta).sum(0)).max() < 1e-10
        displacement = (sample.positions - WATER).reshape(-1) * sqrt_m
        assert np.abs(rigid_body_basis(WATER, masses).T @ displacement).max() < 1e-10
    worst = max(largest_bond_strain(WATER_ATOMS, WATER, s.positions).strain for s in samples)
    assert worst < 0.3


def _runner(tmp_path, hessian, **initial_conditions):
    xyz = tmp_path / "w.xyz"
    xyz.write_text(
        "3\nwater\n"
        + "".join(f"{a} {x} {y} {z}\n" for a, (x, y, z) in zip(WATER_ATOMS, WATER_ANGSTROM))
    )
    np.savetxt(tmp_path / "h.txt", hessian)
    config = SimulationConfig(
        system=SystemConfig(geometry=xyz),
        electronic=ElectronicConfig(provider="custom"),
        initial_conditions=InitialConditionsConfig(
            method="wigner",
            hessian=tmp_path / "h.txt",
            hessian_units="hartree/bohr^2",
            temperature=300.0,
            **initial_conditions,
        ),
        output=OutputConfig(readable=False, run_directory=tmp_path / "run"),
    )

    def flat(request):
        natom = len(request.atoms)
        return {"energies": np.zeros(1), "gradients": np.zeros((1, natom, 3))}

    return SimulationRunner(config, CallableProvider(flat))


def test_canonical_modes_do_not_depend_on_the_eigensolver():
    """Signs, and the basis within a degenerate eigenspace, are fixed by the matrix alone."""
    rng = np.random.default_rng(5)
    q, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    curvatures = np.array([0.1, 0.3, 0.3, 0.5, 0.9, 0.9])  # two degenerate pairs
    canonical = canonical_modes(curvatures, q)
    flipped = q * np.array([-1, 1, -1, -1, 1, -1])
    turn = np.array([[np.cos(0.7), -np.sin(0.7)], [np.sin(0.7), np.cos(0.7)]])
    flipped[:, 1:3] = flipped[:, 1:3] @ turn
    flipped[:, 4:6] = flipped[:, 4:6] @ turn.T
    np.testing.assert_allclose(canonical_modes(curvatures, flipped), canonical, atol=1e-12)
    np.testing.assert_allclose(canonical.T @ canonical, np.eye(6), atol=1e-12)
    # the same spaces: each pair still spans the eigenspace it came from
    np.testing.assert_allclose(
        canonical[:, 1:3] @ canonical[:, 1:3].T, q[:, 1:3] @ q[:, 1:3].T, atol=1e-12
    )


@pytest.mark.parametrize("model", ["water", "isotropic particle"])
def test_a_seed_gives_one_sample_whatever_the_eigensolver_returns(model, monkeypatch):
    """The Wigner sample of a seed is reproducible across machines (LAPACK builds may return any
    eigenvector signs and any basis of a degenerate eigenspace)."""
    if model == "water":
        geometry, masses, hessian = WATER, water_masses(), WATER_HESSIAN
    else:  # one particle in an isotropic well: a three-fold degenerate eigenspace
        geometry, masses, hessian = np.zeros((1, 3)), np.full(3, 1836.0), 0.2 * np.eye(3)
    reference = sample_wigner(geometry, masses, hessian, np.random.default_rng(11), 300.0)
    eigh = np.linalg.eigh
    turn, _ = np.linalg.qr(np.random.default_rng(2).normal(size=(3, 3)))

    def other_lapack(matrix):
        values, vectors = eigh(matrix)
        vectors = -vectors  # every sign flipped
        if model != "water":
            vectors = vectors @ turn  # another basis of the degenerate space
        return values, vectors

    monkeypatch.setattr(np.linalg, "eigh", other_lapack)
    other = sample_wigner(geometry, masses, hessian, np.random.default_rng(11), 300.0)
    np.testing.assert_allclose(other.positions, reference.positions, atol=1e-12)
    np.testing.assert_allclose(other.momenta, reference.momenta, atol=1e-12)


def test_initial_condition_is_logged(tmp_path):
    runner = _runner(tmp_path, WATER_HESSIAN)
    event = next(e for e in runner.state.events if e["kind"] == "initial_condition")
    assert event["sampled_modes"] == 3 and event["rigid_body_projected"]
    assert event["largest_bond_strain"]["strain"] < 0.3
    runner.close()


def test_an_implausible_initial_condition_stops_the_run(tmp_path):
    soft = spring_hessian(WATER, {(0, 1): 5e-4, (0, 2): 5e-4, (1, 2): 5e-5})  # bonds 1000x too soft
    with pytest.raises(
        InitialConditionError, match=r"bond from .* A \(\d+ %, max_initial_bond_strain"
    ):
        _runner(tmp_path, soft)
    runner = _runner(tmp_path, soft, max_bond_strain=None)  # the check can be switched off
    runner.close()


def _provider_runner(tmp_path, geometry=WATER, capabilities=True):
    tmp_path.mkdir(parents=True, exist_ok=True)
    xyz = tmp_path / "w.xyz"
    xyz.write_text(
        "3\nwater\n"
        + "".join(
            f"{a} {x} {y} {z}\n" for a, (x, y, z) in zip(WATER_ATOMS, geometry / BOHR_PER_ANGSTROM)
        )
    )
    config = SimulationConfig(
        system=SystemConfig(
            geometry=xyz,
        ),
        initial_conditions=InitialConditionsConfig(
            method="wigner",
            hessian="provider",
            temperature=300.0,
        ),
        electronic=ElectronicConfig(
            provider="custom",
        ),
        output=OutputConfig(
            readable=False,
            run_directory=tmp_path / "run",
        ),
    )

    def springs(request):
        """Harmonic springs about WATER: energy, gradient and (on request) the Hessian."""
        displacement = (np.asarray(request.geometry) - WATER).reshape(-1)
        out = {
            "energies": np.array([0.5 * displacement @ WATER_HESSIAN @ displacement]),
            "gradients": (WATER_HESSIAN @ displacement).reshape(1, 3, 3),
        }
        if ElectronicProperties.HESSIAN in request.properties:
            out["hessian"] = WATER_HESSIAN
        return out

    return SimulationRunner(
        config, CallableProvider(springs, capabilities=ProviderCapabilities(hessian=capabilities))
    )


def test_hessian_from_the_provider(tmp_path):
    runner = _provider_runner(tmp_path)
    event = next(e for e in runner.state.events if e["kind"] == "initial_condition")
    assert event["hessian"] == "provider" and event["reference_max_gradient"] == 0.0
    written = np.loadtxt(tmp_path / "run" / "initial_hessian.txt")
    np.testing.assert_allclose(written, WATER_HESSIAN, rtol=1e-14)
    file_based = sample_wigner(WATER, water_masses(), written, np.random.default_rng(0), 300.0)
    assert event["sampled_modes"] == file_based.wavenumbers.size == 3
    runner.close()


def test_provider_hessian_needs_a_stationary_geometry_and_the_capability(tmp_path):
    displaced = WATER.copy()
    displaced[1, 0] += 0.05
    with pytest.raises(InitialConditionError, match="not a stationary point of state 0"):
        _provider_runner(tmp_path / "a", geometry=displaced)
    with pytest.raises(ConfigError, match="cannot provide Hessians"):
        _provider_runner(tmp_path / "b", capabilities=False)


def test_hessian_provider_in_the_input_file(tmp_path):
    from aims_berry import load_config
    from aims_berry.config import config_from_dict

    (tmp_path / "w.xyz").write_text("1\nx\nH 0 0 0\n")
    deck = tmp_path / "aims.in"
    lines = (
        "provider custom\ngeometry w.xyz\nnum_states 1\ninitial_state 0\ntime_step 1 au\n"
        "simulation_time 1 au\ninitial_condition wigner\nelectronic_method custom\n"
    )
    deck.write_text(lines + "hessian provider\n")
    config = load_config(deck)
    assert (
        config.initial_conditions.hessian == "provider"
        and config.initial_conditions.hessian_units is None
    )
    assert config_from_dict(config.to_dict()).initial_conditions.hessian == "provider"
    deck.write_text(lines + "hessian provider\nhessian_units hartree/bohr^2\n")
    with pytest.raises(ConfigError, match="hessian_units applies to a Hessian file"):
        load_config(deck)


def test_cli_validates_a_provider_hessian_input(tmp_path):
    from aims_berry.cli import main

    (tmp_path / "w.xyz").write_text("1\nx\nH 0 0 0\n")
    (tmp_path / "aims.in").write_text(
        "provider custom\nprovider_option factory nowhere:make\ngeometry w.xyz\nnum_states 1\n"
        "initial_state 0\ntime_step 1 au\nsimulation_time 1 au\ninitial_condition wigner\n"
        "electronic_method custom\nhessian provider\n"
    )
    assert main(["validate", str(tmp_path / "aims.in")]) == 0
