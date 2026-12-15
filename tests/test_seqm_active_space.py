"""Geometry-aware CASCI active spaces: pi selection and seeding of new basis functions.

PSB3 (H2N=CH-CH=CH-CH=CH2+, charge +1) is the test case because its complete pi
valence space [6,6] is *not* a contiguous frontier block: at the planar geometry the
pi MOs are 9, 13, 15 | 16, 18, 22 with sigma orbitals in between.
"""

import dataclasses

import numpy as np
import pytest
import torch

from aims_berry.config import BOHR_PER_ANGSTROM
from aims_berry.electronic.active_space import (
    avas_pi_orbitals,
    bonded_neighbours,
    default_pi_atoms,
    pi_axes,
    pi_target_orbitals,
    pi_weights,
    select_pi_space,
)
from aims_berry.electronic.base import (
    ElectronicProperties,
    ElectronicStructureError,
    ElectronicStructureRequest,
)

ATOMS = ("N", "C", "C", "C", "C", "C", "H", "H", "H", "H", "H", "H", "H", "H")
NUMBERS = (7, 6, 6, 6, 6, 6, 1, 1, 1, 1, 1, 1, 1, 1)
# OM3 ground-state minimum, Angstrom
PLANAR_ANGSTROM = np.array(
    [
        [0.00000444, 0.14866327, -2.95780087],
        [-0.00000156, -0.43836394, -1.75721361],
        [-0.00000025, 0.33004205, -0.54295513],
        [-0.00000714, -0.29727276, 0.67380638],
        [-0.00000566, 0.44422252, 1.92173588],
        [0.00000827, -0.19967761, 3.10498990],
        [0.00000391, -0.37378196, -3.86084458],
        [0.00001025, 1.18478459, -3.08374304],
        [-0.00000764, -1.55814481, -1.70226539],
        [0.00000646, 1.42087906, -0.61012703],
        [-0.00001389, -1.40877377, 0.73783435],
        [-0.00001519, 1.54114757, 1.86318014],
        [0.00001843, -1.29247465, 3.18385328],
        [0.00001150, 0.33958028, 4.05559594],
    ]
)
PLANAR = PLANAR_ANGSTROM * BOHR_PER_ANGSTROM
PI_SPACE = [9, 13, 15, 16, 18, 22]


def test_pi_weights_obey_the_sum_rule_for_any_orthonormal_mos():
    neighbours = bonded_neighbours(NUMBERS, PLANAR_ANGSTROM)
    pi_atoms = default_pi_atoms(NUMBERS, neighbours)
    assert pi_atoms == [0, 1, 2, 3, 4, 5]
    axes = pi_axes(PLANAR_ANGSTROM, neighbours, pi_atoms)
    q, _ = np.linalg.qr(np.random.default_rng(3).normal(size=(32, 32)))
    weights = pi_weights(q, NUMBERS, axes, pi_atoms)
    assert weights.sum() == pytest.approx(6.0)
    assert np.all(weights >= 0)


def test_pi_axes_with_two_or_more_than_three_neighbours():
    """PSB3 lies in the yz plane, so every pi axis is +-x: also for C5 with one hydrogen too far
    away to count as bonded (two neighbours) or with an extra close contact (four)."""
    neighbours = bonded_neighbours(NUMBERS, PLANAR_ANGSTROM)
    assert sorted(neighbours[5]) == [4, 12, 13]
    for bonded in ([4, 12], [4, 12, 13, 11]):
        changed = [list(n) for n in neighbours]
        changed[5] = bonded
        (axis,) = pi_axes(PLANAR_ANGSTROM, changed, [5])
        np.testing.assert_allclose(np.abs(axis), [1.0, 0.0, 0.0], atol=1e-5)
    lonely = [list(n) for n in neighbours]
    lonely[5] = [4]
    with pytest.raises(ValueError, match="at least two"):
        pi_axes(PLANAR_ANGSTROM, lonely, [5])
    line = np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [-1.4, 0.0, 0.0]])
    with pytest.raises(ValueError, match="collinear"):
        pi_axes(line, [[1, 2], [0], [0]], [0])


def test_avas_pi_orbitals_capture_at_least_the_best_canonical_pi_weight():
    neighbours = bonded_neighbours(NUMBERS, PLANAR_ANGSTROM)
    pi_atoms = default_pi_atoms(NUMBERS, neighbours)
    axes = pi_axes(PLANAR_ANGSTROM, neighbours, pi_atoms)
    target = pi_target_orbitals(NUMBERS, axes, pi_atoms)
    q, _ = np.linalg.qr(np.random.default_rng(4).normal(size=(32, 32)))
    weights = pi_weights(q, NUMBERS, axes, pi_atoms)
    canonical = select_pi_space(weights, 16, 3, 3)
    orbitals, populations = avas_pi_orbitals(q, 16, target, 3, 3)
    np.testing.assert_allclose(orbitals.T @ orbitals, np.eye(6), atol=1e-12)
    np.testing.assert_allclose(pi_weights(orbitals, NUMBERS, axes, pi_atoms), populations)
    assert populations[:3].sum() >= weights[canonical[:3]].sum() - 1e-12
    assert populations[3:].sum() >= weights[canonical[3:]].sum() - 1e-12
    # the active orbitals stay inside their blocks
    np.testing.assert_allclose(np.linalg.norm(q[:, :16].T @ orbitals[:, :3], axis=0), 1.0)
    np.testing.assert_allclose(np.linalg.norm(q[:, 16:].T @ orbitals[:, 3:], axis=0), 1.0)


def test_select_pi_space_rankings():
    weights = np.array([0.9, 0.0, 0.8, 0.1, 0.95, 0.0, 0.7, 0.6])
    assert select_pi_space(weights, 4, 2, 2) == [0, 2, 4, 6]
    # frontier: the pi MOs closest to the Fermi level (between 3 and 4)
    assert select_pi_space(weights, 4, 1, 1, ranking="frontier") == [2, 4]
    with pytest.raises(ValueError, match="reach pi weight"):
        select_pi_space(weights, 4, 3, 1, ranking="frontier")


pytest.importorskip("seqm")
from aims_berry.electronic.seqm import HARTREE_EV, SeqmProvider, from_config  # noqa: E402


def _request(geometry, *, previous=None, seed=None):
    return ElectronicStructureRequest(
        atoms=ATOMS,
        atomic_numbers=NUMBERS,
        geometry=geometry,
        states=(0, 1, 2),
        properties=frozenset(
            {
                ElectronicProperties.ENERGIES,
                ElectronicProperties.GRADIENTS,
                ElectronicProperties.NACS,
            }
        ),
        active_state=1,
        time=0.0,
        previous=previous,
        seed=seed,
        gradient_states=(1,),
    )


def _twisted(angle_degrees=40.0):
    """Rigid rotation of the allyl half (C3, C4, C5 and their H) about the C2=C3 bond."""
    xyz = PLANAR.copy()
    axis = xyz[3] - xyz[2]
    axis /= np.linalg.norm(axis)
    theta = np.radians(angle_degrees)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    rotation = np.eye(3) + np.sin(theta) * k + (1 - np.cos(theta)) * k @ k
    for atom in (4, 5, 10, 11, 12, 13):
        xyz[atom] = xyz[3] + rotation @ (xyz[atom] - xyz[3])
    return xyz


def _provider(active_mo_indices="homo-2:lumo+2", **interface):
    return SeqmProvider(
        states=3,
        charge=1,
        parameters={"scf_eps": 1e-10, "casci": {"active_mo_indices": active_mo_indices}},
        interface=interface,
    )


pytestmark = pytest.mark.seqm


def test_pi_selection_finds_the_noncontiguous_pi_space():
    selected = _provider(active_space_selection="pi").evaluate(_request(PLANAR))
    event = selected.metadata["provider_events"][0]
    assert event["kind"] == "seqm_active_space"
    assert event["source"] == "pi_selection"
    assert event["selection"]["selected_mo_indices"] == PI_SPACE
    assert event["active_mo_indices"] == PI_SPACE
    assert min(event["selection"]["pi_weights"]) > 0.99
    # identical to the explicit index list, which is valid at this geometry only
    explicit = _provider(active_mo_indices=PI_SPACE).evaluate(_request(PLANAR))
    assert explicit.metadata["active_space"]["source"] == "static"
    np.testing.assert_allclose(selected.energies.cpu(), explicit.energies.cpu(), atol=1e-10)
    # and not the contiguous frontier window of the same size
    window = _provider().evaluate(_request(PLANAR))
    assert window.metadata["active_space"]["active_mo_indices"] == [13, 14, 15, 16, 17, 18]


def test_pi_selection_with_a_stretched_bond():
    """A hot C5-H bond stretched past the bonding distance leaves C5 two neighbours (seen in a
    PSB3 trajectory); the pi selection uses the plane through C5 and them."""
    stretched = PLANAR_ANGSTROM.copy()
    bond = stretched[13] - stretched[5]
    stretched[13] = stretched[5] + bond * 1.5 / np.linalg.norm(bond)
    assert len(bonded_neighbours(NUMBERS, stretched)[5]) == 2
    provider = _provider(active_space_selection="pi", active_space_pi_atoms=[0, 1, 2, 3, 4, 5])
    result = provider.evaluate(_request(stretched * BOHR_PER_ANGSTROM))
    space = result.metadata["active_space"]
    assert space["source"] == "pi_selection" and len(space["active_mo_indices"]) == 6
    assert min(space["selection"]["pi_weights"]) > 0.5


def test_explicit_index_list_applies_to_every_molecule_of_a_batch():
    provider = _provider(active_mo_indices=PI_SPACE)
    batch = provider.evaluate_batch([_request(PLANAR), _request(_twisted(10.0))])
    single = provider.evaluate(_request(PLANAR))
    np.testing.assert_allclose(batch[0].energies.cpu(), single.energies.cpu(), atol=1e-9)


def test_seed_starts_a_new_basis_function_on_its_relatives_space():
    provider = _provider(active_space_selection="pi")
    parent = provider.evaluate(_request(_twisted(30.0)))
    nearby = _twisted(33.0)
    tracked = provider.evaluate(_request(nearby, previous=parent.wavefunction))
    child = provider.evaluate(_request(nearby, seed=parent.wavefunction))
    assert tracked.metadata["active_space"]["source"] == "previous"
    assert child.metadata["active_space"]["source"] == "seed"
    assert (
        child.metadata["active_space"]["active_mo_indices"]
        == (tracked.metadata["active_space"]["active_mo_indices"])
    )
    np.testing.assert_allclose(child.energies.cpu(), tracked.energies.cpu(), atol=1e-10)
    # a seed is not a history: no continuity diagnostics against it
    assert child.metadata["ci_root_diagonal_overlaps"] is None


def test_seed_overrides_the_static_space_without_pi_selection():
    provider = _provider(active_mo_indices=PI_SPACE)
    parent = provider.evaluate(_request(PLANAR))
    child = provider.evaluate(_request(PLANAR + 0.01, seed=parent.wavefunction))
    fresh = _provider().evaluate(_request(PLANAR + 0.01))
    assert child.metadata["active_space"]["source"] == "seed"
    assert child.metadata["active_space"]["active_mo_indices"] == PI_SPACE
    assert fresh.metadata["active_space"]["active_mo_indices"] != PI_SPACE


def test_pi_selection_needs_state_tracking():
    with pytest.raises(Exception, match="state_tracking"):
        _provider(active_space_selection="pi", fomo_kT=1.2)


def test_explicit_index_list_from_the_input_file(tmp_path):
    from aims_berry.config import load_config

    xyz = tmp_path / "psb3.xyz"
    lines = [str(len(ATOMS)), "PSB3"]
    lines += [f"{a} {x:.8f} {y:.8f} {z:.8f}" for a, (x, y, z) in zip(ATOMS, PLANAR_ANGSTROM)]
    xyz.write_text("\n".join(lines) + "\n")
    deck = tmp_path / "aims.in"
    deck.write_text(
        "provider seqm\ngeometry psb3.xyz\ngeometry_units angstrom\nnum_states 3\n"
        "initial_state 1\ntime_step 10 au\nsimulation_time 10 au\ncharge 1\n"
        "electronic_method casci\nprovider_option active_mo_indices 9 13 15 16 18 22\n"
        "provider_option active_space_selection pi\nprovider_option active_space_pi_atoms 0 1 2 3 4 5\n"
    )
    provider = from_config(load_config(deck))
    assert provider._base_parameters["casci"]["active_mo_indices"] == PI_SPACE
    assert provider.pi_atoms == (0, 1, 2, 3, 4, 5)
    assert provider.charge == 1


def _out_of_plane(geometry, amplitude):
    """Wag H(C2) and H(C4) out of the molecular (yz) plane, in opposite senses."""
    displaced = geometry.copy()
    displaced[9, 0] += amplitude
    displaced[11, 0] -= amplitude
    return displaced


def _curvature(provider, step=0.002 * BOHR_PER_ANGSTROM):
    """Second difference of E(S0) along the wag, every point tracked from the planar one."""
    centre = provider.evaluate(_request(PLANAR))
    energies = [
        float(
            provider.evaluate(
                _request(_out_of_plane(PLANAR, sign * step), previous=centre.wavefunction)
            ).energies[0]
        )
        for sign in (1.0, -1.0)
    ]
    return (sum(energies) - 2 * float(centre.energies[0])) / step**2


def test_avas_rotation_removes_the_canonical_active_space_artefact():
    """The [6,6] pi space holds MO 22, 0.02 eV from a sigma* MO; with canonical MOs the
    out-of-plane wag mixes them and the CASCI S0 curvature explodes, with AVAS it does not."""
    canonical = _curvature(_provider(active_space_selection="pi"))
    avas = _curvature(_provider(active_space_selection="pi", active_space_rotation="avas"))
    assert canonical > 100 * avas > 0  # measured: 25.8 vs 0.052 Eh/bohr^2


def test_avas_gradients_and_couplings_match_finite_differences():
    from seqm.tracking.wavefunction_overlaps import state_overlaps

    provider = _provider(active_space_selection="pi", active_space_rotation="avas")
    geometry = _twisted(30.0) + 0.03 * np.random.default_rng(2).normal(size=PLANAR.shape)
    canonical = _provider(active_space_selection="pi").evaluate(_request(geometry))

    def request(point, previous=None):
        return dataclasses.replace(_request(point, previous=previous), gradient_states=(0, 1, 2))

    seeded = provider.evaluate(request(geometry))
    selection = seeded.metadata["active_space"]["selection"]
    assert selection["rule"] == "pi/avas"
    assert (
        sum(selection["pi_weights"])
        >= sum(canonical.metadata["active_space"]["selection"]["pi_weights"]) - 1e-3
    )
    centre = provider.evaluate(request(geometry, seeded.wavefunction))
    direction = np.random.default_rng(7).normal(size=PLANAR.shape)
    direction /= np.linalg.norm(direction)
    step = 1.0e-3
    plus, minus = (
        provider.evaluate(request(geometry + sign * step * direction, centre.wavefunction))
        for sign in (1.0, -1.0)
    )
    numeric = (plus.energies - minus.energies).cpu().numpy() / (2 * step)
    analytic = np.einsum("sax,ax->s", centre.gradients.cpu().numpy(), direction)
    np.testing.assert_allclose(analytic, numeric, atol=2e-6)
    reference = centre.wavefunction.payload["wavefunction"]
    overlap = [
        state_overlaps([reference], [result.wavefunction.payload["wavefunction"]])[0].cpu().numpy()
        for result in (plus, minus)
    ]
    numeric_nac = (overlap[0] - overlap[1]) / (2 * step)
    analytic_nac = np.einsum("ijax,ax->ij", centre.nacs.real.cpu().numpy(), direction)
    for bra, ket in ((0, 1), (0, 2), (1, 2)):
        assert analytic_nac[bra, ket] == pytest.approx(numeric_nac[bra, ket], abs=2e-5)


def test_pinned_reference_reproduces_the_provider_surface():
    from seqm.ElectronicStructure import ElectronicStructure
    from seqm.Molecule import Molecule
    from seqm.seqm_functions.constants import Constants

    provider = _provider(active_space_selection="pi", active_space_rotation="avas")
    centre = provider.evaluate(_request(PLANAR))
    point = _out_of_plane(PLANAR, 0.01)
    tracked = provider.evaluate(_request(point, previous=centre.wavefunction))
    parameters = provider.seqm_parameters(NUMBERS, around=centre)
    assert parameters["casci"]["state_reference"][0]["avas_response"] is True
    molecule = Molecule(
        Constants(),
        parameters,
        torch.tensor(point / BOHR_PER_ANGSTROM)[None],
        torch.tensor(NUMBERS)[None],
        charges=1,
        mult=1,
    )
    energies = ElectronicStructure(parameters).compute(molecule, forces=False)
    np.testing.assert_allclose(
        energies.exc_data["total_energy"][0, :3].cpu().numpy() / HARTREE_EV,
        tracked.energies.cpu().numpy(),
        atol=1e-9,
    )


def _pi_axes_provider(**interface):
    return _provider(
        active_space_rotation="avas",
        active_space_target="pi_axes",
        active_space_pi_atoms=[0, 1, 2, 3, 4, 5],
        active_space_window=5.0,
        **interface,
    )


def test_pi_axes_target_depends_on_the_geometry_alone():
    provider = _pi_axes_provider()
    start = provider.evaluate(_request(PLANAR))
    assert start.metadata["active_space"]["source"] == "pi_axes"
    point = _twisted(30.0)
    tracked = provider.evaluate(_request(point, previous=start.wavefunction))
    fresh = provider.evaluate(_request(point))
    assert tracked.metadata["active_space"]["source"] == "previous"
    assert tracked.metadata["ci_root_diagonal_overlaps"] is not None  # the roots stay tracked
    np.testing.assert_allclose(tracked.energies.cpu(), fresh.energies.cpu(), atol=1e-9)


def test_pi_axes_target_with_a_window_has_the_exact_gradient():
    provider = _pi_axes_provider()
    geometry = _twisted(60.0) + 0.03 * np.random.default_rng(3).normal(size=PLANAR.shape)
    centre = provider.evaluate(_request(geometry))
    direction = np.random.default_rng(8).normal(size=PLANAR.shape)
    direction /= np.linalg.norm(direction)
    step = 1.0e-3
    plus, minus = (
        provider.evaluate(
            _request(geometry + sign * step * direction, previous=centre.wavefunction)
        )
        for sign in (1.0, -1.0)
    )
    numeric = float(plus.energies[1] - minus.energies[1]) / (2 * step)
    analytic = float(np.einsum("ax,ax->", centre.gradients[1].cpu().numpy(), direction))
    assert analytic == pytest.approx(numeric, abs=5e-6)


def test_pi_axes_target_in_the_pinned_parameters():
    from seqm.ElectronicStructure import ElectronicStructure
    from seqm.Molecule import Molecule
    from seqm.seqm_functions.constants import Constants

    provider = _pi_axes_provider()
    point = _twisted(45.0)
    expected = provider.evaluate(_request(point))
    parameters = provider.seqm_parameters(NUMBERS)
    reference = parameters["casci"]["state_reference"][0]
    assert callable(reference["C_active"]) and reference["avas_energy_width"] == 5.0
    molecule = Molecule(
        Constants(),
        parameters,
        torch.tensor(point / BOHR_PER_ANGSTROM)[None],
        torch.tensor(NUMBERS)[None],
        charges=1,
        mult=1,
    )
    energies = ElectronicStructure(parameters).compute(molecule, forces=False)
    np.testing.assert_allclose(
        energies.exc_data["total_energy"][0, :3].cpu().numpy() / HARTREE_EV,
        expected.energies.cpu().numpy(),
        atol=1e-9,
    )


@pytest.mark.parametrize(
    ("interface", "message"),
    [
        ({"active_space_target": "pi_axes", "active_space_pi_atoms": [0, 1]}, "pi_axes needs"),
        (
            {"active_space_target": "pi_axes", "active_space_rotation": "avas"},
            "pi_axes needs",
        ),
        ({"active_space_target": "fresh"}, "must be 'tracked' or 'pi_axes'"),
        ({"active_space_window": 5.0}, "active_space_window needs"),
        ({"active_space_window": -1.0, "active_space_rotation": "avas"}, "active_space_window"),
    ],
)
def test_active_space_target_and_window_are_validated(interface, message):
    with pytest.raises(ElectronicStructureError, match=message):
        _provider(**interface)
