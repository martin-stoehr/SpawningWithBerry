"""PySEQM provider: units, batching, phase continuity, and persistence."""

import dataclasses
import inspect
import json

import numpy as np
import pytest
import torch

from aims_berry import backend as B
from aims_berry.config import BOHR_PER_ANGSTROM
from aims_berry.electronic.base import (
    ElectronicProperties,
    ElectronicStructureError,
    ElectronicStructureRequest,
    WavefunctionState,
)

pytest.importorskip("seqm")
from aims_berry.electronic.seqm import SeqmProvider

pytestmark = pytest.mark.seqm

ATOMS = ("C", "C", "H", "H", "H", "H")
NUMBERS = (6, 6, 1, 1, 1, 1)
# Deliberately not sorted by atomic number: the provider must reorder internally.
UNSORTED = ("H", "C", "H", "H", "C", "H")
PLANAR = (
    np.array(
        [
            [-0.6695, 0.0, 0.0],
            [0.6695, 0.0, 0.0],
            [-1.2321, 0.9289, 0.0],
            [-1.2321, -0.9289, 0.0],
            [1.2321, 0.9289, 0.0],
            [1.2321, -0.9289, 0.0],
        ]
    )
    * BOHR_PER_ANGSTROM
)


def _distorted(seed=1, scale=0.15):
    return PLANAR + scale * np.random.default_rng(seed).normal(size=PLANAR.shape)


def _request(geometry, *, atoms=ATOMS, gradients=True, previous=None, active=1):
    numbers = [{"C": 6, "H": 1}[atom] for atom in atoms]
    properties = {ElectronicProperties.ENERGIES, ElectronicProperties.NACS}
    if gradients:
        properties.add(ElectronicProperties.GRADIENTS)
    return ElectronicStructureRequest(
        atoms=atoms,
        atomic_numbers=numbers,
        geometry=geometry,
        states=(0, 1, 2),
        properties=frozenset(properties),
        active_state=active,
        time=0.0,
        previous=previous,
        gradient_states=(0, 1, 2) if gradients else None,
        nac_pairs=((0, 1), (0, 2), (1, 2)),
    )


@pytest.fixture(scope="module")
def provider():
    return SeqmProvider(states=3, parameters={"scf_eps": 1e-12})


def test_gradients_match_energy_differences_in_atomic_units(provider):
    geometry = _distorted()
    result = provider.evaluate(_request(geometry))
    step = 1e-4 * BOHR_PER_ANGSTROM
    displaced = []
    for atom in range(6):
        for axis in range(3):
            for sign in (1.0, -1.0):
                point = geometry.copy()
                point[atom, axis] += sign * step
                displaced.append(_request(point, gradients=False))
    energies = torch.stack([value.energies for value in provider.evaluate_batch(displaced)])
    energies = B.to_numpy(energies).reshape(6, 3, 2, 3)
    finite = (energies[:, :, 0] - energies[:, :, 1]) / (2 * step)
    analytic = B.to_numpy(result.gradients)
    for state in range(3):
        # Unit errors would be O(1) factors; the residual is O(h^2) truncation.
        error = np.max(np.abs(analytic[state] - finite[..., state]))
        assert error < 1e-4 * np.max(np.abs(analytic[state]))
    nacs = B.to_numpy(result.nacs)
    assert np.allclose(nacs, -nacs.transpose(1, 0, 2, 3).conj())
    assert bool(result.nac_mask[0, 1]) and bool(result.nac_mask[1, 2])


def test_fomo_gradients_match_energy_differences_and_batch_sizes_may_change():
    fomo = SeqmProvider(states=3, parameters={"scf_eps": 1e-12, "occ_mode": 2, "occ_kT": 0.5})
    assert not fomo.state_tracking
    geometry = _distorted(seed=8)
    result = fomo.evaluate_batch([_request(geometry), _request(_distorted(seed=9))])[0]
    assert result.metadata["provider_events"] == []  # untracked: nothing to record per call
    step = 1e-4 * BOHR_PER_ANGSTROM
    displaced = []
    for atom in range(6):
        for axis in range(3):
            for sign in (1.0, -1.0):
                point = geometry.copy()
                point[atom, axis] += sign * step
                displaced.append(_request(point, gradients=False))
    energies = B.to_numpy(torch.stack([v.energies for v in fomo.evaluate_batch(displaced)]))
    finite = (energies.reshape(6, 3, 2, 3)[:, :, 0] - energies.reshape(6, 3, 2, 3)[:, :, 1]) / (
        2 * step
    )
    analytic = B.to_numpy(result.gradients)
    for state in range(3):
        error = np.max(np.abs(analytic[state] - finite[..., state]))
        assert error < 1e-4 * np.max(np.abs(analytic[state]))


def test_batch_matches_single_and_atom_order_is_restored(provider):
    geometries = [_distorted(seed) for seed in (2, 3, 4)]
    batched = provider.evaluate_batch([_request(g) for g in geometries])
    single = provider.evaluate(_request(geometries[1]))
    assert torch.allclose(batched[1].energies, single.energies, atol=1e-12, rtol=0)
    assert torch.allclose(batched[1].gradients, single.gradients, atol=1e-9, rtol=0)
    assert torch.allclose(batched[1].nacs.abs(), single.nacs.abs(), atol=1e-8, rtol=0)

    permutation = [2, 0, 3, 5, 1, 4]  # UNSORTED[i] == ATOMS[permutation[i]]
    assert tuple(ATOMS[i] for i in permutation) == UNSORTED
    shuffled = provider.evaluate(_request(geometries[1][permutation], atoms=UNSORTED))
    assert torch.allclose(shuffled.energies, single.energies, atol=1e-10, rtol=0)
    assert torch.allclose(shuffled.gradients, single.gradients[:, permutation], atol=1e-8, rtol=0)


def test_root_phases_follow_the_previous_step(provider):
    geometry = _distorted(seed=5)
    first = provider.evaluate(_request(geometry))
    moved = geometry + 2e-3
    tracked = provider.evaluate(_request(moved, previous=first.wavefunction))
    assert min(tracked.metadata["ci_root_diagonal_overlaps"]) > 0.99
    # Phase-tracked couplings are continuous with the previous step.
    for bra, ket in ((0, 1), (0, 2), (1, 2)):
        before, after = first.nacs[bra, ket].real, tracked.nacs[bra, ket].real
        assert float(torch.sum(before * after)) > 0
    # A lookup by identifier (as after a restart) gives the same continuity data.
    by_id = provider.evaluate(
        _request(moved, previous=WavefunctionState(first.wavefunction.identifier))
    )
    assert torch.allclose(by_id.nacs, tracked.nacs, atol=1e-8, rtol=0)


def test_checkpoint_round_trip_restores_referenced_wavefunctions(provider, tmp_path):
    result = provider.evaluate(_request(_distorted(seed=6)))
    identifier = result.wavefunction.identifier
    provider.set_checkpoint_references(frozenset({identifier}))
    metadata = provider.dump_state(tmp_path)
    fresh = SeqmProvider(states=3, parameters={"scf_eps": 1e-12})
    fresh.load_state(tmp_path, metadata)
    assert set(fresh._states) == {identifier}
    continued = fresh.evaluate(
        _request(_distorted(seed=6) + 1e-3, previous=WavefunctionState(identifier))
    )
    assert continued.metadata["ci_root_diagonal_overlaps"] is not None


def test_batch_members_report_only_their_requested_gradients(provider):
    def single_state(geometry, state):
        request = _request(geometry, active=state)
        return ElectronicStructureRequest(
            **{
                **{field: getattr(request, field) for field in request.__dataclass_fields__},
                "gradient_states": (state,),
            }
        )

    geometry = _distorted(seed=10)
    on_s0, on_s1 = provider.evaluate_batch([single_state(geometry, 0), single_state(geometry, 1)])
    alone = provider.evaluate(single_state(geometry, 1))
    assert on_s0.gradient_mask.tolist() == [True, False, False]
    assert on_s1.gradient_mask.tolist() == [False, True, False]
    assert torch.allclose(on_s1.gradients[1], alone.gradients[1], atol=1e-9, rtol=0)


def test_tbf_and_centroid_requests_share_one_engine_call(provider):
    tbf = _request(_distorted(seed=12))
    centroid = _request(_distorted(seed=13), gradients=False)
    calls = provider.engine_calls
    mixed = provider.evaluate_batch([tbf, centroid])
    assert provider.engine_calls == calls + 1
    assert mixed[1].gradients is None and mixed[1].gradient_mask is None
    alone = provider.evaluate(centroid)
    assert torch.allclose(mixed[1].energies, alone.energies, atol=1e-12, rtol=0)
    assert torch.allclose(mixed[1].nacs.abs(), alone.nacs.abs(), atol=1e-8, rtol=0)
    assert torch.allclose(mixed[0].gradients, provider.evaluate(tbf).gradients, atol=1e-9, rtol=0)


def test_screened_pairs_are_masked(provider):
    request = _request(_distorted(seed=7))
    request = ElectronicStructureRequest(
        **{
            **{field: getattr(request, field) for field in request.__dataclass_fields__},
            "nac_gap_threshold": 1e-6,
        }
    )
    result = provider.evaluate(request)
    assert not bool(torch.any(result.nac_mask))
    assert len(result.metadata["screened_nac_pairs"]) == 3


@pytest.fixture(scope="module")
def cvx():
    return SeqmProvider(states=3, parameters={"scf_converger": [4, {}], "cvx_ci": {}})


def test_cvx_gradients_warm_starts_and_batches(cvx):
    # CVX S1/S2 stay close in near-planar ethylene; at seed 1 they are almost degenerate
    # (|d12| ~ 16 /A) and finite differences lose accuracy, so use a better-resolved geometry.
    geometry = _distorted(seed=11, scale=0.05)
    centre = cvx.evaluate(_request(geometry))
    assert "warm_start" in centre.wavefunction.payload
    step = 1e-4 * BOHR_PER_ANGSTROM
    displaced = []
    for atom in range(6):
        for axis in range(3):
            for sign in (1.0, -1.0):
                point = geometry.copy()
                point[atom, axis] += sign * step
                displaced.append(_request(point, gradients=False, previous=centre.wavefunction))
    results = cvx.evaluate_batch(displaced)  # warm-started batch after a 1-molecule call
    energies = B.to_numpy(torch.stack([value.energies for value in results])).reshape(6, 3, 2, 3)
    finite = (energies[:, :, 0] - energies[:, :, 1]) / (2 * step)
    analytic = B.to_numpy(centre.gradients)
    for state in range(3):
        error = np.max(np.abs(analytic[state] - finite[..., state]))
        assert error < 1e-4 * np.max(np.abs(analytic[state]))
    single = cvx.evaluate(
        _request(displaced[5].geometry, gradients=False, previous=centre.wavefunction)
    )
    assert torch.allclose(single.energies, results[5].energies, atol=1e-9, rtol=0)
    cold = cvx.evaluate(_request(displaced[5].geometry, gradients=False))  # no stale references
    assert torch.allclose(cold.energies, results[5].energies, atol=1e-7, rtol=0)


def test_a_seeded_cvx_request_starts_from_its_relatives_warm_start(cvx, monkeypatch):
    """A spawned child (no history, seeded with its parent) is warm-started from the parent's
    CVX solution, and lands where continuing the parent would."""
    parent = cvx.evaluate(_request(_distorted(seed=11, scale=0.05)))
    nearby = _distorted(seed=11, scale=0.05) + 0.002
    continued = cvx.evaluate(_request(nearby, previous=parent.wavefunction))

    calls = []
    compute = cvx._compute

    def recording_compute(*args, **kwargs):
        arguments = inspect.signature(compute).bind(*args, **kwargs).arguments
        calls.append(arguments.get("warm_start"))
        return compute(*args, **kwargs)

    monkeypatch.setattr(cvx, "_compute", recording_compute)
    child = cvx.evaluate(dataclasses.replace(_request(nearby), seed=parent.wavefunction))
    cold = cvx.evaluate(_request(nearby))
    seeded_warm_start, cold_warm_start = calls
    assert seeded_warm_start is not None and cold_warm_start is None
    assert torch.allclose(child.energies, continued.energies, atol=1e-9, rtol=0)
    assert child.metadata["ci_root_diagonal_overlaps"] is None  # a seed is not a history
    assert torch.allclose(child.energies, cold.energies, atol=1e-7, rtol=0)


def test_cvx_convergence_failures_say_what_failed(cvx):
    message = cvx._convergence_failure(
        {
            "converged": torch.tensor([True, False]),
            "states_not_converged": torch.tensor([[False, False, False], [False, True, False]]),
            "initial_orbital_gap": torch.tensor([1.3, 0.05]),
        },
        1,
    )
    assert "CVX-HF reference" in message and "CVX states [1]" in message
    assert "0.050 eV" in message and "ill-conditioned" in message
    assert "SCF" not in message
    assert "from scratch (no warm start)" in message
    warm = cvx._convergence_failure(
        {"converged": torch.tensor([False]), "iterations": torch.tensor([100])}, 0, True
    )
    assert "in 100 iterations, started from the previous step's solution" in warm


def test_casci_convergence_failures_tell_the_scf_from_the_ci():
    """PySEQM's CASCI flag is the SCF's OR an unconverged required CI root; the error says which."""
    unreachable = SeqmProvider(
        states=3,
        parameters={
            "scf_eps": 1e-12,
            "casci": {"active_mo_indices": "homo-1:lumo+1", "davidson_tol": 1e-40},
        },
    )
    with pytest.raises(ElectronicStructureError) as failure:
        unreachable.evaluate(_request(_distorted()))
    message = str(failure.value)
    assert message.startswith("seqm CASCI roots [0, 1, 2] (energy order) did not converge")
    assert "davidson_tol 1e-40" in message and message.endswith("the SCF converged")
    assert not failure.value.retryable

    flags = {
        "scf_not_converged": torch.tensor([False, True]),
        "ci_not_converged": torch.tensor([[False, True, True, True], [True, True, True, True]]),
        "ci_required_roots": torch.tensor([True, True, True, False]),  # one buffer root
        "ci_residuals": torch.tensor([[1e-12, 2e-8, 3e-7, 1.0], [1.0, 1.0, 1.0, 1.0]]),
    }
    ci = unreachable._convergence_failure({}, 0, convergence=flags)
    assert ci.startswith("seqm CASCI roots [1, 2] (energy order)") and "2.0e-08, 3.0e-07" in ci
    assert unreachable._convergence_failure({}, 1, convergence=flags) == (
        "seqm SCF did not converge"
    )
    assert "SCF or CASCI" in unreachable._convergence_failure({}, 0, convergence={})


def test_cvx_results_record_how_the_reference_was_found(cvx):
    """Per evaluation: warm start or not, iterations, projected and lowest orbital-Hessian roots."""
    geometry = _distorted(seed=11, scale=0.05)
    first = cvx.evaluate(_request(geometry))
    second = cvx.evaluate(_request(geometry + 0.002, previous=first.wavefunction))
    for result, warm in ((first, False), (second, True)):
        record = result.metadata["cvx"]
        assert record["warm_started"] is warm and record["reference_converged"]
        assert record["iterations"] >= 1 and record["n_proj"] == len(
            record["projected_eigenvalues_eV"]
        )
        lowest = sorted(record["lowest_hessian_eigenvalues_eV"])[: record["n_proj"]]
        assert record["projects_lowest"] == np.allclose(
            sorted(record["projected_eigenvalues_eV"]), lowest, atol=1e-6, rtol=0
        )
    json.dumps(second.metadata["cvx"])  # stored with the run's history


def test_cvx_doubles_phases_tracking_and_checkpoints(tmp_path):
    """CVX with window doubles: root phases include the doubles, the tracking reference reuses the
    payload wavefunction (stored once), and both survive a checkpoint round trip."""
    from seqm.tracking.wavefunction_overlaps import state_overlaps

    from aims_berry.electronic.seqm import _phase_wavefunction

    parameters = {"scf_converger": [4, {}], "cvx_ci": {"doubles": True, "doubles_window": [1, 1]}}
    provider = SeqmProvider(states=3, parameters=parameters)
    geometry = _distorted(seed=11, scale=0.05)
    first = provider.evaluate(_request(geometry))
    payload = first.wavefunction.payload
    wavefunction = payload["wavefunction"]
    assert (
        wavefunction["doubles"] is not None and payload["state_reference"]["wavefunction"] is None
    )
    signs = torch.tensor([1.0, -1.0, -1.0], dtype=wavefunction["weights"].dtype)
    flipped = _phase_wavefunction(wavefunction, signs)
    assert torch.allclose(
        state_overlaps([wavefunction], [flipped])[0], torch.diag(signs), atol=1e-10, rtol=0
    )
    tracked = provider.evaluate(_request(geometry + 2e-3, previous=first.wavefunction))
    assert min(tracked.metadata["ci_root_diagonal_overlaps"]) > 0.99
    assert tracked.metadata["tracked_state_order"] == [0, 1, 2]
    provider.set_checkpoint_references(frozenset({tracked.wavefunction.identifier}))
    metadata = provider.dump_state(tmp_path)
    fresh = SeqmProvider(states=3, parameters=parameters)
    fresh.load_state(tmp_path, metadata)
    continued = fresh.evaluate(
        _request(geometry + 4e-3, previous=WavefunctionState(tracked.wavefunction.identifier))
    )
    assert min(continued.metadata["ci_root_diagonal_overlaps"]) > 0.99
    for bra, ket in ((0, 1), (0, 2), (1, 2)):
        before, after = tracked.nacs[bra, ket].real, continued.nacs[bra, ket].real
        assert float(torch.sum(before * after)) > 0


def test_pyseqm_parameters_reach_pyseqm_unchanged():
    """The provider's parameters are PySEQM's own; it adds only elements and the number of states.
    The keyword format's ``provider_option cvx_<key>`` are translated into ``cvx_ci``."""
    from aims_berry.electronic.seqm import legacy_settings

    native = {"scf_converger": [4, {}], "cvx_ci": {"n_proj": 2, "auto_n_proj": False}}
    provider = SeqmProvider(states=3, parameters=native)
    parameters = provider.seqm_parameters([6, 6, 1, 1, 1, 1])
    info = parameters["cvx_ci"]
    assert (info["n_proj"], info["auto_n_proj"], info["n_states"]) == (2, False, 3)
    assert parameters["scf_converger"] == [4, {}] and parameters["elements"] == [0, 1, 6]
    translated, interface = legacy_settings({"cvx_n_proj": 2, "warm_start": True}, "cvx")
    assert translated == {"cvx_ci": {"enable": True, "n_proj": 2}}
    assert interface == {"warm_start": True}
    with pytest.raises(ElectronicStructureError, match="n_states 2 differs"):
        SeqmProvider(states=3, parameters={"cvx_ci": {"n_states": 2}})
    with pytest.raises(ElectronicStructureError, match="one enabled excited-state block"):
        SeqmProvider(states=3, parameters={"cvx_ci": {}, "casci": {}})
    # PySEQM's former names select the same block, and so does excited_states with a method.
    for former in ({"cvx_info": {"n_proj": 2}}, {"excited_states": {"method": "cvx", "n_proj": 2}}):
        named = SeqmProvider(states=3, parameters=former)
        assert named.excited_method == "cvx" and named._base_parameters["cvx_ci"]["n_proj"] == 2
        assert not {"cvx_info", "excited_states"} & set(named._base_parameters)
    # As in PySEQM, a disabled block does not select its method.
    disabled = {"cvx_ci": {"enable": False}, "casci": {"enable": True}}
    assert SeqmProvider(states=3, parameters=disabled).excited_method == "casci"
    with pytest.raises(ElectronicStructureError, match="no enabled excited-state block"):
        SeqmProvider(states=3, parameters={"cvx_ci": {"enable": False}})
    with pytest.raises(ElectronicStructureError, match="unknown settings"):
        SeqmProvider(states=3, interface={"warm_starts": True})
    result = provider.evaluate(_request(_distorted(seed=11, scale=0.05)))
    assert result.metadata["cvx"]["n_proj"] == 2


def test_a_reselected_lowest_cvx_root_is_an_event(cvx):
    """A warm start that follows a mode which is not the lowest any more: PySEQM re-selects the lowest
    (warm_root_check), and the provider reports it with a hint for a failed continuity check."""
    geometry = _distorted(seed=11, scale=0.05)
    two = SeqmProvider(
        states=3, parameters={"scf_converger": [4, {}], "cvx_ci": {"n_proj": 2}}
    ).evaluate(_request(geometry))
    warm = dict(two.wavefunction.payload["warm_start"])
    second = torch.zeros_like(warm["r"])
    second[0] = warm["r"][1]  # follow the second mode with one projected vector
    warm["r"] = second
    first = cvx.evaluate(_request(geometry))
    previous = dataclasses.replace(
        first.wavefunction, payload={**first.wavefunction.payload, "warm_start": warm}
    )
    result = cvx.evaluate(_request(geometry, previous=previous))
    assert result.metadata["cvx"]["lowest_root_reselected"]
    assert result.metadata["cvx"]["projects_lowest"]
    (event,) = [
        e for e in result.metadata["provider_events"] if e["kind"] == "seqm_cvx_lowest_root_change"
    ]
    assert event["hessian_gap_eV"] > 0 and event["n_proj"] == 1
    json.dumps(event)
    assert not first.metadata["cvx"]["lowest_root_reselected"]
    from aims_berry.electronic.seqm import _lowest_root_change_note

    note = _lowest_root_change_note(event)
    assert "lowest orbital-Hessian mode" in note and "n_proj: 2" in note
    assert event["continuity_hint"] == note


def test_a_change_of_projected_cvx_vectors_is_an_event(cvx):
    """PySEQM decides the number of projected vectors per call; a TBF whose number differs from its
    previous step's gets an event (both directions), with a hint for a failed continuity check."""
    geometry = _distorted(seed=11, scale=0.05)
    first = cvx.evaluate(_request(geometry))
    assert first.wavefunction.payload["cvx_n_proj"] == first.metadata["cvx"]["n_proj"] == 1
    same = cvx.evaluate(_request(geometry + 0.002, previous=first.wavefunction))
    assert not [
        e for e in same.metadata["provider_events"] if e["kind"] == "seqm_cvx_projection_change"
    ]
    previous = dataclasses.replace(
        first.wavefunction, payload={**first.wavefunction.payload, "cvx_n_proj": 2}
    )
    changed = cvx.evaluate(_request(geometry + 0.002, previous=previous))
    (event,) = [
        e for e in changed.metadata["provider_events"] if e["kind"] == "seqm_cvx_projection_change"
    ]
    assert (event["from_n_proj"], event["to_n_proj"]) == (2, 1)
    assert event["hessian_gap_eV"] > 0
    json.dumps(event)
    from aims_berry.electronic.seqm import _projection_change_note

    note = _projection_change_note(event)
    assert "changed 2 -> 1" in note and "jump" in note
    assert event["continuity_hint"] == note


@pytest.mark.filterwarnings("ignore:The PyTorch API of nested tensors:UserWarning")
def test_ground_state_hessian_matches_finite_differences(provider):
    geometry = _distorted(seed=11, scale=0.05)
    request = dataclasses.replace(
        _request(geometry, active=0),
        properties=frozenset(
            {
                ElectronicProperties.ENERGIES,
                ElectronicProperties.GRADIENTS,
                ElectronicProperties.HESSIAN,
            }
        ),
        gradient_states=(0,),
        nac_pairs=None,
    )
    hessian = B.to_numpy(provider.evaluate(request).hessian)
    np.testing.assert_allclose(hessian, hessian.T, atol=1e-10)
    direction = np.random.default_rng(5).normal(size=geometry.shape)
    direction /= np.linalg.norm(direction)
    step = 1e-3
    gradients = [
        B.to_numpy(
            provider.evaluate(
                _request(geometry + sign * step * direction, gradients=True, active=0)
            ).gradients[0]
        ).reshape(-1)
        for sign in (1.0, -1.0)
    ]
    numeric = (gradients[0] - gradients[1]) / (2 * step)
    np.testing.assert_allclose(hessian @ direction.reshape(-1), numeric, atol=2e-6)
    with pytest.raises(Exception, match="ground state only"):
        provider.evaluate(dataclasses.replace(request, active_state=1, gradient_states=(1,)))
