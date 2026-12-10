"""Ensemble members keep their wavefunction history in a shared provider's store.

A provider that stores payloads by identifier (as the seqm and pyscf providers do) is shared by all members;
across processes only the identifiers travel.  Every request that names a previous wavefunction must find it,
whatever the other members checkpoint in the meantime; a missing one would silently restart that basis
function's electronic structure from scratch (no warm start, no tracking, no continuity gates).
"""

import pickle
import uuid

import pytest
from test_ensemble_batching import _base, localized_coupling

from aims_berry import CallableProvider, ProviderCapabilities
from aims_berry.electronic.base import BaseProvider, WavefunctionState
from aims_berry.ensemble import member_configs, run_ensemble


class StoringProvider(BaseProvider):
    """Toy provider with a wavefunction store; records whether each `previous` was found."""

    capabilities = ProviderCapabilities(nacs=True)

    def __init__(self):
        self.inner = CallableProvider(localized_coupling, capabilities=self.capabilities)
        self._states = {}
        self._checkpoint_references = None
        self.lookups = []  # (identifier, found) for every request that names a previous wavefunction

    def set_checkpoint_references(self, identifiers):
        self._checkpoint_references = frozenset(identifiers)
        self._states = {k: v for k, v in self._states.items() if k in self._checkpoint_references}

    def adopt_wavefunction(self, wavefunction):
        if wavefunction is not None and isinstance(wavefunction.payload, dict):
            self._states[wavefunction.identifier] = wavefunction.payload

    def dump_state(self, directory):
        states = self._states
        if self._checkpoint_references is not None:
            states = {k: v for k, v in states.items() if k in self._checkpoint_references}
        (directory / "toy_wavefunctions.pkl").write_bytes(pickle.dumps(states))
        return {"wavefunctions": "toy_wavefunctions.pkl", "count": len(states)}

    def load_state(self, directory, metadata):
        self._states.clear()
        if metadata.get("wavefunctions"):
            self._states.update(pickle.loads((directory / metadata["wavefunctions"]).read_bytes()))

    def evaluate(self, request):
        previous = request.previous
        if previous is not None:
            found = isinstance(previous.payload, dict) or previous.identifier in self._states
            self.lookups.append((previous.identifier, found))
        result = self.inner.evaluate(request)
        identifier = uuid.uuid4().hex
        payload = {"x": float(request.geometry[0, 0])}
        self._states[identifier] = payload
        result.wavefunction = WavefunctionState(identifier, payload)
        return result


@pytest.mark.parametrize("transport", ["threads", "processes"])
def test_members_always_find_their_previous_wavefunction(tmp_path, transport):
    configs = member_configs(_base(tmp_path), seeds=[3, 4, 5], root=tmp_path / transport)
    provider = StoringProvider()
    options = (
        {"cpu_workers": 3, "member_threads": 1, "server_threads": 1}
        if transport == "processes"
        else {}
    )
    ensemble = run_ensemble(configs, provider, transport=transport, max_wait=5.0, **options)
    assert not ensemble.failed, ensemble.results
    assert provider.lookups, "no request named a previous wavefunction"
    missing = [identifier for identifier, found in provider.lookups if not found]
    assert not missing, (
        f"{len(missing)} of {len(provider.lookups)} previous wavefunctions were not found"
    )
    # released ones are gone: each member keeps the wavefunctions of its two latest step snapshots
    assert len(provider._states) <= 2 * len(configs), len(provider._states)


def test_the_store_does_not_grow_with_the_run(tmp_path):
    sizes = []
    for time in (6.0, 24.0):
        base = _base(tmp_path).with_changes(
            dynamics={"simulation_time": time}, output={"run_directory": tmp_path / f"t{time:g}"}
        )
        provider = StoringProvider()
        ensemble = run_ensemble(
            member_configs(base, seeds=[3, 4, 5]),
            provider,
            transport="processes",
            max_wait=5.0,
            cpu_workers=3,
            member_threads=1,
            server_threads=1,
        )
        assert not ensemble.failed, ensemble.results
        sizes.append(len(provider._states))
    assert sizes[1] == sizes[0], sizes


def test_a_lost_previous_wavefunction_is_an_error():
    from aims_berry.electronic.base import ElectronicStructureError, stored_payload

    states = {"kept": {"x": 1.0}}
    assert stored_payload(states, None, "toy") is None
    assert stored_payload(states, WavefunctionState("kept"), "toy") == {"x": 1.0}
    assert stored_payload(states, WavefunctionState("carried", {"x": 2.0}), "toy") == {"x": 2.0}
    with pytest.raises(ElectronicStructureError, match="history is lost"):
        stored_payload(states, WavefunctionState("pruned"), "toy")
