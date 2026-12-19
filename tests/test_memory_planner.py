"""Memory-bounded batches: limit parsing, the per-key memory model, and seqm chunking."""

import math

import numpy as np
import pytest
import torch

from aims_berry import backend as B
from aims_berry.config import ConfigError, ElectronicConfig, load_config
from aims_berry.electronic.memory import (
    OUT_OF_MEMORY,
    MemoryLimit,
    MemoryPlanner,
    parse_memory_limit,
)

GB = 10**9


class FakeMemory:
    """A device whose engine calls take ``fixed + per_molecule * n`` bytes."""

    def __init__(self, *, total=40 * GB, free=None, fixed=2 * GB, per_molecule=GB):
        self.total_bytes, self.free = total, total if free is None else free
        self.fixed, self.per_molecule = fixed, per_molecule
        self.count = 0
        self.released = 0

    def enabled(self, device):
        return True

    def total(self, device):
        return self.total_bytes

    def available(self, device):
        return self.free

    def begin(self, device, count):
        self.count = count
        return 0

    def peak(self, device, baseline):
        return self.fixed + self.per_molecule * self.count

    def release(self, device):
        self.released += 1


CPU = torch.device("cpu")


def test_limits_are_sizes_with_units_or_fractions():
    assert parse_memory_limit(None) == MemoryLimit()
    assert parse_memory_limit("40 GB").bytes == 40 * GB
    assert parse_memory_limit("40GB").bytes == 40 * GB
    assert parse_memory_limit("1.5 GiB").bytes == int(1.5 * 2**30)
    assert parse_memory_limit("512 MB").bytes == 512 * 10**6
    assert parse_memory_limit(0.8).of(10 * GB) == 8 * GB
    assert str(parse_memory_limit(None)) == "all device memory"
    for bad in (40, 0, -0.5, "40", "lots", "0 GB", True):
        with pytest.raises(ValueError):
            parse_memory_limit(bad)


def test_the_input_takes_a_size_or_a_fraction(tmp_path):
    assert ElectronicConfig(provider="seqm", memory_limit="40 GB").memory_limit == "40 GB"
    assert ElectronicConfig(provider="seqm", memory_limit=0.8).memory_limit == 0.8
    with pytest.raises(ConfigError, match="plain number"):
        ElectronicConfig(provider="seqm", memory_limit=40)
    (tmp_path / "m.xyz").write_text("1\n\nH 0 0 0\n")
    (tmp_path / "in.yaml").write_text(
        "system: {geometry: m.xyz}\n"
        "electronic: {provider: custom, states: 2, memory_limit: 12 GiB}\n"
    )
    assert load_config(tmp_path / "in.yaml").electronic.memory_limit == "12 GiB"


def test_the_first_call_probes_then_batches_fill_the_budget():
    memory = FakeMemory(total=40 * GB, fixed=2 * GB, per_molecule=GB)
    planner = MemoryPlanner("20 GB", safety=1.0, backend=memory)
    key = "C2H4"
    sizes = []
    remaining = 100
    while remaining:
        size = planner.next_chunk(key, CPU, remaining)
        with planner.measure(key, CPU, size):
            pass
        assert memory.fixed + memory.per_molecule * size <= 20 * GB  # never above the limit
        sizes.append(size)
        remaining -= size
    # probe of 1 (3 GB), whose bound allows 20/3 -> 6; larger calls tighten the bound
    assert sizes[0] == 1
    assert sizes[1] == math.floor(20 / 3)
    assert sizes[2] > sizes[1] and sum(sizes) == 100
    # the bound approaches the true limit (20 GB - 2 GB) / 1 GB = 18 from below
    assert planner.max_molecules(key, CPU, 100) == 17
    estimate = planner.estimates()[key]
    assert estimate["fixed_bytes"] == pytest.approx(2 * GB)
    assert estimate["per_molecule_bytes"] == pytest.approx(GB)


def test_chunks_are_balanced_and_respect_free_memory_and_safety():
    memory = FakeMemory(total=80 * GB, free=12 * GB, fixed=0, per_molecule=GB)
    planner = MemoryPlanner(None, safety=1.25, backend=memory)
    with planner.measure("k", CPU, 1):
        pass
    # 12 GB free / 1.25 -> 9 molecules per call; 32 molecules -> 4 calls of 8
    assert planner.max_molecules("k", CPU, 32) == 9
    assert [len(chunk) for chunk in planner.split("k", CPU, list(range(32)))] == [8, 8, 8, 8]


def test_a_fit_through_small_batches_does_not_overshoot():
    """Allocator rounding: small batches cost relatively more (A100 data for ethylene)."""
    peaks = {1: 7.2e6, 3: 8.2e6, 28: 33.2e6}

    class Measured(FakeMemory):
        def peak(self, device, baseline):
            known = sorted(peaks)
            below = max([n for n in known if n <= self.count], default=known[0])
            above = min([n for n in known if n >= self.count], default=known[-1])
            if below == above:
                return int(peaks[below])
            t = (self.count - below) / (above - below)
            return int(peaks[below] + t * (peaks[above] - peaks[below]))

    limit = 28.7e6
    planner = MemoryPlanner(f"{int(limit)} B", backend=Measured(total=40 * GB))
    remaining = 32
    while remaining:
        size = planner.next_chunk("C2H4", CPU, remaining)
        with planner.measure("C2H4", CPU, size):
            pass
        assert planner.estimates()["C2H4"]["peaks"][size] <= limit
        remaining -= size


def test_out_of_memory_caps_the_key_at_half():
    memory = FakeMemory(fixed=0, per_molecule=GB)
    planner = MemoryPlanner(None, safety=1.0, backend=memory)
    with planner.measure("k", CPU, 1):
        pass
    assert planner.max_molecules("k", CPU, 100) == 40
    planner.record_out_of_memory("k", CPU, 40)
    assert planner.max_molecules("k", CPU, 100) == 20
    assert memory.released == 1
    assert "out-of-memory" in planner.describe()


def test_without_a_measurable_device_a_group_stays_one_call():
    planner = MemoryPlanner("1 GB")  # the CPU: CudaMemory is disabled there
    assert planner.next_chunk("k", CPU, 37) == 37
    assert [len(c) for c in planner.split("k", CPU, list(range(37)))] == [37]
    with planner.measure("k", CPU, 37):
        pass
    assert planner.estimates() == {}


# ------------------------------------------------------------------------- seqm


@pytest.fixture(scope="module")
def seqm_helpers():
    pytest.importorskip("seqm")
    from test_seqm_provider import _distorted, _request

    from aims_berry.electronic.seqm import SeqmProvider

    return SeqmProvider, _distorted, _request


def test_seqm_splits_batches_to_the_limit_with_unchanged_results(seqm_helpers):
    SeqmProvider, distorted, request = seqm_helpers
    requests = [request(distorted(seed)) for seed in range(7)]
    reference = SeqmProvider(states=3, parameters={"scf_eps": 1e-12})
    expected = reference.evaluate_batch(requests)
    assert reference.engine_calls == 1

    limited = SeqmProvider(states=3, parameters={"scf_eps": 1e-12}, memory_limit="3 GB")
    limited.memory.backend = FakeMemory(fixed=0, per_molecule=GB)
    limited.memory.safety = 1.0
    results = limited.evaluate_batch(requests)
    assert limited.engine_calls == 3  # probe of 1, then 3 + 3
    for got, want in zip(results, expected):
        assert np.allclose(B.to_numpy(got.energies), B.to_numpy(want.energies), atol=1e-9)
        assert np.allclose(B.to_numpy(got.gradients), B.to_numpy(want.gradients), atol=1e-8)
        assert got.metadata["batch_size"] in {1, 3}


def test_seqm_retries_halves_after_running_out_of_memory(seqm_helpers, monkeypatch):
    SeqmProvider, distorted, request = seqm_helpers
    requests = [request(distorted(seed)) for seed in range(4)]
    provider = SeqmProvider(states=3, parameters={"scf_eps": 1e-12})
    provider.memory.backend = FakeMemory(fixed=0, per_molecule=1)  # predicts everything fits
    original = provider._evaluate_molecules
    sizes = []

    def evaluate(numbers, chunk):
        sizes.append(len(chunk))
        if len(chunk) > 1:
            raise OUT_OF_MEMORY("CUDA out of memory (simulated)")
        return original(numbers, chunk)

    monkeypatch.setattr(provider, "_evaluate_molecules", evaluate)
    results = provider.evaluate_batch(requests)
    assert len(results) == 4 and all(r.energies is not None for r in results)
    assert sizes[0] == 1  # the probe
    assert sizes[1:3] == [3, 1]  # out of memory at 3, capped at 1
    assert provider.memory.out_of_memory_events == 1
