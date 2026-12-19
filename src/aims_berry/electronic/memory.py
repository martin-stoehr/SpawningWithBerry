"""Memory-bounded batches: split a batch into engine calls that fit a GPU memory limit.

A batched provider hands each group of molecules (same molecule kind and request type) to
:meth:`MemoryPlanner.split`, which yields chunks to evaluate one after another.  The planner
records, per group key, the peak GPU memory of each engine call against its number of molecules:

- **First call of a key.** A probe of ``probe_size`` molecules (default 1), since nothing is
  known yet.
- **Bound.** Each measured call ``(n_i, peak_i)`` bounds every other call: ``peak(n) <= peak_i``
  for ``n <= n_i`` and ``peak(n) <= peak_i * n / n_i`` for ``n >= n_i``.  This holds whenever the
  peak does not decrease with the batch size and the peak per molecule does not increase, as for
  a fixed cost plus a per-molecule cost, and as for the allocator's block rounding, which makes
  small batches relatively expensive.  The prediction is the tightest of these bounds, so it
  never extrapolates a fitted slope: a fit through 1 and 3 ethylene molecules on an A100 predicted
  a 28-molecule call 30% too low.
- **Chunk size.** The most molecules whose predicted peak, times ``safety``, fits the budget:
  the smaller of the limit and the device memory free at that moment (other processes on the
  GPU count).  Chunks of a group are balanced (32 molecules at 20 per call: 16 + 16).  Under a
  tight limit the chunks grow as larger measurements tighten the bound; with room to spare the
  probe is followed by one call for the rest.
- **Out of memory anyway.** The provider reports it (:meth:`record_out_of_memory`); the planner
  caps that key at half the failed size, and the provider retries the chunk in halves.

The fitted ``fixed + per_molecule * n`` of :meth:`MemoryPlanner.estimates` is for reports only.

Only CUDA devices are planned: torch cannot measure peak memory on the CPU, so there every
group stays one call.  Results do not depend on the chunking for providers whose results are
batch-independent (seqm), apart from floating-point roundoff.
"""

from __future__ import annotations

import contextlib
import dataclasses
import math
from collections.abc import Hashable, Iterator, Sequence
from typing import Any

import torch

_UNITS = {
    "b": 1,
    "kb": 10**3,
    "mb": 10**6,
    "gb": 10**9,
    "tb": 10**12,
    "kib": 2**10,
    "mib": 2**20,
    "gib": 2**30,
    "tib": 2**40,
}

OUT_OF_MEMORY = getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError)


@dataclasses.dataclass(frozen=True)
class MemoryLimit:
    """``fraction`` of the device's total memory, or an absolute ``bytes`` limit."""

    fraction: float | None = 1.0
    bytes: int | None = None

    def of(self, total: int) -> int:
        if self.bytes is not None:
            return self.bytes
        return int(total * (1.0 if self.fraction is None else self.fraction))

    def __str__(self) -> str:
        if self.bytes is not None:
            return _format_bytes(self.bytes)
        if self.fraction is None or self.fraction >= 1.0:
            return "all device memory"
        return f"{self.fraction:g} of device memory"


def parse_memory_limit(value: Any) -> MemoryLimit:
    """``None`` (all device memory), a fraction in (0, 1] of the device memory, or a size with
    units: ``"40 GB"``, ``"40GB"``, ``"37.5 GiB"``, ``"512 MB"`` (B, kB, MB, GB, TB decimal;
    KiB, MiB, GiB, TiB binary)."""
    if value is None or (isinstance(value, str) and value.strip().lower() in {"none", "full"}):
        return MemoryLimit()
    if isinstance(value, bool):
        raise ValueError(f"memory_limit must be a size or a fraction, got {value!r}")
    if isinstance(value, (int, float)):
        if 0.0 < float(value) <= 1.0:
            return MemoryLimit(fraction=float(value))
        raise ValueError(
            f"memory_limit {value!r}: a plain number is a fraction in (0, 1] of the device "
            "memory; give sizes with units, e.g. '40 GB'"
        )
    text = str(value).strip().replace(" ", "")
    for unit in sorted(_UNITS, key=len, reverse=True):
        if text.lower().endswith(unit):
            number = text[: -len(unit)]
            break
    else:
        raise ValueError(f"memory_limit {value!r}: expected e.g. '40 GB', '512 MiB', or 0.8")
    try:
        size = float(number) * _UNITS[unit]
    except ValueError:
        raise ValueError(f"memory_limit {value!r}: {number!r} is not a number") from None
    if not size > 0:
        raise ValueError(f"memory_limit must be positive, got {value!r}")
    return MemoryLimit(fraction=None, bytes=int(size))


def _format_bytes(size: float) -> str:
    for unit, scale in (("GB", 1e9), ("MB", 1e6), ("kB", 1e3)):
        if abs(size) >= scale:
            return f"{size / scale:.3g} {unit}"
    return f"{size:.0f} B"


class CudaMemory:
    """Peak-memory measurement and free memory of a CUDA device (torch's caching allocator)."""

    def enabled(self, device: torch.device) -> bool:
        return device.type == "cuda" and torch.cuda.is_available()

    def total(self, device: torch.device) -> int:
        return int(torch.cuda.get_device_properties(device).total_memory)

    def available(self, device: torch.device) -> int:
        """Free device memory plus what torch holds cached but unused (reusable by the call)."""
        free, _total = torch.cuda.mem_get_info(device)
        cached = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
        return int(free + max(0, cached))

    def begin(self, device: torch.device, count: int) -> int:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        return int(torch.cuda.memory_allocated(device))

    def peak(self, device: torch.device, baseline: int) -> int:
        torch.cuda.synchronize(device)
        return max(0, int(torch.cuda.max_memory_allocated(device)) - baseline)

    def release(self, device: torch.device) -> None:
        torch.cuda.empty_cache()


@dataclasses.dataclass
class _KeyModel:
    peaks: dict[int, int] = dataclasses.field(default_factory=dict)  # batch size -> largest peak
    ceiling: int | None = None  # from an out-of-memory failure

    def observe(self, count: int, peak: int) -> None:
        self.peaks[count] = max(peak, self.peaks.get(count, 0))

    def largest_within(self, room: float) -> int:
        """Most molecules whose bounded peak stays within ``room`` bytes (0: not even one)."""
        best = 0
        for count, peak in self.peaks.items():
            if peak <= room:  # certifies up to count * room / peak molecules
                best = max(best, math.floor(count * room / max(peak, 1)))
        return best

    def fit(self) -> tuple[float, float] | None:
        """Least-squares ``(fixed, per_molecule)`` through the largest peak per batch size."""
        if not self.peaks:
            return None
        sizes = sorted(self.peaks)
        if len(sizes) == 1:
            return 0.0, self.peaks[sizes[0]] / sizes[0]
        xs = [float(n) for n in sizes]
        ys = [float(self.peaks[n]) for n in sizes]
        mean_x, mean_y = sum(xs) / len(xs), sum(ys) / len(ys)
        spread = sum((x - mean_x) ** 2 for x in xs)
        slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / spread
        return max(0.0, mean_y - slope * mean_x), max(slope, 0.0)


class MemoryPlanner:
    """Learns the memory of engine calls per key and splits batches to fit ``limit``."""

    def __init__(
        self,
        limit: Any = None,
        *,
        safety: float = 1.25,
        probe_size: int = 1,
        backend: Any = None,
    ) -> None:
        self.limit = limit if isinstance(limit, MemoryLimit) else parse_memory_limit(limit)
        if not safety >= 1.0:
            raise ValueError("memory safety factor must be >= 1")
        self.safety = float(safety)
        self.probe_size = max(1, int(probe_size))
        self.backend = backend or CudaMemory()
        self._models: dict[Hashable, _KeyModel] = {}
        self.out_of_memory_events = 0

    # ------------------------------------------------------------------ planning

    def budget(self, device: torch.device) -> int:
        """Bytes one engine call may add: the limit, but no more than is free right now."""
        return min(self.limit.of(self.backend.total(device)), self.backend.available(device))

    def max_molecules(self, key: Hashable, device: torch.device, count: int) -> int:
        """Largest next chunk (at most ``count``) for ``key`` on ``device``."""
        if not self.backend.enabled(device):
            return count
        state = self._models.setdefault(key, _KeyModel())
        if not state.peaks:
            size = self.probe_size
        else:
            size = max(1, state.largest_within(self.budget(device) / self.safety))
        if state.ceiling is not None:
            size = min(size, state.ceiling)
        return max(1, min(count, size))

    def next_chunk(self, key: Hashable, device: torch.device, remaining: int) -> int:
        """Size of the next chunk, balanced over the calls the remainder needs."""
        if not self.backend.enabled(device):
            return remaining
        largest = self.max_molecules(key, device, remaining)
        if largest >= remaining or not self._models[key].peaks:
            return largest
        calls = math.ceil(remaining / largest)
        return math.ceil(remaining / calls)

    def split(self, key: Hashable, device: torch.device, items: Sequence[Any]) -> Iterator[list]:
        """Chunks of ``items`` to evaluate in turn (the plan adapts to each measured call)."""
        start = 0
        while start < len(items):
            size = self.next_chunk(key, device, len(items) - start)
            yield list(items[start : start + size])
            start += size

    # ---------------------------------------------------------------- measuring

    @contextlib.contextmanager
    def measure(self, key: Hashable, device: torch.device, count: int):
        """Record the peak memory of the engine call(s) inside the block."""
        if not self.backend.enabled(device):
            yield
            return
        baseline = self.backend.begin(device, count)
        yield
        self._models.setdefault(key, _KeyModel()).observe(
            count, self.backend.peak(device, baseline)
        )

    def record_out_of_memory(self, key: Hashable, device: torch.device, count: int) -> None:
        """A call of ``count`` molecules ran out of memory: cap the key at half of it."""
        self.out_of_memory_events += 1
        state = self._models.setdefault(key, _KeyModel())
        cap = max(1, count // 2)
        state.ceiling = cap if state.ceiling is None else min(state.ceiling, cap)
        self.backend.release(device)

    # -------------------------------------------------------------- diagnostics

    def estimates(self) -> dict[Hashable, dict[str, Any]]:
        """Per measured key: the observed peaks, any cap, and a least-squares ``fixed +
        per_molecule * n`` through them (for reports; planning uses the peaks themselves)."""
        report = {}
        for key, state in self._models.items():
            if not state.peaks:
                continue
            fixed, per_molecule = state.fit()
            report[key] = {
                "fixed_bytes": fixed,
                "per_molecule_bytes": per_molecule,
                "peaks": dict(sorted(state.peaks.items())),
                "ceiling": state.ceiling,
            }
        return report

    def describe(self) -> str:
        lines = [f"memory limit {self.limit} (safety factor {self.safety:g})"]
        for key, entry in self.estimates().items():
            ceiling = "" if entry["ceiling"] is None else f", capped at {entry['ceiling']}"
            lines.append(
                f"  {_key_label(key)}: {_format_bytes(entry['per_molecule_bytes'])} per molecule "
                f"+ {_format_bytes(entry['fixed_bytes'])} fixed "
                f"(largest call {max(entry['peaks'])} molecules{ceiling})"
            )
        if self.out_of_memory_events:
            lines.append(f"  {self.out_of_memory_events} out-of-memory retries")
        return "\n".join(lines)


def _key_label(key: Hashable) -> str:
    return getattr(key, "label", None) or str(key)
