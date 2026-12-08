"""Run several independent AIMS simulations (initial conditions) with shared batching.

Each ensemble member is an ordinary :class:`~aims_berry.simulation.SimulationRunner`
in its own thread.  Members do not talk to the electronic-structure provider
directly: each gets a :class:`MemberProvider` proxy that hands its requests to one
:class:`BatchingDispatcher`.  The dispatcher owns the real provider and is the only
thread that calls it (PySEQM engines are not thread-safe).  It waits until every
active member is blocked on electronic structure, or until ``max_wait`` seconds have
passed since the oldest pending request, and then evaluates all pending requests as
one ``evaluate_batch`` call.

Because batched providers return results that do not depend on the batch
composition, each member's trajectory is the same as if it ran alone; only the
wall time changes.  The members' Python work (Verlet steps, matrices, checkpoints)
still shares one interpreter; see ``docs/specs/ensemble-transport.md`` for the
process-based transport that removes that limit.
"""

from __future__ import annotations

import dataclasses
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from .config import SimulationConfig
from .electronic.base import (
    ElectronicStructureError,
    ElectronicStructureProvider,
    ElectronicStructureRequest,
    ElectronicStructureResult,
)


@dataclasses.dataclass
class _Submission:
    member: int
    requests: list[ElectronicStructureRequest]
    done: threading.Event = dataclasses.field(default_factory=threading.Event)
    outputs: list[Any] | None = None
    error: BaseException | None = None


class BatchingDispatcher:
    """Coalesce concurrent provider requests of ensemble members into batches."""

    def __init__(self, provider: ElectronicStructureProvider, *, max_wait: float = 1.0) -> None:
        if max_wait <= 0:
            raise ValueError("max_wait must be positive")
        self.provider = provider
        self.max_wait = float(max_wait)
        self.lock = threading.RLock()            # guards the provider and its state
        self._condition = threading.Condition()
        self._pending: list[_Submission] = []
        self._oldest: float | None = None
        self._active: set[int] = set()
        self._closed = False
        self.batch_sizes: list[int] = []         # requests per provider call (diagnostics)
        self.waiting_members: list[int] = []     # members included per call
        self.busy_seconds = 0.0                  # time spent inside the provider
        self._thread = threading.Thread(target=self._run, name="aims-batching-dispatcher", daemon=True)
        self._thread.start()

    # -------------------------------------------------------------- membership

    def register(self, member: int) -> None:
        with self._condition:
            self._active.add(member)

    def retire(self, member: int) -> None:
        """A finished (or failed) member no longer holds back batches."""
        with self._condition:
            self._active.discard(member)
            self._condition.notify_all()

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        self._thread.join()

    # -------------------------------------------------------------- requests

    def submit(
        self, member: int, requests: list[ElectronicStructureRequest]
    ) -> list[ElectronicStructureResult | ElectronicStructureError]:
        if not requests:
            return []
        submission = _Submission(member, list(requests))
        with self._condition:
            if self._closed:
                raise RuntimeError("the batching dispatcher is closed")
            self._pending.append(submission)
            if self._oldest is None:
                self._oldest = time.monotonic()
            self._condition.notify_all()
        submission.done.wait()
        if submission.error is not None:
            raise submission.error
        return submission.outputs  # type: ignore[return-value]

    def _ready(self) -> bool:
        if not self._pending:
            return False
        waiting = {submission.member for submission in self._pending}
        if self._active <= waiting:
            return True
        return time.monotonic() - self._oldest >= self.max_wait

    def _run(self) -> None:
        while True:
            with self._condition:
                while not self._closed and not self._ready():
                    timeout = None
                    if self._pending:
                        timeout = max(0.0, self.max_wait - (time.monotonic() - self._oldest))
                    self._condition.wait(timeout)
                if self._closed and not self._pending:
                    return
                batch, self._pending, self._oldest = self._pending, [], None
            self._evaluate(batch)

    def _evaluate(self, batch: list[_Submission]) -> None:
        started = time.perf_counter()
        try:
            self._evaluate_batch_of(batch)
        finally:
            self.busy_seconds += time.perf_counter() - started

    def _evaluate_batch_of(self, batch: list[_Submission]) -> None:
        requests = [request for submission in batch for request in submission.requests]
        self.batch_sizes.append(len(requests))
        self.waiting_members.append(len({submission.member for submission in batch}))
        try:
            with self.lock:
                outputs = _evaluate_batch(self.provider, requests)
        except BaseException:
            # A failure outside the per-request error channel: give every member
            # its own call so that the exception reaches only the member causing it.
            for submission in batch:
                try:
                    with self.lock:
                        submission.outputs = _evaluate_batch(self.provider, submission.requests)
                except BaseException as exc:  # noqa: BLE001 - forwarded to the member
                    submission.error = exc
                submission.done.set()
            return
        start = 0
        for submission in batch:
            stop = start + len(submission.requests)
            submission.outputs = outputs[start:stop]
            start = stop
            submission.done.set()


def _evaluate_batch(provider, requests):
    batch = getattr(provider, "evaluate_batch", None)
    if callable(batch):
        return batch(requests, return_exceptions=True)
    outputs = []
    for request in requests:
        try:
            outputs.append(provider.evaluate(request))
        except ElectronicStructureError as exc:
            outputs.append(exc)
    return outputs


class MemberProvider:
    """One member's view of the shared provider (the provider protocol, batched).

    Checkpoint bookkeeping is per member: the shared provider retains the union of
    all members' referenced wavefunctions, a member's checkpoint contains only its
    own, and loading a member's checkpoint adds to (never replaces) the others'.
    """

    def __init__(self, dispatcher: BatchingDispatcher, member: int) -> None:
        self.dispatcher = dispatcher
        self.member = member
        self.references: frozenset[str] | None = None
        backend = dispatcher.provider
        for name in ("connection", "curvature", "scalar_gradient"):
            if hasattr(backend, name):
                raise ValueError("Berry-curvature model providers cannot be shared by an ensemble")
        self.capabilities = backend.capabilities
        dispatcher.register(member)

    @property
    def backend(self):
        return self.dispatcher.provider

    def evaluate(self, request: ElectronicStructureRequest) -> ElectronicStructureResult:
        output = self.evaluate_batch([request])[0]
        if isinstance(output, BaseException):
            raise output
        return output

    def evaluate_batch(self, requests, *, return_exceptions: bool = False):
        outputs = self.dispatcher.submit(self.member, list(requests))
        if not return_exceptions:
            for output in outputs:
                if isinstance(output, BaseException):
                    raise output
        return outputs

    def adopt_wavefunction(self, wavefunction) -> None:
        adopt = getattr(self.backend, "adopt_wavefunction", None)
        if callable(adopt):
            with self.dispatcher.lock:
                adopt(wavefunction)

    def set_checkpoint_references(self, identifiers: frozenset[str]) -> None:
        self.references = frozenset(identifiers)
        shared = getattr(self.backend, "set_checkpoint_references", None)
        if not callable(shared):
            return
        members = _MEMBERS.get(id(self.dispatcher), [])
        union: set[str] = set()
        for proxy in members:
            if proxy.references is not None:
                union |= proxy.references
        with self.dispatcher.lock:
            shared(frozenset(union))

    def dump_state(self, directory: Path) -> dict[str, Any]:
        backend = self.backend
        shared = getattr(backend, "set_checkpoint_references", None)
        with self.dispatcher.lock:
            if self.references is None or not callable(shared):
                return backend.dump_state(directory)
            previous = getattr(backend, "_checkpoint_references", None)
            backend._checkpoint_references = self.references  # dump this member only
            try:
                return backend.dump_state(directory)
            finally:
                backend._checkpoint_references = previous

    def load_state(self, directory: Path, metadata: dict[str, Any]) -> None:
        backend = self.backend
        with self.dispatcher.lock:
            kept = dict(getattr(backend, "_states", {}) or {})
            backend.load_state(directory, metadata)
            states = getattr(backend, "_states", None)
            if isinstance(states, dict):
                for key, value in kept.items():
                    states.setdefault(key, value)


_MEMBERS: dict[int, list[MemberProvider]] = {}


@dataclasses.dataclass(frozen=True)
class EnsembleResult:
    results: tuple[Any, ...]              # SimulationResult or the exception of a member
    batch_sizes: tuple[int, ...]
    members_per_call: tuple[int, ...]
    seconds: float
    provider_seconds: float = 0.0         # wall time the shared provider was busy
    backend_calls: int | None = None      # underlying engine calls (seqm), if reported

    @property
    def failed(self) -> list[int]:
        return [index for index, value in enumerate(self.results) if isinstance(value, BaseException)]


def member_configs(
    base: SimulationConfig, seeds: Sequence[int], root: str | Path | None = None
) -> list[SimulationConfig]:
    """One config per initial-condition seed, each in ``root/seed-<seed>``."""
    root = Path(root) if root is not None else base.run_directory
    return [
        dataclasses.replace(base, random_seed=int(seed), run_directory=root / f"seed-{int(seed)}")
        for seed in seeds
    ]


def ensemble_from_config(config: SimulationConfig) -> list[SimulationConfig]:
    """Member configs of an input with ``ensemble_seeds`` (members are plain runs)."""
    if not config.ensemble_seeds:
        raise ValueError("the input defines no ensemble_seeds")
    single = dataclasses.replace(config, ensemble_seeds=())
    return member_configs(single, config.ensemble_seeds)


def run_ensemble(
    configs: Sequence[SimulationConfig] | SimulationConfig | str | Path,
    provider: ElectronicStructureProvider | None = None,
    *,
    transport: str | None = None,
    max_wait: float | None = None,
    restart: bool = False,
    provider_factory: Callable[[SimulationConfig], ElectronicStructureProvider] | None = None,
) -> EnsembleResult:
    """Propagate independent members with batched electronic structure.

    ``transport`` selects how members share the provider:

    * ``"serial"``: one member after another, each calling the provider directly (no
      shared batches; the reference behaviour of independent runs);
    * ``"threads"``: every member in its own thread, requests coalesced by a
      :class:`BatchingDispatcher`;
    * ``"processes"``: planned, see ``docs/specs/ensemble-transport.md``.

    ``provider`` (or ``provider_factory(configs[0])``, or the provider named by the
    first config) is shared by all members and must therefore be configured
    identically for all of them.  A member's failure is reported in its result slot
    and does not stop the others.

    ``configs`` may also be one config (or the path of an input file) with
    ``ensemble_seeds``; ``transport`` and ``max_wait`` then default to its
    ``ensemble_transport`` and ``ensemble_max_wait``.
    """
    from .config import load_config
    from .simulation import SimulationRunner, _provider_from_config

    if isinstance(configs, (str, Path)):
        configs = load_config(configs)
    if isinstance(configs, SimulationConfig):
        template = configs
        configs = ensemble_from_config(template)
        transport = transport or template.ensemble_transport
        max_wait = max_wait if max_wait is not None else template.ensemble_max_wait
    transport = transport or "threads"
    max_wait = 1.0 if max_wait is None else max_wait
    if transport not in {"serial", "threads"}:
        raise NotImplementedError(
            f"ensemble transport {transport!r} is not implemented; see docs/specs/ensemble-transport.md"
        )
    configs = list(configs)
    if not configs:
        raise ValueError("an ensemble needs at least one member")
    devices = {config.device for config in configs}
    if len(devices) != 1:
        raise ValueError(f"ensemble members must share one device, got {sorted(devices)}")
    directories = [config.run_directory.resolve() for config in configs]
    if len(set(directories)) != len(directories):
        raise ValueError("ensemble members need distinct run directories")
    for config in configs:
        if int(config.provider_option_dict().get("electronic_workers", 1)) > 1:
            raise ValueError("electronic_workers > 1 is not supported inside a batched ensemble")
    if provider is None:
        provider = (provider_factory or _provider_from_config)(configs[0])

    if transport == "serial":
        started = time.perf_counter()
        results: list[Any] = []
        for config in configs:
            runner = None
            try:
                runner = SimulationRunner(config, provider, restart=restart)
                results.append(runner.propagate())
            except BaseException as exc:  # noqa: BLE001 - reported per member
                results.append(exc)
            finally:
                if runner is not None:
                    runner.close()
        return EnsembleResult(tuple(results), (), (), time.perf_counter() - started)

    dispatcher = BatchingDispatcher(provider, max_wait=max_wait)
    proxies = [MemberProvider(dispatcher, member) for member in range(len(configs))]
    _MEMBERS[id(dispatcher)] = proxies
    results = [None] * len(configs)

    def work(member: int) -> None:
        runner = None
        try:
            runner = SimulationRunner(configs[member], proxies[member], restart=restart)
            results[member] = runner.propagate()
        except BaseException as exc:  # noqa: BLE001 - reported per member
            results[member] = exc
        finally:
            if runner is not None:
                runner.close()
            dispatcher.retire(member)

    started = time.perf_counter()
    threads = [
        threading.Thread(target=work, args=(member,), name=f"aims-member-{member}")
        for member in range(len(configs))
    ]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    finally:
        dispatcher.close()
        _MEMBERS.pop(id(dispatcher), None)
    return EnsembleResult(
        results=tuple(results),
        batch_sizes=tuple(dispatcher.batch_sizes),
        members_per_call=tuple(dispatcher.waiting_members),
        seconds=time.perf_counter() - started,
        provider_seconds=dispatcher.busy_seconds,
        backend_calls=getattr(provider, "engine_calls", None),
    )
