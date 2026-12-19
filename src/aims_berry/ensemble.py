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

import contextlib
import dataclasses
import json
import os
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
        self.lock = threading.RLock()  # guards the provider and its state
        self._condition = threading.Condition()
        self._pending: list[_Submission] = []
        self._oldest: float | None = None
        self._active: set[int] = set()
        self._closed = False
        self.requests_per_call: list[int] = []  # requests per provider call (diagnostics)
        self.members_per_dispatch: list[int] = []  # members included per call
        self.busy_seconds = 0.0  # time spent inside the provider
        self._thread = threading.Thread(
            target=self._run, name="aims-batching-dispatcher", daemon=True
        )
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
        self.requests_per_call.append(len(requests))
        self.members_per_dispatch.append(len({submission.member for submission in batch}))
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
                except BaseException as exc:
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

    Checkpoint bookkeeping is per member: a member's checkpoint report releases only
    its own wavefunctions that it no longer references (those returned to it, loaded
    from its checkpoint, or referenced at its last report), a member's checkpoint
    contains only its own, and loading a member's checkpoint adds to (never replaces)
    the others'.  Another member's newest wavefunctions, which its last report cannot
    list yet, are never released: across processes only identifiers travel, and a
    lost ``previous`` would restart that basis function's electronic structure.
    """

    def __init__(
        self, dispatcher: BatchingDispatcher, member: int, *, register: bool = True
    ) -> None:
        self.dispatcher = dispatcher
        self.member = member
        self.references: frozenset[str] | None = None
        self.owned: set[str] = set()  # this member's wavefunctions held by the shared provider
        backend = dispatcher.provider
        for name in ("connection", "curvature", "scalar_gradient"):
            if hasattr(backend, name):
                raise ValueError("Berry-curvature model providers cannot be shared by an ensemble")
        self.capabilities = backend.capabilities
        _MEMBERS.setdefault(id(dispatcher), []).append(self)
        if register:  # state-only proxies (process transport) never hold back batches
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
        self.owned.update(
            output.wavefunction.identifier
            for output in outputs
            if isinstance(output, ElectronicStructureResult) and output.wavefunction is not None
        )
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

    def set_checkpoint_references(
        self, identifiers: frozenset[str], created: frozenset[str] = frozenset()
    ) -> None:
        """Release this member's wavefunctions that its checkpoint no longer references.

        ``created``: identifiers returned to this member elsewhere (by a worker-side
        proxy, see `_WorkerMemberProvider`), which it owns as well.
        """
        self.references = frozenset(identifiers)
        release = (self.owned | set(created) | self.references) - self.references
        self.owned = set(self.references)
        shared = getattr(self.backend, "set_checkpoint_references", None)
        if not callable(shared):
            return
        with self.dispatcher.lock:
            states = getattr(self.backend, "_states", None)
            if isinstance(states, dict):
                shared(frozenset(states) - release)
            else:  # a provider without a visible store: keep what any member references
                union: set[str] = set()
                for proxy in _MEMBERS.get(id(self.dispatcher), []):
                    if proxy.references is not None:
                        union |= proxy.references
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
                self.owned.update(states)  # the member's checkpointed wavefunctions
                for key, value in kept.items():
                    states.setdefault(key, value)


_MEMBERS: dict[int, list[MemberProvider]] = {}


@dataclasses.dataclass(frozen=True)
class EnsembleResult:
    results: tuple[Any, ...]  # SimulationResult or the exception of a member
    requests_per_call: tuple[int, ...]
    members_per_call: tuple[int, ...]
    seconds: float
    electronic_structure_seconds: float = 0.0  # wall time the shared provider was busy
    engine_calls: int | None = None  # underlying engine calls (seqm), if reported
    resources: Any = None  # ResourcePlan of the process transport
    member_threads_observed: tuple[int, ...] = ()
    restart_plan: tuple[str, ...] = ()  # per member, see `plan_restart` (empty: no restart)
    memory: str | None = None  # the provider's memory planner, if it has one

    @property
    def failed(self) -> list[int]:
        return [
            index for index, value in enumerate(self.results) if isinstance(value, BaseException)
        ]


# --------------------------------------------------------------------- restarts

STATUS_FILE = "status.json"
FAILED_POLICIES = ("keep", "resume", "fresh")


class FailedMember(RuntimeError):
    """A member that failed (or has nothing to continue), kept failed by a restart."""

    def __init__(self, run_directory: Path, status: dict[str, Any] | None) -> None:
        self.run_directory = Path(run_directory)
        self.status = status
        if status is not None and status.get("status") == "failed":
            reason = f"failed in an earlier run: {status.get('error_type')}: {status.get('error')}"
        else:
            reason = "has no checkpoint to continue"
        super().__init__(
            f"{self.run_directory.name} {reason} (restart with failed='resume' or 'fresh' "
            "to run it again)"
        )

    def __reduce__(self):
        return (FailedMember, (self.run_directory, self.status))


def member_status(config: SimulationConfig) -> dict[str, Any] | None:
    """The outcome a member recorded at the end of its last run (``status.json``), if any."""
    path = config.output.run_directory / STATUS_FILE
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def record_outcome(config: SimulationConfig, value: Any) -> None:
    """Write ``status.json``: ``complete`` after a normal end, ``failed`` after an error.

    Interruptions (KeyboardInterrupt, a killed process or job) leave the previous record, so a
    restart resumes them from their checkpoints.
    """
    if isinstance(value, Exception):
        record = {"status": "failed", "error_type": type(value).__name__, "error": str(value)}
    elif hasattr(value, "state"):
        record = {"status": "complete", "quantum_time": float(value.state.quantum_time)}
    else:
        return
    directory = config.output.run_directory
    try:
        directory.mkdir(parents=True, exist_ok=True)
        temporary = directory / f".{STATUS_FILE}.tmp"
        temporary.write_text(json.dumps(record, indent=2) + "\n")
        os.replace(temporary, directory / STATUS_FILE)
    except OSError:  # the record is advisory; never fail a member over it
        pass


def plan_restart(configs: Sequence[SimulationConfig], failed: str = "keep") -> list[str]:
    """What a restart does with each member: ``resume``, ``fresh`` (start over), or ``failed``.

    - A member with a checkpoint that did not fail (interrupted, or complete and now extended)
      resumes from its checkpoint.
    - A member that failed, or has no checkpoint (killed before its first one, or a seed new to
      the ensemble), follows ``failed``:
      ``keep`` (default) reports it as failed again without running it (true continuation);
      ``resume`` continues a failed member from its last checkpoint (after a shared provider
      failure, or after changing a setting) and starts one without a checkpoint over;
      ``fresh`` starts it over from its initial condition (its old run directory is kept as
      ``<name>.failed-N``).
    """
    from .io.storage import restorable_checkpoint

    if failed not in FAILED_POLICIES:
        raise ValueError(f"failed must be one of {list(FAILED_POLICIES)}, got {failed!r}")
    plan = []
    for config in configs:
        has_checkpoint = (
            restorable_checkpoint(config.output.run_directory / "checkpoint") is not None
        )
        status = member_status(config)
        did_fail = status is not None and status.get("status") == "failed"
        if has_checkpoint and not did_fail:
            plan.append("resume")
        elif failed == "keep":
            plan.append("failed")
        elif failed == "resume" and has_checkpoint:
            plan.append("resume")
        else:
            plan.append("fresh")
    return plan


def _set_aside(run_directory: Path) -> Path | None:
    """Move a member's old run directory to ``<name>.failed-N`` before it starts over."""
    run_directory = Path(run_directory)
    if not run_directory.exists():
        return None
    index = 1
    while (target := run_directory.with_name(f"{run_directory.name}.failed-{index}")).exists():
        index += 1
    os.replace(run_directory, target)
    return target


def member_configs(
    base: SimulationConfig, seeds: Sequence[int], root: str | Path | None = None
) -> list[SimulationConfig]:
    """One config per initial-condition seed, each in ``root/seed-<seed>``."""
    root = Path(root) if root is not None else base.output.run_directory
    return [
        base.with_changes(
            initial_conditions={"seed": int(seed)},
            output={"run_directory": root / f"seed-{int(seed)}"},
        )
        for seed in seeds
    ]


def resolve_transport(transport: str, configs: Sequence[SimulationConfig]) -> str:
    """``auto``: worker processes when the electronic structure runs on a GPU (there
    the members' Python work is the next limit), one process with threads otherwise."""
    if transport != "auto":
        return transport
    on_gpu = any(str(config.provider_device).startswith("cuda") for config in configs)
    return "processes" if on_gpu else "threads"


def ensemble_from_config(config: SimulationConfig) -> list[SimulationConfig]:
    """Member configs of an input with ``ensemble.seeds`` (members are plain runs)."""
    if not config.ensemble.seeds:
        raise ValueError("the input defines no ensemble.seeds")
    single = config.with_changes(ensemble={"seeds": ()})
    return member_configs(single, config.ensemble.seeds)


def run_ensemble(
    configs: Sequence[SimulationConfig] | SimulationConfig | str | Path,
    provider: ElectronicStructureProvider | None = None,
    *,
    transport: str | None = None,
    max_wait: float | None = None,
    restart: bool = False,
    failed: str = "keep",
    provider_factory: Callable[[SimulationConfig], ElectronicStructureProvider] | None = None,
    cpu_workers: int | None = None,
    member_threads: int | None = None,
    server_threads: int | None = None,
) -> EnsembleResult:
    """Propagate independent members with batched electronic structure.

    ``transport`` selects how members share the provider:

    * ``"serial"``: one member after another, each calling the provider directly (no
      shared batches; the reference behaviour of independent runs);
    * ``"threads"``: every member in its own thread, requests coalesced by a
      :class:`BatchingDispatcher`;
    * ``"processes"``: members as threads inside ``cpu_workers`` worker processes
      (CPU), with the provider in this process on ``electronic_device``; see
      :func:`plan_resources` for the limits on processes and threads.

    ``provider`` (or ``provider_factory(configs[0])``, or the provider named by the
    first config) is shared by all members and must therefore be configured
    identically for all of them.  A member's failure is reported in its result slot
    and does not stop the others.

    ``configs`` may also be one config (or the path of an input file) with
    ``ensemble.seeds``; ``transport`` and ``max_wait`` then default to its
    ``ensemble_transport`` and ``ensemble_max_wait``.

    ``restart`` continues the members from their checkpoints, as `plan_restart` decides with
    ``failed`` (``keep``: failed members stay failed; ``resume``; ``fresh``).  Without
    ``restart`` every member starts from its initial condition and overwrites its run
    directory.  Each member records its outcome in ``<run_directory>/status.json``.
    """
    from .config import load_config
    from .simulation import _provider_from_config

    if isinstance(configs, (str, Path)):
        configs = load_config(configs)
    if isinstance(configs, SimulationConfig):
        template = configs
        configs = ensemble_from_config(template)
        transport = transport or template.ensemble.transport
        max_wait = max_wait if max_wait is not None else template.ensemble.max_wait
        cpu_workers = cpu_workers or template.ensemble.cpu_workers
        member_threads = member_threads or template.ensemble.member_threads
        server_threads = server_threads or template.ensemble.server_threads
    configs = list(configs)
    transport = resolve_transport(transport or "auto", configs)
    max_wait = 1.0 if max_wait is None else max_wait
    if transport not in {"serial", "threads", "processes"}:
        raise NotImplementedError(
            f"ensemble transport {transport!r} is not implemented; see docs/specs/ensemble-transport.md"
        )
    if not configs:
        raise ValueError("an ensemble needs at least one member")
    devices = {config.dynamics.device for config in configs}
    if len(devices) != 1:
        raise ValueError(f"ensemble members must share one device, got {sorted(devices)}")
    directories = [config.output.run_directory.resolve() for config in configs]
    if len(set(directories)) != len(directories):
        raise ValueError("ensemble members need distinct run directories")
    for config in configs:
        if config.electronic.workers > 1:
            raise ValueError("electronic_workers > 1 is not supported inside a batched ensemble")
    if failed not in FAILED_POLICIES:
        raise ValueError(f"failed must be one of {list(FAILED_POLICIES)}, got {failed!r}")
    plan = plan_restart(configs, failed) if restart else ["new"] * len(configs)
    for config, action in zip(configs, plan):
        if action == "fresh":
            _set_aside(config.output.run_directory)
    active = [member for member, action in enumerate(plan) if action != "failed"]
    if provider is None and active:
        provider = (provider_factory or _provider_from_config)(configs[0])

    if active:
        outcome = _run_transport(
            transport,
            [configs[member] for member in active],
            provider,
            [plan[member] == "resume" for member in active],
            max_wait=max_wait,
            resources=(
                plan_resources(len(active), cpu_workers, member_threads, server_threads)
                if transport == "processes"
                else None
            ),
        )
    else:
        outcome = EnsembleResult((), (), (), 0.0)
    results: list[Any] = [
        FailedMember(config.output.run_directory, member_status(config)) for config in configs
    ]
    threads_observed = [0] * len(configs)
    for slot, member in enumerate(active):
        results[member] = outcome.results[slot]
        if outcome.member_threads_observed:
            threads_observed[member] = outcome.member_threads_observed[slot]
    planner = getattr(provider, "memory", None)
    return dataclasses.replace(
        outcome,
        results=tuple(results),
        member_threads_observed=tuple(threads_observed) if outcome.member_threads_observed else (),
        restart_plan=tuple(plan) if restart else (),
        memory=planner.describe() if getattr(planner, "estimates", dict)() else None,
    )


def _run_transport(transport, configs, provider, resume, *, max_wait, resources) -> EnsembleResult:
    """Run ``configs`` (``resume[i]``: from its checkpoint) on one transport."""
    from .simulation import SimulationRunner

    if transport == "processes":
        return _run_processes(
            configs, provider, max_wait=max_wait, resume=resume, resources=resources
        )

    if transport == "serial":
        started = time.perf_counter()
        results: list[Any] = []
        for config, restart in zip(configs, resume):
            runner = None
            try:
                runner = SimulationRunner(config, provider, restart=restart)
                results.append(runner.propagate())
            except BaseException as exc:
                results.append(exc)
            finally:
                if runner is not None:
                    runner.close()
            record_outcome(config, results[-1])
        return EnsembleResult(tuple(results), (), (), time.perf_counter() - started)

    dispatcher = BatchingDispatcher(provider, max_wait=max_wait)
    proxies = [MemberProvider(dispatcher, member) for member in range(len(configs))]
    results = [None] * len(configs)

    def work(member: int) -> None:
        runner = None
        try:
            runner = SimulationRunner(configs[member], proxies[member], restart=resume[member])
            results[member] = runner.propagate()
        except BaseException as exc:
            results[member] = exc
        finally:
            if runner is not None:
                runner.close()
            record_outcome(configs[member], results[member])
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
        requests_per_call=tuple(dispatcher.requests_per_call),
        members_per_call=tuple(dispatcher.members_per_dispatch),
        seconds=time.perf_counter() - started,
        electronic_structure_seconds=dispatcher.busy_seconds,
        engine_calls=getattr(provider, "engine_calls", None),
    )


# ----------------------------------------------------------------- process transport


@dataclasses.dataclass(frozen=True)
class ResourcePlan:
    """Processes and compute threads of a process-transport ensemble.

    ``workers`` CPU worker processes host the members (as threads) and each limits its
    torch/BLAS pool to ``member_threads``; the provider runs in the calling process with
    ``server_threads``.  Total: ``workers + 1`` processes and about
    ``workers * member_threads + server_threads`` compute threads, independent of the
    number of members.  ``cpu_budget`` is what the scheduler/affinity allows.
    """

    workers: int
    member_threads: int
    server_threads: int
    cpu_budget: int
    members: int

    @property
    def compute_threads(self) -> int:
        return self.workers * self.member_threads + self.server_threads

    @property
    def members_per_worker(self) -> list[int]:
        return [len(range(w, self.members, self.workers)) for w in range(self.workers)]


DEFAULT_MAX_WORKERS = 16


def available_cpus() -> int:
    """CPUs this process may use: a Slurm grant if present, else the affinity mask."""
    import os

    granted = os.environ.get("SLURM_CPUS_PER_TASK")
    if granted and granted.isdigit() and int(granted) > 0:
        return int(granted)
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):  # pragma: no cover - non-Linux
        return os.cpu_count() or 1


def plan_resources(
    members: int,
    cpu_workers: int | None = None,
    member_threads: int | None = None,
    server_threads: int | None = None,
) -> ResourcePlan:
    """Choose worker count and thread pools within the available CPUs.

    Explicit values are used as given (an oversubscription is allowed but warned
    about).  Defaults keep ``workers * member_threads + server_threads`` within the CPU
    budget (``SLURM_CPUS_PER_TASK`` or the affinity mask) and use at most
    ``DEFAULT_MAX_WORKERS`` workers.
    """
    import warnings

    budget = available_cpus()
    member_threads = int(member_threads or 1)
    server_threads = int(server_threads or 1)
    if member_threads < 1 or server_threads < 1:
        raise ValueError("thread counts must be positive")
    if cpu_workers is None:
        # Fill the budget, but never beyond DEFAULT_MAX_WORKERS by default: on a shared
        # node the affinity mask (often every core) says nothing about free cores.
        cpu_workers = min(DEFAULT_MAX_WORKERS, max(1, (budget - server_threads) // member_threads))
    cpu_workers = max(1, min(int(cpu_workers), members))
    plan = ResourcePlan(cpu_workers, member_threads, server_threads, budget, members)
    if plan.compute_threads > budget:
        warnings.warn(
            f"ensemble uses {plan.compute_threads} compute threads on {budget} available CPUs",
            RuntimeWarning,
            stacklevel=3,
        )
    return plan


def _send(pipe, message) -> None:
    """Plain pickle: torch's multiprocessing reductions would share tensors through
    file descriptors that must outlive the sender; messages here are kilobytes."""
    import pickle

    pipe.send_bytes(pickle.dumps(message, protocol=pickle.HIGHEST_PROTOCOL))


def _receive(pipe):
    import pickle

    return pickle.loads(pipe.recv_bytes())


def _host(value: Any) -> Any:
    """Copy of a result tree with every tensor on the host (safe to pickle)."""
    import torch

    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _host(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_host(item) for item in value)
    return value


def _for_transfer(output: Any, provider: Any) -> Any:
    """Make a provider output picklable for a worker.

    Results move to the host; wavefunction payloads that the provider can look up by
    identifier stay on the server (they may be large, on the GPU, or unpicklable).
    """
    if not isinstance(output, ElectronicStructureResult):
        return output
    from .electronic.base import WavefunctionState

    result = dataclasses.replace(output, metadata=_host(output.metadata))
    result.to("cpu")
    states = getattr(provider, "_states", None)
    wavefunction = result.wavefunction
    if wavefunction is not None and isinstance(states, dict) and wavefunction.identifier in states:
        result.wavefunction = WavefunctionState(wavefunction.identifier)
    elif wavefunction is not None:
        result.wavefunction = dataclasses.replace(wavefunction, payload=_host(wavefunction.payload))
    return result


class _ServerChannel:
    """A worker's handle on the server provider (one RPC connection, one lock)."""

    def __init__(self, pipe, capabilities) -> None:
        self._pipe = pipe  # not "connection": that name marks Berry-model providers
        self.capabilities = capabilities
        self.lock = threading.Lock()

    def call(self, *message):
        with self.lock:
            _send(self._pipe, message)
            status, value = _receive(self._pipe)
        if status == "error":
            raise value
        return value

    def evaluate_batch(self, requests, *, return_exceptions: bool = False):
        outputs = self.call("evaluate", list(requests))
        if not return_exceptions:
            for output in outputs:
                if isinstance(output, BaseException):
                    raise output
        return outputs


class _WorkerMemberProvider(MemberProvider):
    """Member proxy inside a worker: evaluation via the worker's dispatcher (which
    forwards to the server), state operations directly to the server."""

    def __init__(self, dispatcher, member, state: _ServerChannel) -> None:
        super().__init__(dispatcher, member)
        self.state = state

    def adopt_wavefunction(self, wavefunction) -> None:
        return None  # results are created, and kept, on the server

    def set_checkpoint_references(self, identifiers) -> None:
        # the server-side proxy releases only this member's own wavefunctions: tell it
        # which ones were returned to this member since the last report
        created, self.owned = frozenset(self.owned), set()
        self.state.call("set_references", self.member, frozenset(identifiers), created)

    def dump_state(self, directory: Path) -> dict[str, Any]:
        return self.state.call("dump_state", self.member, Path(directory))

    def load_state(self, directory: Path, metadata: dict[str, Any]) -> None:
        self.state.call("load_state", self.member, Path(directory), metadata)


def _worker_main(
    worker,
    members,
    configs,
    evaluate_end,
    state_end,
    results_queue,
    capabilities,
    max_wait,
    member_threads,
    resume,
) -> None:
    """Entry point of a CPU worker process (spawned; never initializes CUDA)."""
    import os

    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = str(member_threads)
    import torch

    torch.set_num_threads(member_threads)
    with contextlib.suppress(RuntimeError):  # already initialized
        torch.set_num_interop_threads(member_threads)
    from .simulation import SimulationRunner

    remote = _ServerChannel(evaluate_end, capabilities)
    state = _ServerChannel(state_end, capabilities)
    dispatcher = BatchingDispatcher(remote, max_wait=max_wait)
    proxies = {member: _WorkerMemberProvider(dispatcher, member, state) for member in members}
    outcome: dict[int, Any] = {}

    def work(member: int, config: SimulationConfig, restart: bool) -> None:
        runner = None
        try:
            runner = SimulationRunner(config, proxies[member], restart=restart)
            runner.electronic_device = runner.device  # the server moves requests itself
            outcome[member] = runner.propagate()
        except BaseException as exc:
            outcome[member] = exc
        finally:
            if runner is not None:
                runner.close()
            record_outcome(config, outcome.get(member))
            dispatcher.retire(member)

    threads = [
        threading.Thread(target=work, args=(member, config, restart), name=f"aims-member-{member}")
        for member, config, restart in zip(members, configs, resume)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    dispatcher.close()
    with remote.lock:
        _send(evaluate_end, ("retire",))
    import pickle

    for member, value in outcome.items():
        try:
            payload = pickle.dumps((member, value, torch.get_num_threads()))
        except Exception as exc:  # unpicklable result: report it instead of losing it
            payload = pickle.dumps(
                (member, RuntimeError(f"member result not transferable: {exc}"), 0)
            )
        results_queue.put(payload)
    results_queue.put(pickle.dumps(("done", worker, None)))


def _serve_electronic_structure(connection, worker, dispatcher, device, provider) -> None:
    from .electronic.base import request_on_device

    try:
        while True:
            message = _receive(connection)
            if message[0] == "retire":
                return
            try:
                requests = [request_on_device(r, device) for r in message[1]]
                outputs = dispatcher.submit(worker, requests)
                _send(connection, ("ok", [_for_transfer(o, provider) for o in outputs]))
            except BaseException as exc:
                _send(connection, ("error", exc))
    except (EOFError, OSError):
        return
    finally:
        dispatcher.retire(worker)


def _serve_wavefunction_store(connection, proxies: dict[int, MemberProvider]) -> None:
    try:
        while True:
            message = _receive(connection)
            operation, member, *arguments = message
            try:
                proxy = proxies[member]
                if operation == "set_references":
                    value = proxy.set_checkpoint_references(*arguments)
                elif operation == "dump_state":
                    value = proxy.dump_state(*arguments)
                elif operation == "load_state":
                    value = proxy.load_state(*arguments)
                else:
                    raise ValueError(f"unknown state operation {operation!r}")
                _send(connection, ("ok", value))
            except BaseException as exc:
                _send(connection, ("error", exc))
    except (EOFError, OSError):
        return


def _run_processes(
    configs, provider, *, max_wait, resume, resources: ResourcePlan
) -> EnsembleResult:
    import multiprocessing as mp
    import queue

    import torch

    from . import backend as B

    devices = {config.provider_device for config in configs}
    if len(devices) != 1:
        raise ValueError(
            f"ensemble members must share one electronic_device, got {sorted(devices)}"
        )
    device = torch.device(devices.pop())
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    member_device = torch.device(configs[0].dynamics.device)
    if member_device.type == "cuda":
        import warnings

        warnings.warn(
            "process-transport members on a CUDA device create one CUDA context per worker; "
            "use 'device cpu' with 'electronic_device cuda'",
            RuntimeWarning,
            stacklevel=3,
        )
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(resources.server_threads)
    B.set_device(device)

    dispatcher = BatchingDispatcher(provider, max_wait=max_wait)
    state_proxies = {
        member: MemberProvider(dispatcher, member, register=False) for member in range(len(configs))
    }
    context = mp.get_context("spawn")
    results_queue = context.Queue()
    workers, servers = [], []
    started = time.perf_counter()
    for worker in range(resources.workers):
        members = list(range(worker, len(configs), resources.workers))
        evaluate_server, evaluate_worker = context.Pipe()
        state_server, state_worker = context.Pipe()
        process = context.Process(
            target=_worker_main,
            name=f"aims-worker-{worker}",
            args=(
                worker,
                members,
                [configs[m] for m in members],
                evaluate_worker,
                state_worker,
                results_queue,
                provider.capabilities,
                max_wait,
                resources.member_threads,
                [resume[m] for m in members],
            ),
        )
        dispatcher.register(worker)
        process.start()
        evaluate_worker.close()
        state_worker.close()
        for target, args in (
            (_serve_electronic_structure, (evaluate_server, worker, dispatcher, device, provider)),
            (_serve_wavefunction_store, (state_server, state_proxies)),
        ):
            thread = threading.Thread(target=target, args=args, daemon=True)
            thread.start()
            servers.append(thread)
        workers.append(process)

    results: list[Any] = [None] * len(configs)
    threads_used: dict[int, int] = {}
    finished = 0
    try:
        while finished < len(workers):
            try:
                import pickle

                key, value, extra = pickle.loads(results_queue.get(timeout=5.0))
            except queue.Empty:  # check for crashed workers
                if all(not process.is_alive() for process in workers):
                    break
                continue
            if key == "done":
                finished += 1
            else:
                results[key] = value
                threads_used[key] = extra
        for process in workers:
            process.join()
    finally:
        dispatcher.close()
        _MEMBERS.pop(id(dispatcher), None)
        torch.set_num_threads(previous_threads)
    for member, value in enumerate(results):
        if value is None:
            results[member] = RuntimeError(
                f"worker {member % resources.workers} exited without a result for member {member}"
            )
    return EnsembleResult(
        results=tuple(results),
        requests_per_call=tuple(dispatcher.requests_per_call),
        members_per_call=tuple(dispatcher.members_per_dispatch),
        seconds=time.perf_counter() - started,
        electronic_structure_seconds=dispatcher.busy_seconds,
        engine_calls=getattr(provider, "engine_calls", None),
        resources=resources,
        member_threads_observed=tuple(threads_used.get(m, 0) for m in range(len(configs))),
    )
