"""An ensemble of AIMS simulations (many initial conditions) sharing PySEQM batches.

Every initial condition (IC) is an independent AIMS simulation with its own Wigner
sample (``random_seed``) and run directory.  The ICs share one PySEQM provider, which
evaluates the waiting electronic-structure requests of all ICs in one batched call.

    cd examples/ethylene_seqm
    python pyseqm_run_ensemble.py --seeds 87062:87094            # 32 ICs
    python pyseqm_run_ensemble.py --seeds 87062:87070 --transport threads
    python pyseqm_run_ensemble.py --seeds 87062:87094 --cpu-workers 8 --server-threads 4
    python pyseqm_run_ensemble.py --seeds 87062:87094 --memory-limit "20 GB"
    python pyseqm_run_ensemble.py --seeds 87062:87094 --restart  # continue every IC
    python pyseqm_run_ensemble.py --seeds 87062:87094 --restart --failed fresh

Restarts (``--restart``) continue each IC from its checkpoint.  ICs that failed, or have no
checkpoint (killed before the first one, or seeds new to the ensemble), stay failed unless
``--failed resume`` (continue them from their last checkpoint, e.g. after a GPU failure that hit
every IC) or ``--failed fresh`` (start them over; the old run directory is kept as
``seed-<seed>.failed-N``).  Raise ``--simulation-time`` to extend finished ICs.

Transports (``--transport``):
- ``processes`` (default when PySEQM runs on the GPU): the ICs run as threads inside
  ``--cpu-workers`` worker processes on the CPU; PySEQM runs in this process on
  ``--electronic-device``.  It uses about ``cpu_workers * member_threads + server_threads``
  CPU threads.  This is the fastest setup measured (32 ICs: 7.3 s per 20 au step on an
  A100 with 8 workers; more workers did not help).
- ``threads``: all ICs as threads of this process (default on the CPU).
- ``serial``: one IC after the other (reference behaviour, no shared batches).

The PySEQM settings are those of ``pyseqm_run.py``.  Each IC writes to
``<run-root>/seed-<seed>``.
"""

import argparse
from pathlib import Path

import torch
from pyseqm_run import DEFAULT_INPUT, make_provider

from aims_berry import load_config, run_ensemble
from aims_berry.config import parse_seeds
from aims_berry.ensemble import member_configs


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input", nargs="?", type=Path, default=DEFAULT_INPUT)
    parser.add_argument(
        "--seeds", default="87062:87070", help="'first:stop' (stop excluded) or 'a,b,c'"
    )
    parser.add_argument(
        "--run-root", type=Path, help="parent of the per-IC run directories (default: input's)"
    )
    parser.add_argument("--simulation-time", type=float, help="override, in au")
    parser.add_argument(
        "--electronic-device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="device of the PySEQM calculations (default: cuda if available)",
    )
    parser.add_argument(
        "--transport", default="auto", choices=("auto", "processes", "threads", "serial")
    )
    parser.add_argument(
        "--max-wait",
        type=float,
        default=10.0,
        help="seconds a batch waits for ICs still busy with other work",
    )
    parser.add_argument("--cpu-workers", type=int, help="worker processes (default: up to 16)")
    parser.add_argument("--member-threads", type=int, default=1, help="threads per worker")
    parser.add_argument("--server-threads", type=int, default=4, help="threads of PySEQM's process")
    parser.add_argument("--restart", action="store_true", help="continue every IC's checkpoint")
    parser.add_argument(
        "--failed",
        choices=("keep", "resume", "fresh"),
        default="keep",
        help="with --restart: what to do with ICs that failed or have no checkpoint",
    )
    parser.add_argument(
        "--memory-limit", help="GPU memory per PySEQM call ('20 GB', or a fraction such as 0.8)"
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_arguments(argv)
    base = load_config(args.input)
    # The ICs' small dynamics tensors stay on the CPU; only PySEQM uses the GPU.
    dynamics = {"device": "cpu"}
    if args.simulation_time is not None:
        dynamics["simulation_time"] = args.simulation_time
    electronic = {"device": args.electronic_device}
    if args.memory_limit is not None:
        limit = args.memory_limit
        electronic["memory_limit"] = float(limit) if limit.replace(".", "", 1).isdigit() else limit
    base = base.with_changes(dynamics=dynamics, electronic=electronic)
    seeds = parse_seeds(args.seeds)
    configs = member_configs(base, seeds, root=args.run_root)

    provider = make_provider(base)
    outcome = run_ensemble(
        configs,
        provider,
        transport=args.transport,
        max_wait=args.max_wait,
        restart=args.restart,
        failed=args.failed,
        cpu_workers=args.cpu_workers,
        member_threads=args.member_threads,
        server_threads=args.server_threads,
    )

    plan = outcome.restart_plan or ("new",) * len(seeds)
    for seed, action, value in zip(seeds, plan, outcome.results):
        label = f"seed {seed}" + ("" if action == "new" else f" [{action}]")
        if isinstance(value, BaseException):
            print(f"{label}: FAILED: {value}")
        else:
            state = value.state
            print(
                f"{label}: t = {state.quantum_time:.1f} au, {len(state.trajectories)} TBFs, "
                f"{value.history}"
            )
    sizes = outcome.requests_per_call
    if sizes:
        print(
            f"{len(sizes)} batched calls ({provider.engine_calls} PySEQM calls), "
            f"mean batch {sum(sizes) / len(sizes):.1f}, max {max(sizes)}; "
            f"PySEQM busy {outcome.electronic_structure_seconds:.1f} s"
        )
    if outcome.resources is not None:
        plan = outcome.resources
        print(
            f"{plan.workers} worker processes x {plan.member_threads} threads + PySEQM "
            f"{plan.server_threads} threads ({plan.compute_threads} of {plan.cpu_budget} CPUs)"
        )
    if outcome.memory:
        print(outcome.memory)
    print(f"wall time {outcome.seconds:.1f} s for {len(seeds)} ICs")
    return 1 if outcome.failed else 0


if __name__ == "__main__":  # required: worker processes re-import this module
    raise SystemExit(main())
