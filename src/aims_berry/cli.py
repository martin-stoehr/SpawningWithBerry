"""Command-line interface for validation, dynamics, restart, and analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ._version import version_info, version_string
from .analysis import analyze_run
from .config import ConfigError, load_config, parse_seeds
from .geometry import masses_and_widths, read_xyz
from .io import export_readable_history, export_xyz_history
from .simulation import restart_from_checkpoint, run


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aims-berry")
    parser.add_argument("--version", action="version", version=version_string())
    commands = parser.add_subparsers(dest="command", required=True)
    version = commands.add_parser("version", help="show package and source revision")
    version.add_argument("--json", action="store_true", dest="as_json")
    validate = commands.add_parser("validate", help="parse and validate an input file")
    validate.add_argument("input", type=Path)
    point = commands.add_parser(
        "single-point",
        help="evaluate the input's electronic section alone (provider as the dynamics build it)",
    )
    point.add_argument("input", type=Path)
    point.add_argument(
        "--geometry", type=Path, help="XYZ file in the input's units; default: the input's geometry"
    )
    convert = commands.add_parser(
        "convert", help="write an input (keyword format or YAML) as a YAML input"
    )
    convert.add_argument("input", type=Path)
    convert.add_argument(
        "-o", "--output", type=Path, help="YAML file to write (default: INPUT with .yaml; - prints)"
    )
    convert.add_argument(
        "--defaults", action="store_true", help="write every field, also those at their default"
    )
    convert.add_argument("--force", action="store_true", help="overwrite an existing output")
    execute = commands.add_parser("run", help="start a simulation (or an ensemble input)")
    execute.add_argument("input", type=Path)
    _restart_arguments(execute, "continue from the checkpoint(s) in the input's run_directory")
    restart = commands.add_parser("restart", help="resume an exact checkpoint")
    restart.add_argument("checkpoint", type=Path)
    restart.add_argument(
        "--simulation-time",
        type=float,
        help="extend the checkpoint endpoint in atomic units",
    )
    restart.add_argument(
        "--device",
        help="continue on this device (cpu, cuda, cuda:N) instead of the original one",
    )
    ensemble = commands.add_parser(
        "ensemble", help="run several initial conditions with shared batched electronic structure"
    )
    ensemble.add_argument("input", type=Path)
    ensemble.add_argument(
        "--seeds",
        help="initial-condition seeds, FIRST:STOP (STOP exclusive) or a comma-separated list; "
        "default: the input's ensemble.seeds",
    )
    ensemble.add_argument(
        "--transport",
        choices=("auto", "threads", "processes", "serial"),
        help="threads: shared batches across members in one process; processes: members in "
        "worker processes, provider in this one; serial: independent runs one after "
        "another; default: the input's ensemble.transport",
    )
    ensemble.add_argument("--cpu-workers", type=int, help="worker processes (processes transport)")
    ensemble.add_argument(
        "--member-threads", type=int, help="torch/BLAS threads per worker process"
    )
    ensemble.add_argument(
        "--server-threads", type=int, help="torch/BLAS threads of the provider process"
    )
    ensemble.add_argument(
        "--max-wait",
        type=float,
        help="seconds a pending batch waits for members still busy with other work; "
        "default: the input's ensemble.max_wait",
    )
    _restart_arguments(ensemble, "continue every member from its checkpoint")
    analyze = commands.add_parser("analyze", help="export observables and plots")
    analyze.add_argument("history", type=Path, help="simulation.h5 or its run directory")
    analyze.add_argument("--input", type=Path, help="input file defining observable records")
    analyze.add_argument("--output", type=Path, default=Path("analysis"))
    export_xyz = commands.add_parser(
        "export-xyz", help="export committed TBF geometries from simulation.h5"
    )
    export_xyz.add_argument("history", type=Path, help="simulation.h5 or its run directory")
    export_xyz.add_argument("--output", type=Path, default=Path("geometries"))
    export_readable = commands.add_parser(
        "export-readable", help="export committed history as readable CSV/JSON files"
    )
    export_readable.add_argument("history", type=Path, help="simulation.h5 or its run directory")
    export_readable.add_argument("--output", type=Path, default=Path("readable"))
    return parser


def _restart_arguments(parser, help_text: str) -> None:
    parser.add_argument("--restart", action="store_true", help=help_text)
    parser.add_argument(
        "--failed",
        choices=("keep", "resume", "fresh"),
        default="keep",
        help="with --restart, ensemble members that failed or have no checkpoint: keep them "
        "failed (default), resume them from their last checkpoint, or start them fresh "
        "(old run directory kept as <name>.failed-N)",
    )


def _run_ensemble_cli(config, transport, max_wait, restart, failed="keep") -> int:
    from collections import Counter

    from .ensemble import run_ensemble

    outcome = run_ensemble(
        config, transport=transport, max_wait=max_wait, restart=restart, failed=failed
    )
    plan = outcome.restart_plan or ("new",) * len(outcome.results)
    for seed, action, value in zip(config.ensemble.seeds, plan, outcome.results):
        label = "" if action == "new" else f" [{action}]"
        print(
            f"{seed}{label}",
            f"FAILED: {value}" if isinstance(value, BaseException) else value.history,
        )
    if outcome.restart_plan:
        counts = Counter(outcome.restart_plan)
        print(
            "restart: "
            + ", ".join(
                f"{counts[key]} {name}"
                for key, name in (
                    ("resume", "resumed"),
                    ("fresh", "started fresh"),
                    ("failed", "kept failed"),
                )
                if counts[key]
            )
        )
    if outcome.requests_per_call:
        sizes = outcome.requests_per_call
        engine = "" if outcome.engine_calls is None else f", {outcome.engine_calls} engine calls"
        print(
            f"{len(sizes)} provider calls{engine}, mean batch {sum(sizes) / len(sizes):.1f}, "
            f"max {max(sizes)}; provider busy {outcome.electronic_structure_seconds:.1f} s"
        )
    if outcome.resources is not None:
        plan = outcome.resources
        print(
            f"{plan.workers} worker processes x {plan.member_threads} threads + provider "
            f"{plan.server_threads} threads ({plan.compute_threads} of {plan.cpu_budget} CPUs); "
            f"members per worker {plan.members_per_worker}"
        )
    if outcome.memory:
        print(outcome.memory)
    print(f"wall time {outcome.seconds:.1f} s")
    return 1 if outcome.failed else 0


def _validated_config(path: Path):
    config = load_config(path)
    atoms, positions = read_xyz(config.system.geometry, config.system.units)
    masses_and_widths(atoms, config.dynamics.gaussian_widths, config.system.masses)
    if (
        config.initial_conditions.momenta is not None
        and not config.initial_conditions.momenta.is_file()
    ):
        raise ConfigError(f"momenta file does not exist: {config.initial_conditions.momenta}")
    if (
        isinstance(config.initial_conditions.hessian, Path)
        and not config.initial_conditions.hessian.is_file()
    ):  # or `hessian provider`
        raise ConfigError(f"Hessian file does not exist: {config.initial_conditions.hessian}")
    return config, atoms, positions


def _convert(args: argparse.Namespace) -> int:
    from .config import dump_yaml

    config = load_config(args.input)
    to_stdout = args.output is not None and str(args.output) == "-"
    output = args.output or args.input.with_suffix(".yaml")
    if not to_stdout and output.resolve() == args.input.resolve():
        raise SystemExit("aims-berry convert: the output would overwrite the input")
    if not to_stdout and output.exists() and not args.force:
        raise SystemExit(f"aims-berry convert: {output} exists (--force overwrites it)")
    directory = Path.cwd() if to_stdout else output.resolve().parent
    text = f"# aims-berry input, converted from {args.input.name}\n\n" + dump_yaml(
        config, defaults=args.defaults, relative_to=directory
    )
    if to_stdout:
        print(text, end="")
        return 0
    output.write_text(text)
    print(output)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "version":
        info = version_info()
        if args.as_json:
            print(json.dumps(info, indent=2, sort_keys=True))
        else:
            print(version_string())
            print(f"source: {info['source']}")
            print(f"python: {info['python']}")
            print(f"package: {info['package_path']}")
        return 0
    if args.command == "validate":
        config, atoms, positions = _validated_config(args.input)
        print(
            json.dumps(
                {
                    "valid": True,
                    "provider": config.electronic.provider,
                    "atoms": len(atoms),
                    "degrees_of_freedom": int(positions.size),
                    "states": config.electronic.states,
                    "steps": config.dynamics.nsteps,
                    "run_directory": str(config.output.run_directory),
                },
                indent=2,
            )
        )
        return 0
    if args.command == "convert":
        return _convert(args)
    if args.command == "single-point":
        from .single_point import single_point

        config, _, _ = _validated_config(args.input)
        print(json.dumps(single_point(config, args.geometry), indent=2, default=str))
        return 0
    if args.command == "run":
        config, _, _ = _validated_config(args.input)
        if config.ensemble.seeds:
            return _run_ensemble_cli(config, None, None, args.restart, args.failed)
        result = run(config, restart=args.restart)
        print(result.history)
        return 0
    if args.command == "ensemble":
        config, _, _ = _validated_config(args.input)
        if args.seeds:
            config = config.with_changes(ensemble={"seeds": parse_seeds(args.seeds)})
        if not config.ensemble.seeds:
            raise SystemExit("aims-berry ensemble: give --seeds or set ensemble.seeds in the input")
        overrides = {
            "cpu_workers": args.cpu_workers,
            "member_threads": args.member_threads,
            "server_threads": args.server_threads,
        }
        config = config.with_changes(ensemble={k: v for k, v in overrides.items() if v is not None})
        return _run_ensemble_cli(config, args.transport, args.max_wait, args.restart, args.failed)
    if args.command == "restart":
        result = restart_from_checkpoint(
            args.checkpoint,
            simulation_time=args.simulation_time,
            device=args.device,
        )
        print(result.history)
        return 0
    if args.command == "export-xyz":
        print(export_xyz_history(args.history, args.output))
        return 0
    if args.command == "export-readable":
        print(export_readable_history(args.history, args.output))
        return 0
    history = args.history / "simulation.h5" if args.history.is_dir() else args.history
    observables = load_config(args.input).output.observables if args.input else ()
    for product in analyze_run(history, args.output, observables):
        print(product)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
