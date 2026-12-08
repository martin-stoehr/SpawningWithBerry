"""Command-line interface for validation, dynamics, restart, and analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ._version import version_info, version_string
from .analysis import analyze_run
from .config import ConfigError, load_config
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
    execute = commands.add_parser("run", help="start a simulation")
    execute.add_argument("input", type=Path)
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
        "--seeds", required=True,
        help="initial-condition seeds: FIRST:STOP (STOP exclusive) or a comma-separated list",
    )
    ensemble.add_argument(
        "--transport", choices=("threads", "serial"), default="threads",
        help="threads: shared batches across members; serial: independent runs one after another",
    )
    ensemble.add_argument(
        "--max-wait", type=float, default=1.0,
        help="seconds a pending batch waits for members still busy with other work",
    )
    ensemble.add_argument("--restart", action="store_true", help="resume every member's checkpoint")
    analyze = commands.add_parser("analyze", help="export observables and plots")
    analyze.add_argument("history", type=Path, help="simulation.h5 or its run directory")
    analyze.add_argument("--input", type=Path, help="input file defining observable records")
    analyze.add_argument("--output", type=Path, default=Path("analysis"))
    export_xyz = commands.add_parser(
        "export-xyz", help="export committed TBF geometries from simulation.h5"
    )
    export_xyz.add_argument(
        "history", type=Path, help="simulation.h5 or its run directory"
    )
    export_xyz.add_argument("--output", type=Path, default=Path("geometries"))
    export_readable = commands.add_parser(
        "export-readable", help="export committed history as readable CSV/JSON files"
    )
    export_readable.add_argument(
        "history", type=Path, help="simulation.h5 or its run directory"
    )
    export_readable.add_argument("--output", type=Path, default=Path("readable"))
    return parser


def _validated_config(path: Path):
    config = load_config(path)
    atoms, positions = read_xyz(config.geometry, config.geometry_units)
    masses_and_widths(atoms, config.gaussian_widths, config.nuclear_masses)
    if config.momenta is not None and not config.momenta.is_file():
        raise ConfigError(f"momenta file does not exist: {config.momenta}")
    if config.hessian is not None and not config.hessian.is_file():
        raise ConfigError(f"Hessian file does not exist: {config.hessian}")
    return config, atoms, positions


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
        print(json.dumps({
            "valid": True,
            "provider": config.provider,
            "atoms": len(atoms),
            "degrees_of_freedom": int(positions.size),
            "states": config.num_states,
            "steps": config.nsteps,
            "run_directory": str(config.run_directory),
        }, indent=2))
        return 0
    if args.command == "run":
        config, _, _ = _validated_config(args.input)
        result = run(config)
        print(result.history)
        return 0
    if args.command == "ensemble":
        from .ensemble import member_configs, run_ensemble
        config, _, _ = _validated_config(args.input)
        if ":" in args.seeds:
            first, stop = (int(value) for value in args.seeds.split(":"))
            seeds = list(range(first, stop))
        else:
            seeds = [int(value) for value in args.seeds.split(",") if value]
        outcome = run_ensemble(
            member_configs(config, seeds), transport=args.transport,
            max_wait=args.max_wait, restart=args.restart,
        )
        for seed, value in zip(seeds, outcome.results):
            print(seed, f"FAILED: {value}" if isinstance(value, BaseException) else value.history)
        if outcome.batch_sizes:
            sizes = outcome.batch_sizes
            print(f"{len(sizes)} provider calls, mean batch {sum(sizes) / len(sizes):.1f}, "
                  f"max {max(sizes)}")
        print(f"wall time {outcome.seconds:.1f} s")
        return 1 if outcome.failed else 0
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
    observables = load_config(args.input).observables if args.input else ()
    for product in analyze_run(history, args.output, observables):
        print(product)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
