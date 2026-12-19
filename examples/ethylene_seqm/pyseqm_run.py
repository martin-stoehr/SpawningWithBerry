"""One AIMS simulation (one initial condition) with PySEQM OM3/CVX-NDDO.

The electronic structure comes from aims-berry's batched PySEQM provider
(``aims_berry.electronic.seqm.SeqmProvider``) rather than a hand-written callable.  The
provider evaluates all TBF and centroid geometries of a step in one PySEQM call, keeps
each TBF's own warm start and state references (no cross-talk between TBFs), aligns
root phases from wavefunction overlaps, and converts eV/Angstrom to atomic units.

    cd examples/ethylene_seqm
    python pyseqm_run.py                                  # aims-cvx.yaml next to this script
    python pyseqm_run.py my.yaml --electronic-device cuda   # PySEQM on the GPU
    python pyseqm_run.py --simulation-time 100 --run-directory run-test
    python pyseqm_run.py --restart                        # continue from the checkpoint

The provider is built here in Python, with PySEQM's own parameters and aims-berry's interface
settings (below, in place of the input's electronic section); geometry, initial condition,
continuity checks, time steps, and spawning come from the input file.
"""

import argparse
from pathlib import Path

import torch

from aims_berry import load_config, run
from aims_berry.electronic.seqm import SeqmProvider

DEFAULT_INPUT = Path(__file__).parent / "aims-cvx.yaml"

# OM3/CVX-NDDO: PySEQM's seqm_parameters, as for a standalone PySEQM run (the provider adds the
# molecule's elements and n_states).
SEQM_PARAMETERS = {
    "method": "OM3",
    "scf_eps": 1.0e-10,
    # Damped linear mixing; the accelerated converger [4, {}] can land on a higher
    # SCF solution of twisted ethylene.
    "scf_converger": [0, 0.2],
    "cvx_ci": {"enable": True, "gradients": "analytic"},  # or casci (active_mo_indices, ...)
}
INTERFACE = {
    # Atomic SCF guess at every step: a carried-over density can trap the SCF on a
    # metastable branch that later disappears (a jump in all state energies).
    "warm_start_density": False,
    # Per-TBF CVX warm start (reference and amplitudes of the previous step).
    "warm_start": True,
}


def make_provider(config) -> SeqmProvider:
    # The continuity checks are the driver's (the input's continuity section).
    return SeqmProvider(
        states=config.electronic.states,
        parameters=SEQM_PARAMETERS,
        interface=INTERFACE,
        charge=config.system.charge,
        # GPU memory one PySEQM call may use (the input's electronic.memory_limit, e.g. "40 GB"
        # or 0.8; none: all device memory); larger batches are split into several calls.
        memory_limit=config.electronic.memory_limit,
    )


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input", nargs="?", type=Path, default=DEFAULT_INPUT)
    parser.add_argument(
        "--device", default="cpu", help="device of the nuclear and amplitude propagation"
    )
    parser.add_argument(
        "--electronic-device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="device of the PySEQM calculations (default: cuda if available)",
    )
    parser.add_argument("--simulation-time", type=float, help="override, in au")
    parser.add_argument("--run-directory", type=Path, help="override the input's run_directory")
    parser.add_argument("--restart", action="store_true", help="resume from the checkpoint")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_arguments(argv)
    config = load_config(args.input)
    dynamics = {"device": args.device}
    if args.simulation_time is not None:
        dynamics["simulation_time"] = args.simulation_time
    output = {} if args.run_directory is None else {"run_directory": args.run_directory}
    config = config.with_changes(
        dynamics=dynamics, electronic={"device": args.electronic_device}, output=output
    )

    provider = make_provider(config)
    result = run(config, provider=provider, restart=args.restart)

    state = result.state
    print(f"reached t = {state.quantum_time:.1f} au after {state.step} steps")
    print(f"{len(state.trajectories)} TBFs, {provider.engine_calls} PySEQM calls")
    print(f"history: {result.history}")


if __name__ == "__main__":  # required: pyseqm_run_ensemble.py (and its workers) import this
    main()
