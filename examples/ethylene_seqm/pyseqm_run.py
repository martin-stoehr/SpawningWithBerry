"""One AIMS simulation (one initial condition) with PySEQM OM3/CVX-NDDO.

The electronic structure comes from aims-berry's batched PySEQM provider
(``aims_berry.electronic.seqm.SeqmProvider``) rather than a hand-written callable.  The
provider evaluates all TBF and centroid geometries of a step in one PySEQM call, keeps
each TBF's own warm start and state references (no cross-talk between TBFs), aligns
root phases from wavefunction overlaps, and converts eV/Angstrom to atomic units.

    cd examples/ethylene_seqm
    python pyseqm_run.py                                  # aims-cvx.in next to this script
    python pyseqm_run.py my.in --electronic-device cuda   # PySEQM on the GPU
    python pyseqm_run.py --simulation-time 100 --run-directory run-test
    python pyseqm_run.py --restart                        # continue from the checkpoint

The electronic-structure settings below take the place of the input's ``provider_option``
lines; geometry, initial condition, time steps, and spawning come from the input file.
"""

import argparse
import dataclasses
from pathlib import Path

import torch

from aims_berry import load_config, run
from aims_berry.electronic.seqm import SeqmProvider

DEFAULT_INPUT = Path(__file__).parent / "aims-cvx.in"

# OM3/CVX-NDDO for the num_states lowest singlets.
SEQM_SETTINGS = {
    "method": "OM3",
    "excited_method": "cvx",  # or "casci" (then also set active_mo_indices / fomo_kT)
    "scf_eps": 1.0e-10,
    # Damped linear mixing; the accelerated converger [4, {}] can land on a higher
    # SCF solution of twisted ethylene.
    "scf_converger": [0, 0.2],
}
SEQM_OPTIONS = {
    "cvx_gradients": "analytic",
    # Atomic SCF guess at every step: a carried-over density can trap the SCF on a
    # metastable branch that later disappears (a jump in all state energies).
    "warm_start_density": False,
    # Per-TBF CVX warm start (reference and amplitudes of the previous step).
    "warm_start": True,
    # Continuity gates: a failed gate refines the nuclear step of that TBF.
    "ci_root_overlap_min": 0.7,
    "energy_gradient_consistency_tolerance": 1.0e-4,
    "continuity_policy": "error",
}


def make_provider(num_states: int, charge: int = 0) -> SeqmProvider:
    return SeqmProvider(num_states=num_states, charge=charge, options=SEQM_OPTIONS, **SEQM_SETTINGS)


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
    overrides = {"device": args.device, "electronic_device": args.electronic_device}
    if args.simulation_time is not None:
        overrides["simulation_time"] = args.simulation_time
    if args.run_directory is not None:
        overrides["run_directory"] = args.run_directory
    config = dataclasses.replace(config, **overrides)

    provider = make_provider(config.num_states, config.charge)
    result = run(config, provider=provider, restart=args.restart)

    state = result.state
    print(f"reached t = {state.quantum_time:.1f} au after {state.step} steps")
    print(f"{len(state.trajectories)} TBFs, {provider.engine_calls} PySEQM calls")
    print(f"history: {result.history}")


if __name__ == "__main__":  # required: pyseqm_run_ensemble.py (and its workers) import this
    main()
