"""Throughput of batched seqm FOMO-CASCI(2,2) ethylene evaluations (gradient + all NACs).

    python examples/ethylene_seqm/benchmark_batch.py cuda 1 4 16 64 256

Prints one JSON row per batch size and request kind (TBF with gradient, centroid
without).  Per-member cost that stays flat with batch size means the backend is
not vectorized over molecules.
"""

import json
import sys
import time
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")
from aims_berry import backend as B
from aims_berry.config import BOHR_PER_ANGSTROM
from aims_berry.electronic.base import ElectronicProperties, ElectronicStructureRequest
from aims_berry.electronic.seqm import SeqmProvider

device = sys.argv[1]
sizes = [int(v) for v in sys.argv[2:]] or [1, 2, 4, 8, 16, 32, 64, 128, 256]
B.set_device(device)
planar = (
    np.array(
        [
            [-0.6695, 0, 0],
            [0.6695, 0, 0],
            [-1.2321, 0.9289, 0],
            [-1.2321, -0.9289, 0],
            [1.2321, 0.9289, 0],
            [1.2321, -0.9289, 0],
        ]
    )
    * BOHR_PER_ANGSTROM
)
rng = np.random.default_rng(0)


def request(gradients=True):
    props = {ElectronicProperties.ENERGIES, ElectronicProperties.NACS}
    if gradients:
        props.add(ElectronicProperties.GRADIENTS)
    return ElectronicStructureRequest(
        atoms=("C", "C", "H", "H", "H", "H"),
        atomic_numbers=[6, 6, 1, 1, 1, 1],
        geometry=B.real(planar + 0.1 * rng.normal(size=planar.shape)),
        states=(0, 1, 2),
        properties=frozenset(props),
        active_state=1,
        time=0.0,
        gradient_states=(1,) if gradients else None,
        nac_pairs=((0, 1), (0, 2), (1, 2)),
    )


provider = SeqmProvider(states=3, parameters={"occ_mode": 2, "occ_kT": 3.85})  # FOMO-CASCI
provider.evaluate_batch([request() for _ in range(2)])  # warm-up / compile
rows = []
for n in sizes:
    for kind, grads in (("tbf", True), ("centroid", False)):
        reqs = [request(grads) for _ in range(n)]
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        best = float("inf")
        for _ in range(3 if n <= 64 else 2):
            t = time.perf_counter()
            out = provider.evaluate_batch(reqs)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            best = min(best, time.perf_counter() - t)
        rows.append(
            {
                "device": device,
                "kind": kind,
                "n": n,
                "seconds": round(best, 4),
                "per_member_ms": round(1000 * best / n, 2),
            }
        )
        print(json.dumps(rows[-1]), flush=True)
