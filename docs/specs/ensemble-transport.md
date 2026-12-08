# Spec: process transport for batched ensembles (option C)

Status: implemented (steps 1–4; `eager` dispatch, step 5, still open) · 2026-12-07 · `aims_berry/ensemble.py`

## 1. Why

`run_ensemble(..., transport="threads")` runs every initial condition in a thread of one
process. All requests go to one dispatcher thread, which sends them to the provider as a
single batched call. That fills the GPU, but two limits remain:

1. **One interpreter.**
   - The members' own Python work (Verlet updates, matrix assembly, checkpoints, HDF5
     output) is about 0.2 s per step per member for ethylene.
   - Under the GIL it runs serially: 12 members spend about 2.4 s per step that never
     overlaps with GPU work.
   - The seqm call itself is mostly host-side kernel launching and holds the GIL too, so
     even the dispatcher cannot overlap with member work.
2. **Every member on the simulation device.**
   - The members' tiny tensors (N×N amplitudes and matrices, a few Verlet vectors) live
     on the GPU along with the electronic structure.
   - For such small matrices the GPU is slower than the CPU (launch latency). Before the
     Lagrangian phases this cost half the GPU runtime; it is minor now, but it still
     scales with members × steps.

## 2. Design

- **The knob.** `run_ensemble(transport=...)` and `aims-berry ensemble --transport`:
  - `serial`: independent runs one after another;
  - `threads`: option A;
  - `processes`: this spec.

  The default stays `threads` until `processes` is validated.

### 2.1 Processes

```text
member process k (CPU)                         server process (GPU)
SimulationRunner(config_k, RemoteProvider) ──► BatchingDispatcher ──► provider.evaluate_batch
   requests (numpy, KB) / results (numpy, KB)      owns the PySEQM engine and all wavefunction state
```

- **Server.** One process owns the provider on the electronic-structure device. It reuses
  `BatchingDispatcher` unchanged: its queue is fed by one receiver thread per member
  connection, which needs little GIL time because it mostly waits on the socket.
- **Workers, not one process per member.** A pool of `ensemble_cpu_workers` W worker
  processes (`spawn` start method; CUDA is never initialized in workers) hosts the M
  members:
  - members are assigned round-robin, as threads inside their worker;
  - each member runs an unchanged `SimulationRunner` whose provider is a `RemoteProvider`,
    with the same interface as `MemberProvider`;
  - inside a worker, its members' requests are coalesced by the option-A dispatcher before
    they are forwarded, so the server sees at most W connections.

  W = 1 is option A in a separate process, and W = M is one process per member. The
  machine load is bounded by W × `member_threads` CPU threads, plus one server process,
  whatever M is. That way the CPU cannot be flooded before the GPU is saturated.
  - **Default W:** `min(M, max(1, os.cpu_count() // member_threads - 1))`.
  - **Recommended W:** roughly the number of members whose Python work fits into one
    GPU batch time.
  - **Scheduler allocations:** when running under an allocation, W should follow the
    granted cores (`SLURM_CPUS_PER_TASK` and similar), not `cpu_count`.
- **Transport.** `multiprocessing` `Connection` pairs, pickled payloads.
  - A request carries a geometry (natom×3 float64), small tuples, and a wavefunction
    *identifier*.
  - A result carries energies, masked gradients and NACs, metadata, and an identifier.
  - Both are kilobytes. Pickling them costs microseconds against a ~1 s seqm call, so
    CUDA IPC or shared memory is not worth its complexity here.

### 2.2 Devices: `electronic_device`

New config keyword `electronic_device` (default: same as `device`). With
`transport processes`:
- the server uses `electronic_device` (e.g. `cuda:3`);
- members use `device` (recommended `cpu`).

`ElectronicStructureRequest.geometry` arrives on the member's device and the server moves
it to `electronic_device`. Results come back as host arrays, and `validate()` puts them on
the member's device. A member never touches CUDA, so many members can share one GPU
without each creating a CUDA context (about 300–500 MB each).

The same split is useful without ensembles: a single run with `device cpu` and
`electronic_device cuda` keeps the quantum step on the CPU. Implement it first, in step 1
of §4.

### 2.3 Wavefunction state stays on the server

PySEQM payloads (wavefunctions, state references, CVX warm starts) and PySCF payloads
(MO coefficients, `gto.Mole`) are large or unpicklable and never leave the server:
- A result's `WavefunctionState` carries only the identifier (`payload=None`). Both
  providers already resolve identifier-only references through `_states`.
- `set_checkpoint_references`, `dump_state(directory)` and `load_state(directory, meta)`
  become RPCs, with the same per-member semantics as `MemberProvider`:
  - the server keeps the union of members' references;
  - it dumps only the calling member's states, into that member's checkpoint directory
    (all processes share the filesystem);
  - loads merge instead of replacing.
- `adopt_wavefunction` is a no-op on members: results are created on the server already.

### 2.4 Dispatch policies

`dispatch` option, server side:
- **`barrier` (default):** as in option A. Dispatch when every active member waits, or
  `max_wait` after the oldest pending request. Batches are largest, but the GPU idles
  while the slowest member finishes its Python work.
- **`eager` (pipelined, double-buffered):**
  - Dispatch as soon as the GPU is free and at least `min_batch` requests (or
    `max_wait`) are pending.
  - While batch k runs, members that already received batch k−1 prepare batch k+1, so
    GPU time and member CPU time overlap.
  - Smaller batches, less idle time. Which policy is better depends on the fixed per-call
    cost of seqm (currently ~1.1 s): a large fixed cost favours `barrier`. Measure both
    (§5).

CUDA streams on the server are not part of this plan. While a seqm call is bound by
host-side launches and syncs, concurrent streams fed from one interpreter do not run
faster than one batched call. Revisit for large molecules, or together with CUDA graphs
once seqm's launch sequence is static.

### 2.5 Failures, restarts, determinism

- **A member fails or crashes.** Its connection closes and the server retires it. Other
  members continue, and its slot in `EnsembleResult` reports the error.
- **The server fails.** Every member receives an `ElectronicStructureError`, checkpoints,
  and stops. The ensemble restarts from members' checkpoints (`--restart`), as with
  threads.
- **Determinism.** Results are batch-independent, so member trajectories equal solo runs,
  as tested for threads. Cross-device continuations agree to roundoff. A member can switch
  between `threads` and `processes`, or move devices, at any restart, because checkpoints
  hold host arrays and provider state files only.

## 3. Interfaces

```python
run_ensemble(configs, provider=None, *, transport="threads" | "serial" | "processes",
             max_wait=1.0, dispatch="barrier" | "eager", min_batch=1,
             cpu_workers=None, member_threads=1, restart=False, provider_factory=None)
```

- `provider` must be picklable for `processes`, or be given as `provider_factory`. The
  server builds it from `configs[0]` by default.
- `member_threads` is `torch.set_num_threads` per member process, to avoid
  oversubscribing the CPU.
- CLI: `aims-berry ensemble INPUT --seeds A:B --transport processes [--dispatch eager]
  [--max-wait S] [--cpu-workers W] [--member-threads K]`.
- Input keywords mirror the arguments: `ensemble_transport processes`,
  `ensemble_cpu_workers W`, `ensemble_member_threads K`, `ensemble_dispatch eager`. The
  first two are already parsed.
- `ensemble_transport` and `--transport` are the on/off switch: `threads` stays available
  unchanged.

## 4. Implementation steps (each with tests)

1. **`electronic_device`.**
   - Config keyword; the runner keeps member tensors on `device` and the seqm provider
     moves requests to `electronic_device`.
   - Test: CPU-member/CPU-provider bitwise against the current path; CPU-member/CUDA-
     provider within roundoff (on the GPU node).
2. **Server, worker pool and `RemoteProvider`**, with one member and `barrier`.
   - Capabilities handshake, `evaluate_batch`, error forwarding (non-electronic errors
     re-raised in the member with their message).
   - Test: identical results to `threads` for the toy provider of
     `tests/test_ensemble_batching.py`.
3. **State RPCs and identifier-only payloads.**
   - Tests: checkpoint and restart of a member under `processes`; resume it under
     `threads` and vice versa; PySCF payloads (unpicklable `Mole`) never cross the
     connection.
4. **Many members per worker, worker cap, failures.**
   - Test: M = 10 members on W = 3 workers give identical trajectories to `threads`.
   - Member crash (`os._exit` in a test provider hook), server crash, timeouts.
   - Test: other members finish; the ensemble returns per-member errors.
5. **`eager` dispatch.**
   - Test: with a provider that sleeps proportional to `a + b N`, eager overlaps member
     work. Assert lower wall time than barrier for small `a`, and the reverse for large
     `a`.
6. **Benchmark and defaults.** Ethylene FOMO-CASCI and CVX, 8/16/32/64 initial conditions
   on one A100. Compare `serial`, `threads`, `processes` + `barrier`, and `processes` +
   `eager`. Report wall time per step, batch fill, and GPU utilization. Choose the
   defaults from the data.

## 5. Expected performance (model, to be replaced by step 6)

Model, from the measured ethylene numbers:
- a seqm call costs about 1.1 s plus 6 ms per molecule;
- per member and step there are 2.6 calls of 1.7 molecules each;
- each member does 0.2 s of Python bookkeeping per step.

For 12 members:

| Transport | Wall time per step | Relative to serial |
| --- | --- | --- |
| serial | 37 s | 1× |
| threads (barrier) | 5.6–7 s | 5–6.5× |
| processes (barrier) | about 3.5 s | about 10× |
| processes (eager) | up to the GPU-bound limit, about 3 s | up to 12× |

The gap between threads and processes grows with the member count. It also grows as seqm's
fixed per-call cost falls, because the serialized Python work becomes the larger share.
Measured `threads` numbers are in §6.

## 6. Measurements

Ethylene OM3 FOMO-CASCI(2,2), 400 au (20 outer steps) per initial condition, A100 (GPU 3),
new seqm layout (`04eb487`):

| Initial conditions | serial | threads | Speed-up | Provider calls (threads) | Mean / max batch |
| --- | --- | --- | --- | --- | --- |
| 8 | 249 s | 60 s | 4.2× | 33 | 5.8 / 8 |
| 16 | ~500 s (est.) | 198 s (167 s with max_wait 10) | 2.5× (3.0×) | 89 (75) | 6.0 / 16 (7.1 / 16) |
| 32 | ~1000 s (est.) | 268 s (250 s with max_wait 10) | 3.7× (4.0×) | 97 (81) | 11.0 / 32 (13.2 / 32) |

Serial estimates use the measured 31 s per member.

Breakdown at 32 members (`max_wait 10`), 250 s wall time:
- **Provider (seqm) busy:** 184 s (74%).
- **Idle, waiting for serialized member Python work:** 66 s (26%). This is what processes
  (C) can overlap.
- **seqm calls:** 81 dispatches became 120 seqm calls. TBF requests (with gradients) and
  centroid requests (without) are separate calls.
- **Fixed cost dominates:** at ~1.1 s fixed cost per call, about 130 s of the 250 s is
  per-call overhead, independent of batch size.

After merging TBF and centroid requests into one seqm call (commit `8b36ea6`), the same
run takes 206 s (4.8× serial):
- 81 dispatches are now 81 seqm calls;
- the provider is busy 136 s (66%) and idle 70 s (34%).

The idle share is now the larger lever for the process transport.

Process transport (commit `83f575b`). Setup: 32 members, 400 au, `max_wait 10`, members
on `device cpu`, provider on `electronic_device cuda`:

| Transport | Resources | Wall time | Provider busy | Idle |
| --- | --- | --- | --- | --- |
| threads (all on CUDA) | 1 process | 204 s | 137 s | 33% |
| threads (CPU members, CUDA provider) | 1 process | 189 s | 133 s | 30% |
| processes | 8 workers x 1 + server 4 threads (12 CPUs) | 146 s | 121 s | 17% |
| processes | 16 workers x 1 + server 4 threads (20 CPUs) | 150 s | 125 s | 16% |

Reading the table:
- **Overall:** about 6.9× serial (~1000 s) and 1.4× the thread transport.
- **Worker count:** more than 8 workers does not help at this size.
- **What remains:** the run is seqm-bound. 77 calls × ~1.1 s of fixed cost is about 85 s of
  the 121 s busy time.
- **Idle time:** the remaining ~17% includes the start-up of the spawned workers (each
  imports torch).

`eager` dispatch would trade batch size for fewer idle gaps. With the fixed cost this large
it would add calls, so it is deferred until seqm's per-call cost falls.

Levers, by expected gain at this size (lever 2 done, lever 3 done):
1. **Lower seqm's fixed per-call cost.** It dominates even at batch size 1 (seqm side).
2. **Merge TBF and centroid requests into one seqm call** (gradients for the union of
   states). That removes about a third of the calls (aims-berry side).
3. **The process transport.** It recovers up to the 26% idle share, and more as levers 1–2
   shrink the provider time.
4. **Fewer dispatches.** Members run out of phase (per-TBF refinements, spawns, spawn
   backpropagation): 81 dispatches for 20 outer steps.

