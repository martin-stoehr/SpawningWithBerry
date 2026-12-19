# Open points and future work

What is known to be missing, deferred, or worth doing next, after the torch port and
the batched PySEQM/ensemble work. Each item says why it is open and what would trigger
it. Design details live in the specs under [`docs/specs/`](specs/).

Current state, for reference:
- **Torch port.** Dynamics, Gaussian integrals, quantum propagation, spawning, and the
  gauge tracker run in float64 torch on `device cpu|cuda`.
- **Restarts.** Checkpoints hold host arrays, so a run continues on another device.
- **Batching.** All TBF and centroid evaluations of a step go to the provider in one
  batch (`evaluate_batch`).
- **Ensembles.** Independent initial conditions share batches (`ensemble.seeds`,
  `ensemble.transport: auto|threads|processes|serial`).
- **Performance.** Ethylene OM3 FOMO-CASCI, 32 initial conditions on one A100: 7.3 s per
  20 au step (early times, mostly one TBF each), about 240 fs per initial condition per
  GPU hour. See [`ensemble-transport.md` §6](specs/ensemble-transport.md#6-measurements).

## 1. Performance

The runs are limited by PySEQM's fixed cost per call (about 1.1 s at any batch size), not
by aims-berry. Most items below only pay off after item 1.1.

### 1.1 PySEQM per-call cost (seqm side, in progress)
- **Problem.** The s,p pack/unpack path loops over molecules in Python, and every call
  rebuilds the layout and topology from the species.
- **Fix.** Remove the loop, and cache the per-species plan for dynamics, where the
  molecule never changes.
- **Details:** [`seqm-batched-layout.md`](specs/seqm-batched-layout.md) §1–§4.
- **Expected gain.** About 85 s of the 121 s of PySEQM time in the 32-member benchmark is
  fixed cost. Every row of the performance table improves.

### 1.2 Re-measure after 1.1
Several decisions below were made under the 1.1 s fixed cost and should be revisited:
- **`eager` (pipelined) dispatch** (ensemble-transport §2.4). Deferred because more,
  smaller calls cost more while the fixed cost dominates.
- **`ensemble_max_wait`.** 10 s was best at the current cost; a cheaper provider favours
  shorter waits.
- **Worker count.** More than 8 workers did not help at 32 members; with a faster provider
  the members' Python work becomes the limit.
- **Larger ensembles.** 64 or more members have not been measured. Larger batches should
  amortize the fixed cost further, at about 6 ms per extra molecule.
- **Late-time cost.** All benchmarks are 400 au, mostly with one TBF per member. Spawning,
  centroids, spawn backpropagation, and 5 au coupling-region steps raise the per-step cost
  (one 4-TBF run was about 3× slower per step). A timing of a full 250 fs production
  ensemble would give the real budget.

### 1.3 Fewer dispatches per step
- **Problem.** Members run out of phase: per-TBF refinements, spawns, and backpropagation
  each issue their own requests. 20 outer steps took 81 dispatches.
- **Option.** Align members so that requests from different phases of the step meet in one
  batch, for example by letting a member's refinement requests wait for the next barrier.

### 1.4 Spawn backpropagation in single runs
- **Problem.** Backpropagation takes 11% of a single-member GPU run. It is one child stepping
  backwards, so there is nothing to batch it with unless several children spawn in the same
  step.
- **What already helps.** In ensembles its requests join other members' batches.
- **Option.** Propagate the children of the same step together. Deferred: no run showed
  simultaneous spawns.

### 1.5 Per-TBF Python loops
- **Status.** Under 1% of runtime now (deferred).
- **Why it may matter later.** It becomes visible once PySEQM is fast.
- **Candidates.** The remaining per-TBF loops, for example the post-processing of each
  electronic-structure result. Profile again before choosing.

### 1.6 GPU-side options
- **CUDA graphs or streams** in the electronic-structure server. These help only once
  PySEQM's launch sequence is static and host overhead is small (ensemble-transport §2.4).
- **Dynamics on the GPU.** The dynamics tensors are tiny, so `dynamics.device: cpu` with
  `electronic.device: cuda` is faster today. GPU dynamics would matter for large basis
  sets (many TBFs per member), which have not been tested.
- **Lower precision.** Not considered so far (float64 throughout, by decision). If tried,
  it should start with the electronic structure only, validated against finite
  differences and energy conservation.

### 1.7 Process transport overheads
- **Start-up.** Each worker imports torch, part of the remaining 17% idle time. A
  persistent worker pool, reused across ensembles or restarts, would remove it.
- **IPC.** Results and wavefunction state travel as pickled bytes (torch's shared-memory
  transfer lost results). This is fine for ethylene. Payload sizes grow with the system and
  active space and have not been measured for larger molecules.
- **Thread pools in ensembles.** `electronic_workers > 1` (the thread or process pool for
  unbatched providers) is rejected inside a batched ensemble. Combining the two would
  matter only for providers without a batched implementation.

### 1.8 Memory-bounded batches
`electronic.memory_limit` splits seqm batches to fit the GPU (input reference, `electronic`).
Open points:
- **Validation on the GPU.** Tested with a simulated device; the measured per-molecule cost for
  ethylene, and the overhead of the probe call and the synchronizations around each call, are
  still to be checked on the A100.
- **Estimates across restarts.** They are re-learned after each restart (one probe call per
  molecule kind). Storing them with the provider state would remove the probe.
- **Request type.** The key distinguishes gradients and couplings, not how many states have
  gradients; a batch whose gradient states grow is covered by the safety factor and the
  out-of-memory retry, not by the model.
- **CPU memory.** Not bounded (torch cannot measure it); large CPU batches rely on the
  operating system.

## 2. Electronic structure

### 2.1 PySEQM interface workarounds
These are workarounds in `electronic/seqm.py` that could be removed upstream:
- **Persistent per-call options.** `update_excited_states` options persist between calls,
  so the provider always passes `state_reference` explicitly
  ([`seqm-batched-layout.md` §6](specs/seqm-batched-layout.md)).
- **FOMO window cache.** PySEQM caches the FOMO smearing window on first use, so the provider
  resets `smearing_idx` before each call because batch sizes change.
- **NAC phase tracking.** PySEQM's own cross-call NAC phase tracking (`_nac_phase_ref`)
  depends on batch position and is disabled. Continuity is handled per TBF from
  `request.previous`.
- **FOMO and state tracking.** FOMO cannot be combined with active-space or state tracking,
  so FOMO-CASCI runs without `state_tracking`.
- **Requested API.** `Molecule.with_coordinates(...)` or an engine-level topology cache, so
  callers that build a new `Molecule` per call reuse it.

### 2.2 Method validation
- **FOMO-CASCI(2,2) for ethylene.** Chosen as a test method. A full production ensemble
  (`examples/ethylene_seqm/production.yaml`, 250 fs) has not been run or compared with the
  PySCF SA-CASSCF reference ([`ETHYLENE_PRODUCTION.md`](ETHYLENE_PRODUCTION.md)).
- **CVX-NDDO.** Validated by finite differences and a 1000 au trajectory without spawning.
  S1 and S2 stay within a few mEh near planarity, so spawning and state assignment there
  need a closer look before production use.
- **Systems.** Only ethylene has been run with the batched provider. Larger molecules,
  other active spaces, and charged or open-shell targets are untested.

### 2.3 Other providers
- **PySCF.** Torch-compatible at the boundary, but `evaluate_batch` loops over requests.
  Batching would need PySCF-side vectorization and has low priority.
- **MLIP providers.** These are the natural next batched backend: they are already batched,
  and the same request/result contract applies.

## 3. Numerics and dynamics

- **Analytic models.** The exact Berry/cone models (`BerryExactHamiltonian`) and the analysis
  code still use numpy/scipy on the host. This is by design for now; port them only if they
  become a bottleneck or need the GPU.
- **Lagrangian phases.** `tbf_phase lagrangian` is the default and gives about 70× fewer
  quantum substeps. It is validated against frozen phases on the test systems; long
  production runs with many spawns are not yet a test case.
- **Per-TBF substepping.** `nuclear_substepping tbf` refines only rejected TBFs. Centroids
  and the quantum step stay at the outer step. Behaviour with many simultaneous
  refinements (many TBFs in a coupling region) has only been exercised on small systems.
- **Old checkpoints.** Old checkpoints without the new keys restart with `frozen`/`global`.
  Continuing an old run with the new defaults requires setting them explicitly, and such a
  run will not reproduce its earlier continuation exactly.

## 4. Maintenance

- **CI.** There is none. A GitHub Actions job running `ruff check`, `ruff format --check`,
  and the CPU test suite would guard the branch. The CUDA test runs only on a GPU machine,
  and PySEQM/PySCF tests skip where those packages are missing.
- **`simulation.py`.** At about 2400 lines it holds the step loop, the spawn transactions,
  backpropagation, checkpointing, and the electronic-structure dispatch. Splitting it along
  those lines (driver, spawning transaction, I/O) would make further changes such as 1.3 or
  1.4 easier to review.
- **Lint scope.** `ruff` ignores `B905`. Adding `strict=True` to the zips where equal
  lengths are an invariant would turn silent truncation into an error.
