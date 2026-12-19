# Input reference

An input is a YAML file (`*.yaml`, `*.yml`) with one section per component of a simulation:

| Section | What it configures |
| --- | --- |
| `system` | the molecule: geometry, charge, spin, masses |
| `initial_conditions` | the initial state, positions and momenta (Wigner sampling, a momenta file) |
| `electronic` | the electronic-structure provider, as if run standalone |
| `continuity` | the driver's checks of each basis function's consecutive electronic structures |
| `dynamics` | nuclear and amplitude propagation |
| `spawning` | when and how new basis functions are spawned |
| `energy` | energy and norm conservation gates |
| `ensemble` | several initial conditions in one run |
| `output` | run directory, history, readable mirror, observables |

```yaml
system:
  geometry: ethylene.xyz        # Angstrom unless units: bohr

initial_conditions:
  method: wigner
  state: 1
  seed: 87062
  hessian: provider

electronic:
  provider: seqm
  states: 3
  seqm:                         # the provider's own settings (PySEQM's seqm_parameters)
    method: OM3
    cvx_ci: {enable: true, n_proj: 2}

continuity:
  energy_gradient_tolerance: 1.0e-4

dynamics:
  time_step: 20 au
  simulation_time: 250 fs

output:
  run_directory: run
```

Every field has a default except `system.geometry` and `electronic.provider`; unknown sections
and fields are errors that name them. Paths are relative to the input file. Times are numbers
in atomic units or strings with a unit, `"20 au"` or `"0.5 fs"`. Scalars follow YAML 1.2: `1e-10`
is a number, only `true`/`false` are booleans (`yes`, `no`, `on`, `off` are strings), and a
leading zero does not make an integer octal. `.inf` is infinity.

`aims-berry validate INPUT` checks an input and the files it names; `aims-berry single-point
INPUT` evaluates its `electronic` section alone at `system.geometry` (or `--geometry FILE`), with
the provider built as for the dynamics; `aims-berry convert INPUT` writes an input of the former
keyword format (see the end of this page) as YAML. In Python, `load_config(path)` reads either
format, and `SimulationConfig.with_changes(dynamics={"time_step": 5.0})` returns a modified copy
(values as the dataclasses hold them: times in au, paths as `Path`).

Coordinates are converted to bohr at input. Energies, gradients, momenta, masses, NACs,
propagation times, and all provider requests and results are in atomic units.

## `system`

| Field | Default | Meaning |
| --- | --- | --- |
| `geometry` | required | XYZ file; at the minimum of the ground state for Wigner sampling |
| `units` | `angstrom` | `angstrom` or `bohr`, of `geometry` (and of `single-point --geometry`) |
| `charge` | `0` | molecular charge |
| `spin` | `0` | 2S |
| `masses` | element masses | one value per atom or three Cartesian values per atom (au) |

Explicit masses are principally useful for analytic models and exact cross-engine fixtures.

## `initial_conditions`

| Field | Default | Meaning |
| --- | --- | --- |
| `method` | `file` | `wigner`, or `file`/`direct`: positions from `geometry`, momenta from `momenta` (zero without) |
| `state` | `0` | zero-based initial electronic state |
| `seed` | `0` | random seed (the Wigner sample) |
| `momenta` | none | momenta file (au), without Wigner sampling |
| `hessian` | none | Hessian file or `provider`, with `method: wigner` |
| `hessian_units` | none | `hartree/bohr^2`, `ev/angstrom^2` or `kcal/mol/angstrom^2`; required with a file |
| `temperature` | `0` | K |
| `min_wavenumber` | `1` | cm^-1; softer modes are not sampled |
| `max_bond_strain` | `0.3` | relative bond-length change that stops the run; `null` disables the check |

`method: wigner` samples the harmonic Wigner distribution at `temperature` around `geometry`, which
must be a minimum of the ground state, from the Cartesian (not mass-weighted) Hessian there.
`hessian` supplies it in one of two ways:

- `hessian: FILE`: a text matrix or a NumPy `.npy` file, rows and columns x1, y1, z1, x2, ... in
  the atom order of `geometry`. `hessian_units` is then required and never guessed:
  `hartree/bohr^2`, `ev/angstrom^2` (PySEQM's native units), or `kcal/mol/angstrom^2`.
- `hessian: provider`: aims-berry asks the electronic-structure provider for the ground-state
  Hessian at `geometry` (providers that declare the `hessian` capability, e.g. `seqm`: PySEQM's
  autodiff second derivatives on the same surface as the dynamics). It stops if `geometry` is
  not stationary (max |gradient| above 1e-3 Eh/bohr) and writes the Hessian it used to
  `<run_directory>/initial_hessian.txt` (Eh/bohr^2), which `hessian: FILE` can reuse.

For a molecule, translations and rotations are projected out before the Hessian is
diagonalized, and only real modes above `min_wavenumber` are sampled; positions and momenta stay
at the reference along every other mode. Raise it for molecules with near-free torsions: a mode
of a few cm^-1 at elevated temperature has a large amplitude, and its linear Cartesian
displacement stretches bonds (trans-azobenzene, OM3/CVX, 423 K: the 7.7 cm^-1 phenyl torsion
alone stretches C-H bonds by 32 % at one standard deviation; with `min_wavenumber: 10` the median
largest bond strain falls from 0.29 to 0.15, that of zero-point and thermal C-H motion). (Without
the projection, residual rigid-body curvature of a numerical Hessian, a few cm^-1, was sampled as
a vibration of huge amplitude: a linearized rotation of order one radian stretches every bond.)
A single particle in a model potential has no rigid-body motion to remove, and all three
coordinates are sampled. The sample is checked before any dynamics: if a bond of the reference
geometry changes by more than `max_bond_strain`, the run stops with an error naming the bond, its
lengths and the lowest sampled modes. The sampled modes, the excluded ones and the largest bond
strain are recorded as an `initial_condition` event (`events.jsonl`). The normal modes are taken in a
basis fixed by the Hessian alone (signs, and the basis of a degenerate eigenspace), so a seed gives the
same sample on every machine; before this, the eigensolver's arbitrary signs made the sample of a seed
depend on the LAPACK build.

## `electronic`

| Field | Default | Meaning |
| --- | --- | --- |
| `provider` | required | `seqm`, `pyscf`, `berry_2d`, `custom`, ... |
| `states` | `1` | number of electronic states, the ground state included |
| `<provider>` | `{}` | the provider's own settings, under its name: `seqm:`, `pyscf:`, `custom:` |
| `interface` | `{}` | aims-berry's per-basis-function settings of the provider (seqm: tracking, warm starts) |
| `device` | `dynamics.device` | where the provider runs (`cpu`, `cuda`, `cuda:N`) |
| `workers` | `1` | processes evaluating a step's requests in parallel (providers without batching) |
| `memory_limit` | all device memory | GPU memory one batched engine call may use (seqm): `40 GB`, `37.5 GiB`, or a fraction such as `0.8` |

The section is what running the provider standalone would take: `aims-berry single-point` builds
the provider from it alone, and the provider's settings select its method as they would standalone
(seqm: the `casci` or `cvx_ci` block of PySEQM's parameters; pyscf: `method: sa_casscf`). For `seqm`
it gives exactly the energies and gradients of the same
PySEQM calculation run directly. The settings are the provider's native ones (for `seqm`,
PySEQM's `seqm_parameters`; for `pyscf`, `method`, `basis`, `scf_method`, `active_electrons`,
`active_orbitals`, `state_weights` and the options in `docs/providers.md`; for `custom`, `factory:
module:function`, a function of the configuration that returns the provider). With
`device: cuda` and `dynamics.device: cpu` the dynamics' small tensors stay on the CPU and only
requests and results cross to the GPU.

**Memory-bounded batches.** With `memory_limit`, the seqm provider splits a batch into
consecutive PySEQM calls that fit the limit. Results do not depend on the split, apart from
roundoff.
- **Estimate.** The provider records the peak GPU memory of every call, per molecule kind and
  request type (with or without gradients, couplings, warm starts). A call of `n_i` molecules
  that peaked at `peak_i` bounds a larger call by `peak_i * n / n_i`, and a smaller one by
  `peak_i`. The planner uses the tightest such bound, never an extrapolated fit. The first call
  of a kind is a probe of one molecule.
- **Budget.** Each call may use the smaller of `memory_limit` and the device memory free at that
  moment (other processes on the GPU count), with a safety factor of 1.25. Calls of a batch are
  balanced: 32 molecules at most 20 per call become 16 + 16.
- **Out of memory anyway.** The call is retried in halves, and that kind is capped at half the
  failed size. A single molecule that does not fit is an error.
- **Units.** Sizes take `B`, `kB`, `MB`, `GB`, `TB` (powers of 1000) or `KiB`, `MiB`, `GiB`, `TiB`
  (powers of 1024). A plain number is a fraction of the device memory and must lie in (0, 1].
- **Scope.** Only CUDA devices are bounded: torch cannot measure peak memory on the CPU, so there
  a batch stays one call. The ensemble summary prints the estimates.

Providers may honor selective derivative requests. `gradient_states` and `nac_pairs` are carried
by the Python `ElectronicStructureRequest`, not by the input: the driver asks for one
active-state gradient at each TBF, no derivative at same-state centroids, and at most the
relevant state pair at an interstate centroid. Providers that return all derivatives remain
valid.

## `continuity`

| Field | Default | Meaning |
| --- | --- | --- |
| `ci_root_overlap_min` | `0` | minimum overlap of each root with the same root of the previous step |
| `energy_gradient_tolerance` | `.inf` | Eh; the energy change against the trapezoidal gradient prediction |
| `policy` | `error` | `error` refines the nuclear step; `record` only logs |

The driver checks every result of a basis function (TBF or centroid pair) against that basis
function's previous step, whatever the provider: the overlaps of the energy-ordered roots with
the same roots of the previous step (reported by the provider), checks the provider reports
itself (PySCF: `active_space_overlap_min`), and the residual `E - E_prev - (g_prev + g) . dx / 2`
of each state with both gradients. A failed root or energy/gradient check refines the nuclear
step (see `dynamics.nuclear_substepping`); with `policy: record` every failure is an
`electronic_continuity_warning` event instead. A failed energy/gradient check names what the
provider saw change at that step: for CVX a change in the number of projected orbital-Hessian
vectors or in the lowest mode, with the remedy (`cvx_ci: {enable: true, n_proj: 2}`). A spawned child or a
new centroid pair starts from a relative's wavefunction, which is not its history: there is
nothing to compare with at its first step.

## `dynamics`

| Field | Default | Meaning |
| --- | --- | --- |
| `time_step` | `1 au` | ordinary nuclear step |
| `simulation_time` | `100 au` | end time |
| `coupling_time_step` | `time_step` | nuclear step in an active spawning region |
| `min_nuclear_time_step` | `time_step / 32` | floor of nuclear-step refinement |
| `min_coefficient_time_step` | `time_step / 4096` | floor of the coefficient-only substeps |
| `nuclear_substepping` | `tbf` | `tbf` or `global` refinement of a rejected step |
| `adaptive_classical_timestep` | `true` | refine on a failed classical-energy gate |
| `tbf_phase` | `lagrangian` | `lagrangian` or `frozen` Gaussian phases |
| `quantum_integrator` | `cayley` | `cayley` or `rk45` |
| `coupling_mode` | `auto` | `auto`, `npi` (certified overlaps) or `nac` |
| `nac_gap_threshold` | `.inf` | Eh; NAC pairs above this gap are not requested |
| `gaussian_widths` | element widths | one value per atom or three per atom |
| `electronic_retries` | `2` | retries of a retryable electronic failure |
| `device` | `cpu` | where the dynamical tensors live (`cpu`, `cuda`, `cuda:N`) |

`time_step` is the ordinary nuclear step. `coupling_time_step` is used in an active spawning
region, and `min_nuclear_time_step` is the hard floor for transactional energy-gate retries.
`min_coefficient_time_step` is separate: it controls coefficient-only substeps and never causes an extra
electronic-structure call. `coupling_mode: auto` selects certified overlap/NPI transport when
available, otherwise analytic NACs.

`quantum_integrator: cayley` is the regularized metric-aware default; `rk45` retains the
research ODE path. The Cayley integrator gates the raw endpoint metric norm and stores it
unchanged. Accepted coefficients are never rescaled. The adaptive map takes the endpoint-metric
polar factor of the linear Cayley propagator, enforcing the TDSE's metric-unitary structure for
every coefficient vector rather than normalizing a particular state. A material cumulative norm
drift remains a hard failure. A coefficient solve that has not converged at
`min_coefficient_time_step`, typically a sharp coupling peak near an intersection, rejects the
nuclear step, which is retried at half the length down to `min_nuclear_time_step`.

`tbf_phase` sets the phase gamma of each frozen Gaussian
`g = prod (2a/pi)^(1/4) exp(-a(x-R)^2 + ip(x-R) + i gamma/ndof)`. `frozen` keeps gamma fixed, so
each TBF's kinetic and potential energy stays in the diagonal of `H - i tau`; after spawning the
TBFs then rotate against each other at rates set by their energy differences, and the
coefficient propagator needs many substeps. `lagrangian` (default) integrates
`gamma_dot = sum p^2/2m - E_state - sum a/2m` (trapezoidal, along every velocity-Verlet step and
substep). This cancels the diagonal of `H - i tau` exactly at every endpoint; amplitudes then
change only through couplings, and the coefficient propagator needs one to two orders of
magnitude fewer substeps (ethylene with spawning: 115266 -> 1670 Cayley substeps over 1000 au).
The couplings between TBFs then carry the rotating factors `exp(i(gamma_j - gamma_i))`; the
Cayley integrator interpolates the endpoint matrices without these factors and restores them at
every substep from a cubic Hermite `gamma(t)`, and removes `Re<H - i tau>` rather than `<H>` as
the global energy reference. Both choices represent the same wavefunction and give the same
results to the coefficient tolerance (ethylene and PySpawn-cone populations agree to 2e-6).
Spawned children inherit their parent's phase. Checkpoints written before `tbf_phase` and
`nuclear_substepping` existed restart with their original behaviour (`frozen`, `global`). The
`rk45` integrator forms its constant midpoint generator the same phase-aware way.

`nuclear_substepping` chooses how a rejected velocity-Verlet step is refined. `global` restores
the whole outer step and retries every TBF and the quantum step at half the nuclear step. `tbf`
(default) keeps the outer step: every TBF that fails a refinable continuity check or the
classical-energy gate halves only its own substep (down to `min_nuclear_time_step`) and
retries from its last accepted point, while all TBFs still short of the outer endpoint are
evaluated together in one batched electronic call per pass. Centroids, coupling-region entry,
and the quantum step remain synchronized at the outer step (their failures still refine
globally). Each per-TBF refinement is logged as a `tbf_step_refinement` event. Without failures
both modes give identical results.

`device` selects where all dynamical tensors live. Everything is `float64`/`complex128` torch
tensors on that device; checkpoints and histories store host arrays only, so `aims-berry restart
CHECKPOINT --device cpu` (or `restart_from_checkpoint(..., device=...)`) resumes a run on a
different device. Cross-device continuations agree with an uninterrupted run to floating-point
roundoff, not bitwise.

## `spawning`

| Field | Default | Meaning |
| --- | --- | --- |
| `strategy` | `nac` | `nac` or `coupling_optimized` |
| `momentum` | `nac` | `nac` (analytic-NAC adjustment) or `isotropic` (PySpawn's energy-shell rescaling) |
| `metric` | `projected` | `projected`, `nac_norm`, or `tdc` |
| `threshold` | `0.01` | coupling metric that opens a spawning region |
| `population` | `0.001` | a parent's population contribution below which its spawning window closes |
| `overlap_max` | `0.8` | a child overlapping an existing TBF more is not spawned |
| `cooldown` | `0` | au between spawns of one parent |
| `max_trajectories` | `100` | basis size limit |
| `max_energy_gap` | `.inf` | Eh; no spawning across a larger gap |
| `pair_overlap_threshold` | `0` | TBF pairs below this nuclear overlap are uncoupled |
| `overlap_threshold` | `0.001` | overlap screening of matrix elements |
| `regularization_threshold` | `1e-8` | overlap-matrix regularization |

`metric: tdc` is the absolute provider-certified NPI time-derivative coupling, `projected` the
physical electronic mixing rate |d_IJ . v|. `momentum: isotropic` reproduces PySpawn's
direction-preserving energy-shell rescaling for overlap-only providers. TBF pairs whose analytic
nuclear overlap is below `pair_overlap_threshold` receive exactly zero off-diagonal matrix
elements and do not issue a centroid electronic-structure request.

## `energy`

| Field | Default | Meaning |
| --- | --- | --- |
| `tolerance` | `0.005` | Eh; quantum-energy drift gate |
| `quantum_policy` | `record` | `record` or `error` |
| `classical_policy` | `error` | `error` refines the nuclear step, `record` only logs |
| `classical_tolerance` | `tolerance` | Eh; per-TBF classical-energy drift gate |
| `classical_numerical_margin` | `0` | Eh; comparison-only allowance for electronic convergence noise |
| `norm_tolerance` | `1e-6` | metric norm gate per step |
| `cumulative_norm_tolerance` | `1e-8` | cumulative norm drift |

`tolerance` marks quantum-energy excursions for diagnostics. `quantum_policy: record` (the
default) preserves the raw TDSE solution and records threshold crossings; `error` makes the same
threshold a hard stop. This policy never rescales amplitudes. Metric norm and population-sum
errors remain hard failures regardless of the energy policy.

`classical_tolerance` imposes a per-TBF energy-drift gate. With
`dynamics.adaptive_classical_timestep: true` and `classical_policy: error`, a rejected
velocity-Verlet interval is restored transactionally and retried at half the nuclear step until
it passes or reaches `dynamics.min_nuclear_time_step`. At the floor the run stops with the
original diagnostic; tolerances are never loosened. `classical_policy: record` records and
continues without timestep refinement, while `adaptive_classical_timestep: false` restores
immediate fail-fast behavior. The continuity checks and coupling-region entry also drive
transactional nuclear-step refinement. After an accepted refined step the next step may be at
most twice as long, so the step grows back to the regular one by doubling. `classical_numerical_margin` never changes or recenters
the recorded raw energy.

Every committed frame stores the provider-returned absolute energy of every electronic state for
every TBF, together with the active-state potential energy, nuclear kinetic energy, classical
total, birth/reference total, classical drift, absolute quantum energy, quantum reference, and
quantum drift. `aims-berry analyze` exports the combined per-TBF traces as
`absolute_energies-<label>.csv`; no scalar propagation energy shift is applied to these recorded
values.

## `output`

| Field | Default | Meaning |
| --- | --- | --- |
| `run_directory` | `run` | where history, checkpoints and the readable mirror go |
| `every` | `1` | committed frames per history frame |
| `readable` | `true` | live `run_directory/readable/` mirror |
| `xyz` | `false` | one XYZ file per TBF and history frame |
| `checkpoint_keep` | `2` | checkpoints kept |
| `observables` | none | bonds, angles and dihedrals recorded every frame |

Observables are zero-based atom indices:

```yaml
output:
  observables:
  - {kind: bond, name: cc_distance, atoms: [0, 1]}
  - {kind: angle, name: hch_angle, atoms: [2, 0, 3]}
  - {kind: dihedral, name: torsion, atoms: [2, 0, 1, 4]}
```

`readable` maintains a live `run_directory/readable/` mirror of committed frames. It contains
coherent state populations, quantum/norm diagnostics, per-TBF absolute and classical energies,
complex coefficients, Cartesian positions and momenta, projected couplings, gross per-TBF
population partitions, gradient/NAC norms, TBF identity/parentage, and event/spawn logs as
CSV/DAT/JSON. The mirror appends during ordinary propagation and is rebuilt after a rollback or
replay commit, so it never exposes provisional replay frames. Set `readable: false` only when
the additional filesystem writes are unwanted. Every tabular CSV has a matching space-delimited
`.dat` file with a `#` header; whitespace-containing text fields are quoted.

`xyz: true` writes one Angstrom XYZ file per TBF under `run_directory/geometries/step-<frame>/`
whenever a committed HDF5 frame is written; its cadence therefore follows `every`. Replay-staged
frames are not exported.

## `ensemble`: several initial conditions

| Field | Default | Meaning |
| --- | --- | --- |
| `seeds` | none | `FIRST:STOP` (STOP exclusive), a list `[1, 4, 9]`, or both (`"1,4,10:12"`) |
| `transport` | `auto` | `auto`, `serial`, `threads`, or `processes` |
| `max_wait` | `1.0` | seconds a pending batch waits for members still busy |
| `cpu_workers` | CPUs, at most 16 | worker processes (`processes`) |
| `member_threads` | `1` | torch/BLAS threads per worker |
| `server_threads` | `1` | torch/BLAS threads of the provider process |

`seeds` turns an input into an ensemble: one independent AIMS simulation per seed (each its own
Wigner sample, `initial_conditions.seed`), written to `run_directory/seed-<seed>`.

- **How members run.** `transport` chooses how members share the electronic-structure provider:
  - `serial` runs them one after another.
  - `auto` (default) selects `processes` when the electronic structure runs on a GPU
    (`electronic.device`, or `dynamics.device` if that is unset) and `threads` otherwise.
  - `threads` runs every member in its own thread. One dispatcher sends all pending requests
    to the provider as one batch once every running member waits for electronic structure, or
    after `max_wait` seconds.
  - `processes` runs the members as threads inside `cpu_workers` worker processes on the CPU.
    The provider runs in the main process on `electronic.device` (set `dynamics.device: cpu`
    and `electronic.device: cuda`); only the main process initializes CUDA. Members' Python
    work then runs in parallel across workers.
- **Resource limits** for `processes`:
  - The run uses `cpu_workers + 1` processes and about
    `cpu_workers * member_threads + server_threads` compute threads, however many members it
    has.
  - The default worker count fills the CPUs this process may use (`SLURM_CPUS_PER_TASK`,
    otherwise the affinity mask), capped at 16. Request more workers explicitly.
  - Explicit values that oversubscribe these CPUs are used but warned about.
- **What stays the same.** Each member's trajectory, checkpoints, and output are the same as
  for a solo run; failures stay per member.

```bash
aims-berry run aims.yaml                                  # runs the ensemble of the input
aims-berry ensemble aims.yaml --seeds 87062:87070 --transport serial --max-wait 2
aims-berry ensemble aims.yaml --restart                   # continue every member (see Restarts)
aims-berry ensemble aims.yaml --transport processes --cpu-workers 8 --member-threads 1 --server-threads 4
```

```python
from aims_berry import load_config, run_ensemble

result = run_ensemble("aims.yaml")                 # or run_ensemble(load_config("aims.yaml"))
print(result.failed, result.requests_per_call)
```

`run_ensemble` also takes a list of plain configs (`aims_berry.ensemble.member_configs`) and an
explicit `provider` shared by all members.

## Restarts

Every run writes a checkpoint after each completed step (`run_directory/checkpoint`, the last
`output.checkpoint_keep` of them), so an interrupted run loses at most the step in progress. A
restart continues from the checkpoint exactly: the same trajectory as an uninterrupted run, on
any device (checkpoints hold host arrays only).

**What a restart reads.**
- **From the input** (`run --restart`, `ensemble --restart`, `run_ensemble(..., restart=True)`):
  the current input file. Raise `dynamics.simulation_time` to extend a run, or change how it runs
  (devices, `memory_limit`, the `ensemble` transport and resources).
- **From the checkpoint** (`aims-berry restart CHECKPOINT`, single runs): the configuration
  stored in the checkpoint, with optional `--simulation-time` and `--device`.
- **Physics settings** (time steps, thresholds, electronic structure) should stay as they were:
  changed, the continuation is valid but no longer the run an uninterrupted job would have made.
- **Without `--restart`** a run starts from its initial condition and overwrites its run
  directory.

### Single runs

```bash
aims-berry run aims.yaml --restart                 # continue from run_directory/checkpoint
aims-berry restart run/checkpoint --simulation-time 20000 --device cuda
```

```python
from aims_berry import load_config, run
from aims_berry.simulation import restart_from_checkpoint

result = run(load_config("aims.yaml"), restart=True)            # the input's settings
result = restart_from_checkpoint("run/checkpoint", device="cpu")  # the stored settings
```

### Ensembles

Each member records how its last run ended in `run_directory/seed-<seed>/status.json`:
`complete`, or `failed` with the error. A run that was interrupted (a killed job, a time limit,
Ctrl-C, a crashed worker process) records nothing new, so it counts as interrupted, not failed.

A restart continues every interrupted or finished member from its checkpoint (finished members
return at once unless `simulation_time` was raised). Members that failed, or have nothing to
continue, follow `--failed` (`failed=` in Python):

| Member | `keep` (default) | `resume` | `fresh` |
| --- | --- | --- | --- |
| interrupted or finished, with a checkpoint | continues | continues | continues |
| failed (`status.json`) | stays failed, not run | continues from its last checkpoint | starts over |
| no checkpoint (killed before its first one, or a seed new to the ensemble) | stays failed, not run | starts over | starts over |

- **`keep`** is a true continuation: a failed member is reported again with its stored error
  (`FailedMember`) and costs nothing. The exit status is 1 while any member is failed.
- **`resume`** is for failures that were not the member's own, such as a GPU or provider failure
  that reached every member, or after changing a setting that caused them (for example a
  tolerance).
- **`fresh`** starts the member from its initial condition (same seed, same Wigner sample). Its
  old run directory is kept as `seed-<seed>.failed-N`, not deleted. Use it also to add seeds to an
  existing ensemble.
- **Interrupted while checkpointing.** If a job is killed between moving the old checkpoint
  aside and moving the new one in, the restart continues from `checkpoint/previous` (with a
  warning).
- **The summary** marks each member `[resume]`, `[fresh]`, or `[failed]` and counts them.

From a YAML input:

```bash
aims-berry run aims.yaml --restart                        # same as: aims-berry ensemble aims.yaml --restart
aims-berry ensemble aims.yaml --restart --failed resume   # also continue the failed members
aims-berry ensemble aims.yaml --restart --failed fresh    # start failed members over
aims-berry ensemble aims.yaml --seeds 87062:87110 --restart --failed fresh   # add seeds
```

On a batch system with a time limit, the first job starts the ensemble and every resubmission
continues it; members that failed stay failed until you decide otherwise:

```bash
aims-berry ensemble aims.yaml             # first job
aims-berry ensemble aims.yaml --restart   # each resubmission after the time limit
```

From a script (the ensemble runner):

```python
from aims_berry import load_config, run_ensemble
from aims_berry.ensemble import member_configs, plan_restart

result = run_ensemble("aims.yaml", restart=True)                  # failed members stay failed
result = run_ensemble("aims.yaml", restart=True, failed="resume")
print(result.restart_plan, result.failed)                         # ('resume', 'failed', ...), [1]

# explicit member configs and provider (as in examples/ethylene_seqm/pyseqm_run_ensemble.py)
base = load_config("aims.yaml").with_changes(dynamics={"simulation_time": 20000.0})
configs = member_configs(base, seeds=range(87062, 87094))
print(plan_restart(configs, failed="keep"))                       # what a restart would do
result = run_ensemble(configs, provider, restart=True, failed="fresh")
```

`run_ensemble` builds the provider from the input unless one is given; a restart may switch the
transport, the number of workers, or the devices.

## The keyword format

Inputs with another suffix are read in the former keyword format: each nonempty line is
`keyword value ...`, `#` begins a comment, `provider_option NAME VALUE` sets a provider setting
and `observable KIND NAME ATOM...` an observable. `aims-berry convert aims.in` writes the same
configuration as `aims.yaml` (only the fields that differ from their defaults; `--defaults`
writes all, `-o -` prints). The keywords map to fields as follows; times keep their `au`/`fs`
suffix.

| Keyword | Field |
| --- | --- |
| `geometry`, `geometry_units`, `charge`, `spin`, `nuclear_masses` | `system.geometry`, `.units`, `.charge`, `.spin`, `.masses` |
| `initial_condition`, `initial_state`, `random_seed`, `momenta` | `initial_conditions.method`, `.state`, `.seed`, `.momenta` |
| `hessian`, `hessian_units`, `temperature` | `initial_conditions.hessian`, `.hessian_units`, `.temperature` |
| `wigner_min_wavenumber`, `max_initial_bond_strain` | `initial_conditions.min_wavenumber`, `.max_bond_strain` |
| `provider`, `num_states`, `electronic_device` | `electronic.provider`, `.states`, `.device` |
| `electronic_method` | seqm: the `casci` or `cvx_ci` block; pyscf: `electronic.pyscf.method` (`sa_casscf`); others: ignored |
| `provider_option electronic_workers N` | `electronic.workers` |
| `provider_option NAME VALUE` | `electronic.<provider>.NAME` (seqm: see below) |
| `scf_method`, `basis`, `active_electrons`, `active_orbitals`, `state_weights` | `electronic.pyscf.*` |
| `provider_option ci_root_overlap_min`, `energy_gradient_consistency_tolerance`, `continuity_policy` | `continuity.ci_root_overlap_min`, `.energy_gradient_tolerance`, `.policy` |
| `time_step`, `simulation_time`, `coupling_time_step` | `dynamics.*` (same names) |
| `min_time_step`, `minimum_nuclear_time_step` | `dynamics.min_coefficient_time_step`, `.min_nuclear_time_step` |
| `adaptive_classical_timestep`, `nuclear_substepping`, `tbf_phase`, `quantum_integrator` | `dynamics.*` (same names) |
| `coupling_mode`, `nac_gap_threshold`, `gaussian_widths`, `electronic_retries`, `device` | `dynamics.*` (same names) |
| `spawn_strategy`, `spawn_momentum`, `spawn_metric`, `spawn_threshold`, `population_to_spawn` | `spawning.strategy`, `.momentum`, `.metric`, `.threshold`, `.population` |
| `spawn_overlap_max`, `spawn_cooldown`, `max_trajectories`, `max_energy_gap` | `spawning.overlap_max`, `.cooldown`, `.max_trajectories`, `.max_energy_gap` |
| `pair_overlap_threshold`, `overlap_threshold`, `regularization_threshold` | `spawning.*` (same names) |
| `energy_tolerance`, `quantum_energy_policy`, `classical_energy_policy` | `energy.tolerance`, `.quantum_policy`, `.classical_policy` |
| `classical_energy_tolerance`, `classical_energy_numerical_margin` | `energy.classical_tolerance`, `.classical_numerical_margin` |
| `norm_tolerance`, `cumulative_norm_tolerance` | `energy.*` (same names) |
| `ensemble_seeds`, `ensemble_transport`, `ensemble_max_wait` | `ensemble.seeds`, `.transport`, `.max_wait` |
| `ensemble_cpu_workers`, `ensemble_member_threads`, `ensemble_server_threads` | `ensemble.cpu_workers`, `.member_threads`, `.server_threads` |
| `run_directory`, `output_every`, `write_readable`, `write_xyz`, `checkpoint_keep` | `output.run_directory`, `.every`, `.readable`, `.xyz`, `.checkpoint_keep` |
| `observable KIND NAME ATOM...` | `output.observables` |

The seqm provider options become PySEQM's own parameters: `method`, `scf_eps`, `scf_converger`
(`0 0.2` becomes `[0, 0.2]`) and `scf_backward` as they are; `active_mo_indices` and `mult_target`
in `casci`; `cvx_<key>` as `cvx_ci[<key>]`; `fomo_kT KT` (and `fomo_smearing`) as
`occ_mode: 2, occ_kT: KT` (`smearing`). The aims-berry options (`state_tracking`, `warm_start`,
`warm_start_density`, `active_space_*`) go to `electronic.interface`.
