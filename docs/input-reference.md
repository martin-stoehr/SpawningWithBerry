# Input reference

Each nonempty line is `keyword value ...`; `#` begins a comment. Duplicate singleton
keywords and unknown keywords are errors. `provider_option` and `observable` may be
repeated. Paths are resolved relative to the input file.

Core controls are `provider`, `geometry`, `geometry_units`, `num_states`,
`initial_state`, `time_step`, `simulation_time`, `random_seed`, `initial_condition`,
`momenta`, `hessian`, `hessian_units`, `temperature`, `wigner_min_wavenumber`, and
`max_initial_bond_strain`. Times accept
an optional `au` or `fs` suffix.

`initial_condition wigner` samples the harmonic Wigner distribution at `temperature` (K) around
`geometry`, which must be a minimum of the ground state, from the Cartesian (not mass-weighted)
Hessian there. `hessian` supplies it in one of two ways:

- `hessian FILE`: a text matrix or a NumPy `.npy` file, rows and columns x1, y1, z1, x2, ... in the
  atom order of `geometry`. `hessian_units` is then required and never guessed: `hartree/bohr^2`,
  `ev/angstrom^2` (PySEQM's native units), or `kcal/mol/angstrom^2`.
- `hessian provider`: aims-berry asks the electronic-structure provider for the ground-state
  Hessian at `geometry` (providers that declare the `hessian` capability, e.g. `seqm`: PySEQM's
  autodiff second derivatives on the same surface as the dynamics). It stops if `geometry` is not
  stationary (max |gradient| above 1e-3 Eh/bohr) and writes the Hessian it used to
  `<run_directory>/initial_hessian.txt` (Eh/bohr^2), which `hessian FILE` can reuse. For a molecule, translations and rotations are projected out before the
Hessian is diagonalized, and only real modes above `wigner_min_wavenumber` (cm^-1, default 1) are
sampled; positions and momenta stay at the reference along every other mode. Raise it for molecules
with near-free torsions: a mode of a few cm^-1 at elevated temperature has a large amplitude, and its
linear Cartesian displacement stretches bonds (trans-azobenzene, OM3/CVX, 423 K: the 7.7 cm^-1 phenyl
torsion alone stretches C-H bonds by 32 % at one standard deviation; with `wigner_min_wavenumber 10`
the median largest bond strain falls from 0.29 to 0.15, that of zero-point and thermal C-H motion). (Without the projection, residual rigid-body curvature of a
numerical Hessian, a few cm^-1, was sampled as a vibration of huge amplitude: a linearized rotation of
order one radian stretches every bond.) A single particle in a model potential has no rigid-body motion
to remove, and all three coordinates are sampled. The sample is checked before any dynamics:
if a bond of the reference geometry changes by more than `max_initial_bond_strain` (relative, default
0.3; `none` disables the check), the run stops with an error naming the bond, its lengths and the
lowest sampled modes. The sampled modes, the excluded ones and the largest bond strain are recorded
as an `initial_condition` event (`events.jsonl`).
`time_step` is the ordinary nuclear step. `coupling_time_step` is used in an active
spawning region, and `minimum_nuclear_time_step` is the hard floor for transactional
energy-gate retries. `min_time_step` is separate: it controls coefficient-only
substeps and never causes an extra electronic-structure call.

Electronic controls are `electronic_method`, `scf_method`, `basis`, `charge`, `spin`,
`active_electrons`, `active_orbitals`, `state_weights`, `coupling_mode`, and repeated
`provider_option name value` records. `coupling_mode auto` selects certified
overlap/NPI transport when available, otherwise analytic NACs.

`quantum_integrator cayley` is the regularized metric-aware default;
`quantum_integrator rk45` retains the research ODE path.
The Cayley integrator gates the raw endpoint metric norm and stores it unchanged.
Accepted coefficients are never rescaled. The adaptive map takes the endpoint-metric
polar factor of the linear Cayley propagator, enforcing the TDSE's metric-unitary
structure for every coefficient vector rather than normalizing a particular state.
A material cumulative norm drift remains a hard failure.

Spawning controls are `spawn_strategy`, `spawn_momentum`, `spawn_threshold`,
`population_to_spawn`, `spawn_metric`, `spawn_overlap_max`, `spawn_cooldown`,
`max_trajectories`, and `max_energy_gap`. `spawn_metric` may be `projected`,
`nac_norm`, or `tdc`; the latter is the absolute provider-certified NPI
time-derivative coupling. `spawn_momentum isotropic` reproduces PySpawn's
direction-preserving energy-shell rescaling for overlap-only providers;
`spawn_momentum nac` is the normal analytic-NAC adjustment. `nac_gap_threshold`
suppresses requested NAC pairs above the configured energy gap.
Numerical/storage controls include `regularization_threshold`, `overlap_threshold`,
`pair_overlap_threshold`, `energy_tolerance`, `quantum_energy_policy`,
`classical_energy_tolerance`, `adaptive_classical_timestep`,
`output_every`, `write_readable`, `write_xyz`, `electronic_retries`,
`checkpoint_keep`, `run_directory`, and `device`. `write_readable` defaults to `true` and
maintains a live `run_directory/readable/` mirror of committed frames. It contains
coherent state populations, quantum/norm diagnostics, per-TBF absolute and classical
energies, complex coefficients, Cartesian positions and momenta, projected
couplings, gross per-TBF population partitions, gradient/NAC norms, TBF
identity/parentage, and event/spawn logs as CSV/DAT/JSON. The mirror appends during
ordinary propagation and is rebuilt after a
rollback or replay commit, so it never exposes provisional replay frames. Set
`write_readable false` only when the additional filesystem writes are unwanted.
Every tabular CSV has a matching space-delimited `.dat` file with a `#` header;
whitespace-containing text fields are quoted.
`electronic_device` (default: `device`) is where the electronic-structure provider
runs; with `device cpu` and `electronic_device cuda` the dynamics' small tensors stay on
the CPU and only requests and results cross to the GPU.
`device` selects where all dynamical tensors live: `cpu` (default), `cuda`, or
`cuda:N`. Everything is `float64`/`complex128` torch tensors on that device;
checkpoints and histories store host arrays only, so `aims-berry restart CHECKPOINT
--device cpu` (or `restart_from_checkpoint(..., device=...)`) resumes a run on a
different device. Cross-device continuations agree with an uninterrupted run to
floating-point roundoff, not bitwise.
`write_xyz true` writes one Angstrom XYZ file per TBF under
`run_directory/geometries/step-<frame>/` whenever a committed HDF5 frame is
written; its cadence therefore follows `output_every`. Replay-staged frames are
not exported.
`tbf_phase` sets the phase gamma of each frozen Gaussian
`g = prod (2a/pi)^(1/4) exp(-a(x-R)^2 + ip(x-R) + i gamma/ndof)`. `frozen` keeps gamma
fixed, so each TBF's kinetic and potential energy stays in the diagonal
of `H - i tau`; after spawning the TBFs then rotate against each other at rates set by
their energy differences, and the coefficient propagator needs many substeps.
`lagrangian` (default) integrates `gamma_dot = sum p^2/2m - E_state - sum a/2m`
(trapezoidal, along every velocity-Verlet step and substep). This cancels the diagonal
of `H - i tau` exactly at every endpoint; amplitudes then change only through
couplings, and the coefficient propagator needs one to two orders of magnitude fewer
substeps (ethylene with spawning: 115266 -> 1670 Cayley substeps over 1000 au). The
couplings between TBFs then carry the rotating factors `exp(i(gamma_j - gamma_i))`;
the Cayley integrator interpolates the endpoint matrices without these factors and
restores them at every substep from a cubic Hermite `gamma(t)`, and removes
`Re<H - i tau>` rather than `<H>` as the global energy reference. Both choices represent
the same wavefunction and give the same results to the coefficient tolerance
(ethylene and PySpawn-cone populations agree to 2e-6). Spawned children inherit their
parent's phase. Checkpoints written before `tbf_phase` and `nuclear_substepping`
existed restart with their original behaviour (`frozen`, `global`). The `rk45`
integrator forms its constant midpoint generator the same phase-aware way.
`nuclear_substepping` chooses how a rejected velocity-Verlet step is refined.
`global` restores the whole outer step and retries every TBF and the
quantum step at half the nuclear step, as described below. `tbf` (default) keeps the
outer step: every TBF that fails a refinable electronic continuity check or the
classical-energy gate halves only its own substep (down to
`minimum_nuclear_time_step`) and retries from its last accepted point, while all
TBFs still short of the outer endpoint are evaluated together in one batched
electronic call per pass. Centroids, coupling-region entry, and the quantum step
remain synchronized at the outer step (their failures still refine globally). Each
per-TBF refinement is logged as a `tbf_step_refinement` event. Without failures both
modes give identical results.
`classical_energy_tolerance` optionally imposes a per-TBF energy-drift gate; when
omitted it inherits `energy_tolerance`. With the default
`adaptive_classical_timestep true` and `classical_energy_policy error`, a rejected
velocity-Verlet interval is restored transactionally and retried at half the nuclear
step until it passes or reaches `minimum_nuclear_time_step`. If no explicit floor is
given, the fallback is `time_step / 32`. At the floor the run stops with the original
diagnostic; tolerances are never loosened. `classical_energy_policy record` records
and continues without timestep refinement, while `adaptive_classical_timestep false`
restores immediate fail-fast behavior. Local energy/gradient work consistency,
electronic continuity, and coupling-region entry also drive transactional
nuclear-step refinement. `classical_energy_numerical_margin` is an explicit
comparison-only allowance for electronic convergence noise; it never changes or
recenters the recorded raw energy. TBF pairs whose analytic nuclear overlap is below
`pair_overlap_threshold` receive exactly zero off-diagonal matrix elements and do
not issue a centroid electronic-structure request.

Every committed frame stores the provider-returned absolute energy of every
electronic state for every TBF, together with the active-state potential energy,
nuclear kinetic energy, classical total, birth/reference total, classical drift,
absolute quantum energy, quantum reference, and quantum drift. `aims-berry analyze`
exports the combined per-TBF traces as `absolute_energies-<label>.csv`; no scalar
propagation energy shift is applied to these recorded values.

`energy_tolerance` marks quantum-energy excursions for diagnostics.
`quantum_energy_policy record` (the default) preserves the raw TDSE solution and
records threshold crossings; `error` makes the same threshold a hard stop.  This
policy never rescales amplitudes. Metric norm and population-sum errors remain hard
failures regardless of the energy policy.

Providers may honor selective derivative requests. `gradient_states` and
`nac_pairs` are carried by the Python `ElectronicStructureRequest`, not by input
keywords: the driver asks for one active-state gradient at each TBF, no derivative
at same-state centroids, and at most the relevant state pair at an interstate
centroid. Legacy providers that return all derivatives remain valid.

Observable records are zero-based:

```text
observable bond cc_distance 0 1
observable angle hch_angle 2 0 3
observable dihedral torsion 2 0 1 4
```

Coordinates are converted to bohr at input. Energies, gradients, momenta, masses,
NACs, propagation times, and all provider requests/results are in atomic units.
`gaussian_widths` and `nuclear_masses` accept either one value per atom or three
Cartesian values per atom; explicit masses are principally useful for analytic
models and exact cross-engine fixtures.

## Ensembles of initial conditions

`ensemble_seeds` turns an input into an ensemble: one independent AIMS simulation per
seed (each its own Wigner sample, `random_seed`), written to `run_directory/seed-<seed>`.
Seeds are `FIRST:STOP` (STOP exclusive), comma-separated values, or both
(`ensemble_seeds 87062:87074` or `ensemble_seeds 1,4,9`).

- **How members run.** `ensemble_transport` chooses how members share the
  electronic-structure provider:
  - `serial` runs them one after another.
  - `auto` (default) selects `processes` when the electronic structure runs on a GPU
    (`electronic_device`, or `device` if that is unset) and `threads` otherwise.
  - `threads` runs every member in its own thread. One dispatcher sends all
    pending requests to the provider as one batch once every running member waits for
    electronic structure, or after `ensemble_max_wait` seconds (default 1.0).
  - `processes` runs the members as threads inside `ensemble_cpu_workers` worker
    processes on the CPU. The provider runs in the main process on `electronic_device`
    (set `device cpu` and `electronic_device cuda`); only the main process initializes
    CUDA. Members' Python work then runs in parallel across workers.
- **Resource limits** for `processes`:
  - `ensemble_member_threads` limits torch/BLAS threads per worker, and
    `ensemble_server_threads` those of the provider process (both default 1).
  - The run uses `ensemble_cpu_workers + 1` processes and about
    `ensemble_cpu_workers * ensemble_member_threads + ensemble_server_threads` compute
    threads, however many members it has.
  - The default worker count fills the CPUs this process may use (`SLURM_CPUS_PER_TASK`,
    otherwise the affinity mask), capped at 16. Request more workers explicitly.
  - Explicit values that oversubscribe these CPUs are used but warned about.
- **What stays the same.** Each member's trajectory, checkpoints, and output are the same
  as for a solo run; failures stay per member.

```bash
aims-berry run aims.in                                  # runs the ensemble of the input
aims-berry ensemble aims.in --seeds 87062:87070 --transport serial --max-wait 2
aims-berry ensemble aims.in --restart                   # resume every member's checkpoint
aims-berry ensemble aims.in --transport processes --cpu-workers 8 --member-threads 1 --server-threads 4
```

```python
from aims_berry import load_config, run_ensemble

result = run_ensemble("aims.in")                 # or run_ensemble(load_config("aims.in"))
print(result.failed, result.requests_per_call)
```

`run_ensemble` also takes a list of plain configs (`aims_berry.ensemble.member_configs`)
and an explicit `provider` shared by all members.
