# Electronic-structure providers

Providers implement `ElectronicStructureProvider.evaluate(request)` and declare a
`ProviderCapabilities` object. Requests contain atoms, atomic numbers, geometry,
requested state indices/properties, the active state, time, and an optional previous
wavefunction state. Results contain state energies and may contain gradients, complex
NACs, state overlaps, dipoles, charges, a restart/guess handle, and metadata.

All arrays are validated before dynamics: energies `(nstate,)`, gradients
`(nstate,natom,3)`, NACs `(nstate,nstate,natom,3)`, and overlaps `(nstate,nstate)`.
Values must be finite and NACs must be anti-Hermitian in their state indices.

Request geometries and atomic numbers are torch tensors (`float64`, `int64`) on the
simulation device. Results may hold NumPy arrays or tensors; `validate(request)`
converts them to `float64`/`complex128` tensors on the request's device. NumPy-native
backends (PySCF, the analytic models) call `request.numpy()` for a host view and
convert only at that boundary; torch-native backends (e.g. seqm) should work on the
tensors directly so that data never leaves the GPU.

For a home-built calculator, wrap one callable without modifying the driver:

```python
from aims_berry import CallableProvider, ProviderCapabilities

provider = CallableProvider(
    calculator,
    capabilities=ProviderCapabilities(energies=True, gradients=True, nacs=True),
)
result = run(config, provider=provider)
```

`dump_state(directory)` and `load_state(directory, metadata)` let sophisticated
providers persist orbital/CI guesses or external checkpoint artifacts atomically with
the simulation. Subclassing `BaseProvider` supplies no-op implementations.

## PySCF (`provider: pyscf`)

The settings (`electronic.pyscf`) are `method` (`sa_casscf`, the default and for now the only
one), `basis`, `scf_method` (`rhf`, `rohf`),
`active_electrons`, `active_orbitals`, `state_weights` (one per state, summing to one; equal
by default) and the options below; `system.charge` and `system.spin` give the molecule.

```yaml
electronic:
  provider: pyscf
  states: 3
  pyscf: {method: sa_casscf, basis: 6-31g*, scf_method: rhf, active_electrons: 2, active_orbitals: 2}
```

For large PySCF exploratory calculations, `density_fit: true` enables PySCF density fitting;
`density_fit_auxbasis: NAME` optionally selects the auxiliary basis. It is opt-in because it
changes the electronic approximation.

SA-CASSCF roots are spin-purified by default to the multiplicity implied by `spin`.
The result metadata records every root's measured `spin_squares`. Advanced workflows
may set `spin_square`, `spin_penalty`, or disable the constraint with `fix_spin: false`.

PySCF adiabatic roots always remain in energy order. Phase/root continuity is
measured with the many-electron determinant overlap transformed by the old/new
active-orbital overlap; raw CI coefficient dot products are not valid across
active-active orbital rotations. Before checkpointing, the provider applies the
unitary polar/Procrustes rotation that maximally aligns the new active orbitals to
the previous active orbitals and contragrediently transforms every CAS CI vector.
It then phase-aligns each energy-ordered many-electron root. This persistent gauge
transport changes only the wavefunction representation, not the physical CASSCF
state. The overlaps of the energy-ordered roots with the same roots of the previous step are
reported as `ci_root_diagonal_overlaps`, which the driver checks against
`continuity.ci_root_overlap_min`; `active_space_overlap_min` (a PySCF setting) is the minimum
singular value of the old/new active-orbital overlap, a check the provider reports to the
driver's `continuity.policy`. Metadata contains `tracking_overlap` (physical orbital-aware overlap),
`active_orbital_rotation`, `aligned_active_overlap`, and both the pre-alignment
`ci_coefficient_overlap` and post-alignment `aligned_ci_coefficient_overlap`.
The Hungarian `root_assignment_suggestion` is diagnostic and never permutes
nondegenerate adiabatic energies.

The driver additionally maintains a pair-local gauge for every active interstate
centroid. Successive complex NAC vectors are parallel-transported by their global
phase before Hamiltonian assembly, so arbitrary provider signs or worker scheduling
cannot change population transfer. These aligned NAC references are checkpointed
with the corresponding centroid wavefunction histories. A gap-screened NAC remains
unavailable and is not added to the phase history.

## PySEQM (`provider: seqm`): batched semiempirical CASCI and CVX

`provider: seqm` uses [PySEQM](https://github.com/lanl/PYSEQM) on `electronic.device`
(default `dynamics.device`). It implements `evaluate_batch`, so all TBF (or centroid) requests
of one step are a single batched PySEQM calculation.

The settings (`electronic.seqm`) are PySEQM's `seqm_parameters`, as for a standalone PySEQM
run; `aims-berry single-point` gives exactly the energies and gradients of that run. The
excited-state block selects the method: `casci` (default) or `cvx_ci`, whose options
PySEQM validates (e.g. `cvx_ci: {enable: true, n_proj: 2}`). As in PySEQM, a block is used
unless it has `enable: false`; the examples state `enable: true`. The provider adds what depends
on the molecule (`elements`) and on the setup (`n_states` from `electronic.states`, which counts the ground
state), and these defaults:

| Parameter | Default | Meaning |
| --- | --- | --- |
| `method` | `OM3` | semiempirical Hamiltonian |
| `scf_eps` | `1e-10` | SCF convergence |
| `scf_converger` | `[0, 0.2]` | PySEQM converger; `[0, ALPHA]` is damped mixing, `[4, {}]` the accelerated one |
| `casci.active_mo_indices` | `homo:lumo` | CASCI active orbitals: `homo-x:lumo+y` window or explicit zero-based MO indices |
| `casci.mult_target` | `1` | CASCI target multiplicity; other roots are rejected |
| `scf_backward` | `1` (CASCI) | PySEQM's SCF backward mode |
| `cvx_ci.gradients` | `analytic` | CVX gradients |
| `smearing` | `erfc` (with `occ_mode: 2`) | FOMO occupations: `occ_mode: 2`, `occ_kT` in eV |

`electronic.interface` holds aims-berry's per-basis-function settings of the provider:

| Setting | Default | Meaning |
| --- | --- | --- |
| `state_tracking` | `true` (not with FOMO) | per-TBF PySEQM state references (active-space matching) |
| `warm_start` | `true` for CVX | start each CVX reference from the TBF's previous step |
| `warm_start_density` | `false` | seed each SCF with the TBF's previous density |
| `active_space_selection` | `none` | active space of a basis function without history: `none` = `active_mo_indices`, `pi` = selected by pi character at its geometry |
| `active_space_pi_atoms` | `auto` | zero-based input atoms carrying the pi system; `auto` = heavy atoms with three bonded neighbours |
| `active_space_pi_ranking` | `weight` | `weight`: strongest pi character (complete pi spaces); `frontier`: pi MOs nearest the Fermi level |
| `active_space_pi_min_weight` | `0.5` | pi-weight threshold of the `frontier` ranking |
| `active_space_rotation` | `none` | `avas`: active orbitals are the block rotation best matching the tracked space (differentiable), not canonical MOs |
| `active_space_target` | `tracked` | what `avas` matches: the previous step's space, or `pi_axes`, the local p_pi axes of `active_space_pi_atoms` at each geometry (only the roots are tracked) |
| `active_space_window` | none | soft energy window of `avas`, eV (PySEQM's `avas_energy_width`) |

```yaml
electronic:
  provider: seqm
  states: 3
  interface: {warm_start_density: false}
  seqm:
    method: OM3
    cvx_ci: {enable: true, n_proj: 2}
```

The continuity checks (`continuity` section) are the driver's; the provider reports the root
overlaps with the previous step and, as events, what makes its surfaces jump.

The seqm provider also supplies the ground-state Hessian (`ElectronicProperties.HESSIAN`,
used by `hessian: provider` for Wigner initial conditions): PySEQM's autodiff second
derivatives, including the orbital response (CVX switches to its implicit `autograd`
states). For a tracked CASCI the active space of a regular evaluation at that geometry is
pinned (`seqm_parameters(around=...)`, with AVAS if configured), so the Hessian belongs to
the dynamics' surface. Hessians are cached per geometry, so ensemble members starting from
the same reference share one calculation.

PySEQM keeps cross-call state for a fixed batch; aims-berry instead stores each TBF's (and centroid's) detached PySEQM
wavefunction, state reference, and optional density in its `WavefunctionState`, so
batches may change composition freely and checkpoints restore continuity on any
device. Root phases follow the previous step of the same TBF, exactly as for PySCF.

The defaults favour continuous surfaces over SCF speed: for twisted ethylene the
accelerated converger and density warm starts were both observed to settle on a
higher, metastable RHF branch that later disappears, which appears as a
simultaneous jump of all state energies and an energy/gradient continuity failure.
See `examples/ethylene_seqm`.

CVX-HF depends on its starting orbitals `C0` (the eigenvectors of the guess Fock
matrix): the reference is optimized and projected in C0's frame. Where the guess
Fock HOMO and LUMO are nearly degenerate, C0 rotates rapidly under small
distortions and the CVX energy follows. Near 90 deg twisted ethylene, a 0.02 A
pyramidalization changes E0 by -0.04 eV at a gap of 0.12 eV and by -0.73 eV at
0.006 eV, against about -0.01 eV from the geometry itself; at exactly 90 deg C0 is not
unique, and the energy is 0.76 eV below the 89.99 deg value. PySEQM warns when the gap is
below `cvx_ci["c0_gap_warning"]` (0.2 eV) and reports it per molecule in
`exc_data["initial_orbital_gap"]`. A warm start does not help: it rotates C0 within
its occupied and virtual blocks onto the previous C0, but cannot change the space C0 spans.

CVX projects the lowest orbital-Hessian roots (one, or two while their gap is below
`cvx_ci["gap_threshold"]`). Every result records how its reference was found in
`metadata["cvx"]`: warm start, iterations, projected vectors, the projected and lowest Hessian
eigenvalues, whether the lowest are projected, and whether PySEQM had to re-select them. A
basis function's surfaces jump where these change between its steps; the provider reports
both kinds with an event, and a failed energy/gradient check on such a step names the cause and
the remedy (`cvx_ci: {enable: true, n_proj: 2}`):

* `seqm_cvx_projection_change`: the number of projected vectors changed (1 -> 2 or back);
* `seqm_cvx_lowest_root_change`: the roots followed from the previous step were not the lowest at
  convergence, and PySEQM re-selected the lowest (`cvx_ci["warm_root_check"]`, default `warn`).

Cold starts (no history) follow the roots of C0 by overlap for `cvx_ci["cold_overlap_iterations"]`
(4) iterations and take the lowest from then on: the roots of C0 bear no relation to those at
the solution.

CVX runs no SCF (C0 comes from the guess Fock matrix), so a convergence failure names what failed:
the CVX-HF reference (projected orbital optimization) and/or which CVX states (final
diagonalization), together with the guess-Fock HOMO-LUMO gap and whether it is below
`c0_gap_warning`.

### Active spaces that move with the geometry

With `state_tracking` each TBF and centroid carries its own PySEQM state reference,
so its active orbitals are re-selected by maximum overlap with its previous step.
Only basis functions *without* a history need an explicit choice. The driver passes
those a `seed` (see `ElectronicStructureRequest`): a spawned child gets its parent's
wavefunction and a new centroid pair one of its TBFs', and the provider starts them
on that relative's tracked active space and state labels, and from its warm start
(`warm_start`, on by default for CVX: the reference rotation `kappa`, the followed
Hessian modes `r`, and `C0`). A seed is not a history: the continuity checks (root
overlaps, energy/gradient consistency) do not compare against it.

That leaves the initial TBFs. A static index list describes the intended orbitals
only at the geometry it was determined at, which breaks whenever the active space is
not a contiguous frontier block (pi orbitals interleaved with sigma orbitals, as in
polyenes and protonated Schiff bases). `active_space_selection: pi` chooses the space
at the TBF's own geometry instead: one extra SCF (same reference as the CASCI call)
gives the canonical MOs, each pi atom gets a local p_perp axis (the normal of its
three neighbours' plane, well defined however the molecule twists; with two neighbours,
e.g. while a hot C-H bond is stretched, the plane through the atom and them), and the
`n_occ`/`n_virt` MOs of largest pi population are selected, with `n_occ`/`n_virt`
taken from `active_mo_indices` (e.g. `homo-2:lumo+2` for a [6,6] space). With
`active_space_rotation: avas` the seed is instead the `n_occ`/`n_virt` rotations of
largest pi population within the occupied and the virtual block (AVAS proper:
eigenvectors of the projector onto the p_perp AOs). Away from planarity sigma/pi
mixing spreads the pi character over many canonical MOs: for a 300 K Wigner sample
of PSB3 the best six canonical MOs carry 4.55 of the 6 pi populations, the AVAS
orbitals 5.97. The choice
is logged as a `seqm_active_space` event (`run/readable/events.jsonl`) with the
selected indices and their pi weights; every inherited space is logged the same way
with `source seed`. Selection needs `state_tracking`, hence an RHF reference (it is
not available with FOMO occupations), and the s,p orbital layout (no d shells).

A CASCI energy is not invariant to rotations between active and inactive orbitals.
With canonical MOs as the active orbitals, any near-degeneracy across that boundary
therefore makes the surface stiff and spiky: the canonical pair rotates rapidly
with the geometry and the energy follows. For planar PSB3 the highest pi* of the
[6,6] space lies 0.02 eV from a sigma*, and an out-of-plane wag gives a CASCI S0
curvature of 25.8 Eh/bohr^2 against 0.05 for RHF (S0 "frequencies" up to
22000 cm^-1). `active_space_rotation: avas` takes the active orbitals instead from
the rotation of the occupied and of the virtual block that best reproduces the
tracked reference space (PySEQM's AVAS-like matching, `avas_response`: the forces
include the motion of the active/inactive boundary). The surface then follows the
reference smoothly (curvature 0.05 Eh/bohr^2, frequencies as RHF). Gradients and
NACs agree with finite differences, and because the rotation never mixes occupied
and virtual orbitals, the reference determinant and electron counts are untouched.
The reference is renewed every step and carried to the current geometry before it
is matched: PySEQM rotates each atom's p shell with that atom's bonds, so the surface
is invariant under rigid motion and follows a torsion atom by atom. (Matched in the
laboratory axes instead, as before PySEQM had this transport, the space kept the old p
directions by mixing in sigma orbitals: PSB3 turned by 90 deg gained 10 eV on S1, and
twisting trajectories were held planar. The provider refuses AVAS with such a PySEQM.)

Two limits of this tracked AVAS showed in twisting PSB3. AVAS takes the most pi-like
rotation of the *whole* occupied and virtual blocks, which at twisted geometries pulls in
orbitals far from the Fermi level: the S1/S0 intersection of OM3/CASCI(6,6) (0.01 eV with
the top-6 canonical pi MOs) lay at 0.96 eV. And the tracked space drifts away from the one
selected afresh at the same geometry, then snaps back, which shows as energy jumps.
`active_space_window` weights each canonical orbital's overlap by
`exp(-((e - e_F)/w)^2 / 2)` before the rotation; near-degenerate orbitals get nearly equal
weights, so the surface stays as smooth as plain AVAS (w = 5 eV: full pi [6,6] at the
Franck-Condon point, intersection at 0.04 eV). `active_space_target: pi_axes` matches the
local p_pi axes of the pi atoms at each geometry instead of the previous step's space, so
the space is a function of the geometry alone; the CI roots are still tracked. Both are in
the forces.

`SeqmProvider.seqm_parameters(atomic_numbers, around=result)` returns the PySEQM
settings with `result`'s active space pinned the same way (with `pi_axes`, the target
itself; no `around` needed), for preparatory PySEQM calculations (optimization, Hessian)
on the dynamics' surface.

```yaml
system:
  geometry: psb3.xyz
  charge: 1

electronic:
  provider: seqm
  states: 3
  interface:
    active_space_selection: pi
    active_space_pi_atoms: [0, 1, 2, 3, 4, 5]   # or auto (not with pi_axes)
    active_space_rotation: avas
    active_space_target: pi_axes
    active_space_window: 5.0
  seqm:
    method: OM3
    scf_converger: [4, {fallback: true}]   # DIIS, linear mixing where it stalls
    casci: {enable: true, active_mo_indices: homo-2:lumo+2}   # size of the space: [6,6]
```

### Memory-bounded batches (`electronic.memory_limit`)

A batch of many TBFs and centroids, or of many ensemble members, can exceed the GPU's memory
in one PySEQM call. With `electronic.memory_limit` (`40 GB`, `37.5 GiB`, a fraction such as
`0.8`; default all device memory) the provider evaluates such a batch in several consecutive
calls that each fit. The split changes only the wall time; results agree to roundoff.
- **Learning the cost.** The provider records the peak memory of each call, per molecule kind,
  warm start, and whether gradients or couplings were requested. The first call of a kind is a
  probe of one molecule.
- **Predicting a call.** A measured call of `n_i` molecules with peak `peak_i` bounds a call of
  `n` molecules by `peak_i * n / n_i` if `n >= n_i`, and by `peak_i` otherwise. This holds as long
  as the peak grows with `n` and the peak per molecule does not, which covers a fixed plus a
  per-molecule cost and the allocator's block rounding. The planner takes the tightest bound and
  never extrapolates a fitted slope; on an A100, a fit through 1 and 3 ethylene molecules had
  predicted a 28-molecule call 30% too low. With room to spare, the probe is followed by one call
  for the rest. Under a tight limit, the calls grow as larger measurements tighten the bound.
- **Budget per call.** The smaller of the limit and the device memory free at that moment, with
  a safety factor of 1.25. On a shared GPU, other processes' memory counts against the default.
  The calls of a batch are balanced in size.
- **Recovery.** A call that runs out of memory anyway is retried in halves, and that kind is
  capped at half the failed size. A single molecule that does not fit raises an error.
- **CPU.** No bound: torch cannot measure peak memory on the CPU.

The measurements, with a least-squares `fixed + per_molecule * n` for reference, are in
`provider.memory.estimates()` and `provider.memory.describe()`; an ensemble prints them in its
summary. The planner (`aims_berry.electronic.memory.MemoryPlanner`) is not
specific to PySEQM. Another batched provider uses it as

```python
from aims_berry.electronic.memory import OUT_OF_MEMORY, MemoryPlanner

planner = MemoryPlanner(config.electronic.memory_limit)
start = 0
while start < len(requests):
    chunk = requests[start : start + planner.next_chunk(key, device, len(requests) - start)]
    try:
        with planner.measure(key, device, len(chunk)):
            outputs += engine(chunk)
        start += len(chunk)
    except OUT_OF_MEMORY:
        if len(chunk) == 1:
            raise
        planner.record_out_of_memory(key, device, len(chunk))  # caps the key; retry smaller
```

where `key` names what the memory per molecule depends on (molecule, requested derivatives).
