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

For large PySCF exploratory calculations, `provider_option density_fit true` enables
PySCF density fitting; `provider_option density_fit_auxbasis NAME` optionally selects
the auxiliary basis. It is opt-in because it changes the electronic approximation.

SA-CASSCF roots are spin-purified by default to the multiplicity implied by `spin`.
The result metadata records every root's measured `spin_squares`. Advanced workflows
may set `provider_option spin_square VALUE`, `spin_penalty VALUE`, or disable the
constraint with `provider_option fix_spin false`.

PySCF adiabatic roots always remain in energy order. Phase/root continuity is
measured with the many-electron determinant overlap transformed by the old/new
active-orbital overlap; raw CI coefficient dot products are not valid across
active-active orbital rotations. Before checkpointing, the provider applies the
unitary polar/Procrustes rotation that maximally aligns the new active orbitals to
the previous active orbitals and contragrediently transforms every CAS CI vector.
It then phase-aligns each energy-ordered many-electron root. This persistent gauge
transport changes only the wavefunction representation, not the physical CASSCF
state. `provider_option ci_root_overlap_min VALUE` sets the minimum same-root
overlap. Metadata contains `tracking_overlap` (physical orbital-aware overlap),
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

## PySEQM (`provider seqm`): batched semiempirical CASCI and CVX

`provider seqm` uses [PySEQM](https://github.com/lanl/PYSEQM) on the simulation
`device`. It implements `evaluate_batch`, so all TBF (or centroid) requests of one
step are a single batched PySEQM calculation. Select the excited-state method with
`electronic_method casci` (or `cvx`) and configure it with provider options:

| Option | Default | Meaning |
| --- | --- | --- |
| `method` | `OM3` | semiempirical Hamiltonian |
| `excited_method` | `electronic_method` | `casci` or `cvx` |
| `active_mo_indices` | `homo:lumo` | CASCI active orbitals (PySEQM syntax) |
| `mult_target` | `1` | CASCI target multiplicity; other roots are rejected |
| `scf_eps` | `1e-10` | SCF convergence |
| `scf_converger` | `0 0.2` | PySEQM converger; `0 ALPHA` is damped mixing, `4` the accelerated one |
| `warm_start_density` | `false` | seed each SCF with the TBF's previous density |
| `state_tracking` | `true` | per-TBF PySEQM state references (active-space matching) |
| `ci_root_overlap_min` | `0` | minimum same-root overlap with the previous step |
| `energy_gradient_consistency_tolerance` | `inf` | trapezoidal energy/gradient gate (Eh) |
| `continuity_policy` | `error` | `error` refines the nuclear step; `record` only logs |

`num_states` counts the ground state. PySEQM keeps cross-call state for a fixed
batch; aims-berry instead stores each TBF's (and centroid's) detached PySEQM
wavefunction, state reference, and optional density in its `WavefunctionState`, so
batches may change composition freely and checkpoints restore continuity on any
device. Root phases follow the previous step of the same TBF, exactly as for PySCF.

The defaults favour continuous surfaces over SCF speed: for twisted ethylene the
accelerated converger and density warm starts were both observed to settle on a
higher, metastable RHF branch that later disappears, which appears as a
simultaneous jump of all state energies and an energy/gradient continuity failure.
See `examples/ethylene_seqm`.
