# Ethylene with batched PySEQM (OM3 FOMO-CASCI(2,2) and CVX-NDDO)

Three singlet states (S0-S2), starting on S1 from a harmonic Wigner sample of the
method's own S0 minimum. All TBF and centroid evaluations of a step are batched into
single PySEQM calls on the configured device (`electronic.device`, default `dynamics.device`).

| File | Purpose |
| --- | --- |
| `aims.yaml` | OM3 FOMO-CASCI(2,2), 400 au test run |
| `production.yaml` | the same protocol for 10335 au (250 fs), one ensemble member, as `../ethylene_pyscf/production.yaml` |
| `aims-cvx.yaml` | OM3 CVX-NDDO (S0-S2), 400 au |
| `ethylene_om3_{casci,cvx}.xyz` | S0 minimum of each method (the Wigner reference) |
| `pyseqm_run.py` | script interface: one initial condition, PySEQM settings in Python (CVX-NDDO by default) |
| `pyseqm_run_ensemble.py` | many initial conditions (one per seed) sharing batched PySEQM calls; `--transport processes` on the GPU |
| `benchmark_batch.py` | PySEQM throughput per batch size (see `docs/specs/seqm-batched-layout.md`) |

```bash
aims-berry run examples/ethylene_seqm/aims.yaml   # CPU; `device: cuda` in `electronic` for the GPU
aims-berry single-point examples/ethylene_seqm/aims-cvx.yaml   # the electronic section alone
python examples/ethylene_seqm/pyseqm_run.py --simulation-time 100      # script interface
python examples/ethylene_seqm/pyseqm_run_ensemble.py --seeds 87062:87094 --cpu-workers 8
```

The Wigner initial conditions need the S0 Hessian at the S0 minimum of the same
electronic structure. The inputs set `hessian: provider`: at start-up aims-berry asks the
seqm provider for it (PySEQM's autodiff second derivatives, a few seconds here; they
agree with a finite difference of analytic gradients to 1.5e-6 Eh/bohr^2). It checks
that `geometry` is stationary and writes the Hessian it used to
`<run_directory>/initial_hessian.txt`. To reuse that Hessian, or to supply one from
elsewhere, set `hessian: <file>` together with `hessian_units` (`hartree/bohr^2`,
`ev/angstrom^2` or `kcal/mol/angstrom^2`). For another molecule or method, optimize
`geometry` first, for example with PySEQM's geomeTRIC interface on the provider's
parameters:

```python
from seqm.optimization import geomeTRIC   # Molecule built from provider.seqm_parameters(...)
geomeTRIC(molecule, mode="single_state", electronic_state=0).run("minimum.xyz")
```

The electronic-structure settings are deliberately conservative (see
`docs/providers.md`):
- **FOMO occupations.** Gaussian-broadened FOMO occupations (PySEQM's `occ_mode: 2`,
  `occ_kT: 3.85`, i.e. w = 0.1 Eh) remove the RHF (pi)^2/(pi*)^2 branch switching of
  twisted ethylene.
- **SCF guess.** Damped SCF mixing from the atomic guess avoids metastable RHF branches.
- **Step refinement.** The `continuity` section (policy `error`, a 1e-4 Eh
  energy/gradient gate) refines the nuclear step of a TBF whenever its surface is resolved
  too coarsely (`dynamics.nuclear_substepping: tbf`, the default).
- **Phases.** TBF phases follow their classical Lagrangian (`dynamics.tbf_phase: lagrangian`),
  which keeps the amplitude equations non-stiff after spawning.
