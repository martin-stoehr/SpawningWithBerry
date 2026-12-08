# Ethylene with batched PySEQM (OM3 FOMO-CASCI(2,2) and CVX-NDDO)

Three singlet states (S0-S2), starting on S1 from a harmonic Wigner sample of the
method's own S0 minimum. All TBF and centroid evaluations of a step are batched into
single PySEQM calls on the configured `device`.

| File | Purpose |
| --- | --- |
| `aims.in` | OM3 FOMO-CASCI(2,2), 400 au test run |
| `production.in` | the same protocol for 10335 au (250 fs), one ensemble member, as `../ethylene_pyscf/production.in` |
| `aims-cvx.in` | OM3 CVX-NDDO (S0-S2), 400 au |
| `ethylene_om3_{casci,cvx}.xyz`, `..._hessian.txt` | S0 minimum and Hessian (Eh/bohr^2) of each method, from `make_ground_state_hessian.py` |
| `make_ground_state_hessian.py` | optimizes S0 with the input's electronic structure and writes the two files above |
| `pyseqm_run.py` | script interface: one initial condition, PySEQM settings in Python (CVX-NDDO by default) |
| `pyseqm_run_ensemble.py` | many initial conditions (one per seed) sharing batched PySEQM calls; `--transport processes` on the GPU |
| `benchmark_batch.py` | PySEQM throughput per batch size (see `docs/specs/seqm-batched-layout.md`) |

```bash
aims-berry run examples/ethylene_seqm/aims.in        # CPU
sed 's/^device cpu/device cuda/' examples/ethylene_seqm/aims.in > aims-gpu.in && aims-berry run aims-gpu.in
python examples/ethylene_seqm/make_ground_state_hessian.py examples/ethylene_seqm/aims-cvx.in
python examples/ethylene_seqm/pyseqm_run.py --simulation-time 100      # script interface
python examples/ethylene_seqm/pyseqm_run_ensemble.py --seeds 87062:87094 --cpu-workers 8
```

The electronic-structure settings are deliberately conservative (see
`docs/providers.md`):
- **FOMO occupations.** Gaussian-broadened FOMO occupations (`fomo_kT 3.85`, i.e.
  w = 0.1 Eh) remove the RHF (pi)^2/(pi*)^2 branch switching of twisted ethylene.
- **SCF guess.** Damped SCF mixing from the atomic guess avoids metastable RHF branches.
- **Step refinement.** `continuity_policy error` with a 1e-4 Eh energy/gradient gate
  refines the nuclear step of a TBF whenever its surface is resolved too coarsely
  (`nuclear_substepping tbf`).
- **Phases.** TBF phases follow their classical Lagrangian (`tbf_phase lagrangian`),
  which keeps the amplitude equations non-stiff after spawning.
