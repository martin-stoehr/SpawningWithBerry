# Ethylene with batched PySEQM OM3/CASCI(2,2)

Three singlet states (S0-S2) from OM3 CASCI over the HOMO/LUMO pair, starting on S1
from a harmonic Wigner sample (the MP2/6-31G* Hessian of `ethylene_pyscf` is reused
for the initial conditions). All TBF and centroid evaluations of a step are batched
into single PySEQM calls on the configured `device`.

```bash
aims-berry run aims.in                     # CPU
sed 's/^device cpu/device cuda/' aims.in > aims-gpu.in && aims-berry run aims-gpu.in
```

The electronic-structure settings are deliberately conservative (see
`docs/providers.md`): damped SCF mixing from the atomic guess avoids the metastable
RHF branches of twisted ethylene, and `continuity_policy error` with a 1e-4 Eh
energy/gradient gate refines the nuclear step whenever the S1 surface is resolved
too coarsely.
