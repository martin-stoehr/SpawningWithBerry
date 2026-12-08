# Spec: remove per-molecule Python loops from the s,p pack/unpack path in PySEQM (and cache the plan in dynamics)

Status: proposal, nothing changed in PYSEQM · 2026-12-07 · found while batching AIMS trajectory basis functions
(aims-berry `provider seqm`) · measured against PYSEQM `0eb44d7` on an A100 (fire-21-02, GPU 3)

Companion to `PYSEQM/specs/hydrogen-ao-padding-plan.md`. That plan's compact `AOLayout` is the long-term
fix: it makes `pack`/`unpack` trivial. This spec is the near-term, self-contained step toward it. Its
index plan is the same object, so the work carries over.

## 1. Problem

**Batched GPU calls do not get cheaper per molecule.** aims-berry sends every TBF (or centroid) of an AIMS
step to PySEQM as one batch. The benchmark is FOMO-CASCI(2,2) OM3 on ethylene: 3 singlets, one state
gradient plus all three NACs per molecule. Wall time on the A100 at different batch sizes N:

| N (molecules) | 1 | 16 | 64 | 256 | 512 |
| --- | --- | --- | --- | --- | --- |
| TBF requests (gradient + NACs), s | 1.14 | 2.36 | 6.42 | 23.1 | 44.2 |
| per molecule, ms | 1140 | 148 | 100 | 90 | 86 |
| centroid requests (NACs only), s | 0.97 | 2.10 | 6.32 | 20.7 | — |

From about N = 64 the cost is linear in N, at roughly 90 ms per molecule. The CPU (8 threads) reaches
about 50 ms per molecule at N = 64, so for this molecule size the GPU never pays off.

**Where the time goes (N = 64, cProfile):**
- PySEQM takes 6.56 s of the 6.69 s call. aims-berry's per-member bookkeeping is 0.12 s.
- Within PySEQM, the SCF takes 3.9 s, almost all of it in `scf_loop.canonical_density` (3.7 s).
- That in turn is dominated by `seqm_functions/pack.py`:
  - `unpackone`: 2936 calls, 1.81 s self time;
  - `packone`: 2872 calls, 1.69 s self time.
- That is one call per molecule, per SCF iteration, per direction.

**Root cause.** `pack`/`unpack` map Python functions over the molecules. Each `packone`/`unpackone`
slices with 0-d device tensors as bounds (`x[:nho, nho:(nho+4*nHydro):4]`, with `nho = 4*nHeavy[i]`).
Every such slice calls `__index__` on a CUDA tensor, which is a blocking device→host copy. That makes
about 8 syncs plus 8 to 10 tiny kernels per molecule per call. The GPU idles between them, so the cost
grows as N × iterations no matter how much work each kernel does.

The same pattern appears elsewhere. These were found with the vectorized pack in place (N = 256, total
7.7 s):

1. **`sym_eig_trunc1`** (`diag.py:186-225`) maps `sym_eigh(pack(a, b, c))` over molecules.
   - This is the remaining 1280 calls of 2-D `packone` (0.81 s).
   - It also makes one `eigh` call and one `degen_symeig` autograd node per molecule.
2. **The backward of those per-molecule nodes.**
   - `degen_symeig.backward` runs 3072 times, 0.67 s cumulative.
   - It is a large part of the 2.2 s of autograd-engine self time.
3. **`sym_eig_trunc`** (`diag.py:109-185`) fills the padded orbitals molecule by molecule.
   - It uses `for i in range(nmol): x0[i, ind[norb[i]:], ind[norb[i]:]] = ...`.
   - It also calls `torch.max(pnorb).item()`.
4. **`linalg_eigh`** is called 1477 times. With batched diagonalization this would be one call per SCF
   iteration, about 200.
5. **`F[notconverged]` subsetting** in `orig_scf_forwards.py` uses boolean masks. That is a sync and a
   new shape every iteration.

## 2. Evidence that the fix is simple and exact

A runtime-only experiment replaced the 3-D `pack`/`unpack` with gather/scatter versions. It installed
them over the function references in every loaded `seqm.*` module and didn't touch the source. The code
is in §5.

- **Exactness.** Outputs are bitwise identical (`torch.equal`) to `packone`/`unpackone` on a mixed batch
  (`nHeavy = [2, 3, 2]`, `nHydro = [4, 2, 0]`).
- **Speed-up:**

| N | 1 | 16 | 64 | 256 |
| --- | --- | --- | --- | --- |
| TBF requests, s (before → after) | 1.14 → 1.11 | 2.36 → 1.51 | 6.42 → 3.46 | 23.1 → 7.10 |
| centroid requests, s | 0.97 → 0.93 | 2.10 → 1.31 | 6.32 → 2.12 | 20.7 → 5.79 |

That is 3.3× at N = 256 from this one function pair. The remaining linear term is items 1–5 above.

## 3. Proposed fix

### 3.1 General rule: no Python loop over molecules, no device tensors as slice bounds

- Express every per-molecule variation as an **index plan**: integer index tensors plus validity masks,
  built once.
- Apply the plan with `gather`, `scatter_add`, `index_select` and `torch.where`.
- Where a host integer is needed (a maximum width, a loop bound), compute it once from host data, or read
  it with **one** `.tolist()` per call. Never read it inside a per-molecule loop.

### 3.2 An s,p layout with the `BlockLayout` interface

`seqm/seqm_functions/layout.py:BlockLayout` already does this for the 9-function d layout: index-based
`pack`, `unpack`, `unpack_rows`, plus `select(rows)` and `repeat(spins)`. `cas/batched_solver.py:31` also
already builds the s,p compact ordering without loops. Generalize:

- **`SPLayout(nHeavy, nHydro, size)`.** Store per molecule:
  - `index (nmol, norb_max)`: the padded AO position of each compact orbital. That is `p` for
    `p < 4*nHeavy` and `4*nHeavy + 4*(p - 4*nHeavy)` otherwise.
  - `valid (nmol, norb_max)`, plus `norbs`.
- **The same methods as `BlockLayout`.** `pack`/`unpack` with leading spin or state dimensions, and
  `select` for the converged/unconverged subsets of the SCF.
- **Compatibility.** Keep the module-level `pack(x, nHeavy, nHydro)`/`unpack(...)` signatures as thin
  wrappers that build or look up the layout, so the ~12 importers keep working unchanged. Later, migrate
  them to take the layout object.
- **`diag.py`.**
  - `sym_eig_trunc1` becomes one batched `sym_eigh(layout.pack(x))` with padded columns masked.
  - The padded-orbital fill in `sym_eig_trunc` becomes a `torch.where` over `valid`: large diagonal
    values on invalid slots, then one batched `eigh`.
  - The degeneracy-aware backward (`degen_symeig`) then runs once per batch rather than once per
    molecule.
- **SCF subsets.** Replace `F[notconverged]` with `layout.select(rows)` driven by an index tensor of
  active rows. Alternatively, keep converged molecules in the batch with their update masked by
  `torch.where`. That gives fixed shapes, at the cost of some extra flops after convergence.

### 3.3 Dynamics: cache the plan, because the molecule does not change between calls

In MD and AIMS the species and their order are fixed, and only coordinates change. Today every call
rebuilds the layout and parser data from `species` (`Molecule.init_properties`, then the parser, then
`pack`/`unpack` index arithmetic in every iteration).

**Cache per molecule kind, not per batch.** The plan for one molecule depends only on its species row.
Concretely:
- Cache `(nHeavy, nHydro, index row, valid row, and the parser's per-molecule topology)` keyed by the
  species row, i.e. `species_row.cpu().numpy().tobytes()` plus dtype and device.
- Assemble the batch plan by stacking or `expand`ing the cached rows (`index[kinds]`).
- A batch of 37 TBFs of ethylene then costs one cache lookup, whatever its size or composition. This
  matters for AIMS, where the batch size changes as basis functions spawn and finish their substeps.

Where to keep it:
- **Preferred:** on `ElectronicStructure`/`Energy`. It already holds per-run state, and its lifetime
  matches a trajectory.
- **Fallback:** a small module-level LRU keyed as above.

Optional, for the parser:
- **What can be reused:** pair lists (`idxi`, `idxj`, `pair_molid`), `maskd`/`mask`, `ni`/`nj`, `Z` and
  `nocc` are also species-only.
- **What must be recomputed:** only `xij`/`rij` depend on the coordinates.
- **Requested API:** `Molecule.with_coordinates(coordinates)`, or an engine-level cache, so that callers
  such as aims-berry, which build a new `Molecule` per call, reuse the topology.

### 3.4 Not in scope

- Removing the hydrogen padding itself; that is the `AOLayout` plan.
- The integral index plan; see "To look into together" in the padding plan.
- CI-solver internals beyond what the profile shows: `ci_energy._forward` is 0.6 s cumulative at
  N = 256.

## 4. Validation and acceptance

- **Bitwise or ~1e-12 identity with the current code** for SCF energies, densities and gradients,
  CASCI (including FOMO and NACs) and CVX. Use batches of mixed composition (different `nHeavy`/`nHydro`,
  padding atoms) and UHF/spin-resolved matrices (the 4-D `pack` path). Also cover the converged-subset
  path (one molecule converging early).
- **Per-molecule GPU cost falls with N.** Target: for the ethylene benchmark at N = 256, under 10 ms per
  molecule on the A100 (currently 90 ms, 28 ms with the pack fix alone). Check with
  `torch.profiler`: no `aten::item`/`_local_scalar_dense` inside per-iteration code, and a launch count
  independent of N.
- **CPU must not regress at N = 1** (the loop versions are fast there).
- **Benchmark:** `aims-berry/examples/ethylene_seqm/benchmark_batch.py cuda 1 4 16 64 256` prints the
  table in §1.

## 5. Prototype used for §2 (runtime patch, s,p layout, 3-D matrices only)

```python
def _index(nHeavy, nHydro, norb, size):
    nho = 4 * nHeavy[:, None]
    p = torch.arange(norb, device=nHeavy.device)[None, :]
    ao = torch.where(p < nho, p, nho + 4 * (p - nho))
    valid = p < nho + nHydro[:, None]
    return torch.where(valid, ao, torch.zeros_like(ao)).clamp_max(size - 1), valid

def pack(x, nHeavy, nHydro):                      # (nmol, size, size) -> (nmol, norb, norb)
    norb = int(torch.max(4 * nHeavy + nHydro))    # one host read per call; cache it in dynamics
    ao, valid = _index(nHeavy, nHydro, norb, x.shape[-1])
    rows = torch.gather(x, 1, ao[:, :, None].expand(-1, -1, x.shape[-1]))
    out = torch.gather(rows, 2, ao[:, None, :].expand(-1, norb, -1))
    return out * (valid[:, :, None] & valid[:, None, :]).to(x.dtype)

def unpack(x0, nHeavy, nHydro, size):             # (nmol, ..., norb, norb) -> (nmol, ..., size, size)
    norb = x0.shape[-1]
    ao, valid = _index(nHeavy, nHydro, norb, size)
    shape = (x0.shape[0],) + (1,) * (x0.dim() - 3)
    mask = (valid[:, :, None] & valid[:, None, :]).reshape(*shape, norb, norb).to(x0.dtype)
    flat = (ao[:, :, None] * size + ao[:, None, :]).reshape(*shape, norb * norb)
    flat = flat.expand(*x0.shape[:-2], norb * norb)
    out = x0.new_zeros((*x0.shape[:-2], size * size))
    out = out.scatter_add(-1, flat, (x0 * mask).reshape(*x0.shape[:-2], norb * norb))
    return out.reshape(*x0.shape[:-2], size, size)
```

Three points for the real implementation:
- `scatter_add` into zeros is exact because each valid slot is written once.
- Invalid entries go to slot 0 with weight 0. This is the same trick `BlockLayout.unpack` uses.
- Both functions are differentiable, as `packone`/`unpackone` are, so the SCF response and autograd
  paths are unaffected.

## 6. Related interface finding: "per-call" excited-state options persist

`Energy.forward` documents `update_excited_states`/`update_casci_info` as "options of this call". But it
applies them with `update_options(self.excited, call_options)` (`basics.py:127-131`) and never restores
them. A `state_reference` passed in one call is therefore still active in the next call.

- **Observed:** with CVX, a batch of 36 molecules failed with ``state_reference has 1 entries for 36
  molecules``. It was preceded by a single-molecule call that had passed a reference.
- **Workaround in aims-berry:** always pass `state_reference` explicitly, with `False` per member where
  no reference exists.
- **Suggested fix:** restore the previous options after the call, as
  `ElectronicStructure._call_options` already does for `states`/`nac_pairs`, or keep call options in the
  call context instead of `self.excited`.
