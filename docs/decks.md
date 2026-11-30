# Decks

A deck is one configuration, in YAML, using **each library's own parameter names** (exactly what
the library documents). This page is the reference; examples are in `decks/examples/`.

```yaml
comment: free text (optional; not sent to the library)
lib: hypre            # hypre | muelu | petsc
solver: pcg           # native Krylov name
solver_params: {...}  # native Krylov parameters
precond_params: {...} # native AMG parameters
backend_params: {...} # library-wide GPU settings (hypre, petsc)
split: {...}          # optional: block preconditioners, see below
blocks: {...}         # hypre with split: only
```

| lib | solver | solver_params | precond_params | backend_params |
|---|---|---|---|---|
| hypre | pcg, gmres, fgmres, lgmres, cogmres, bicgstab | `HYPRE_<Solver>Set<Name>` suffix: Tol, MaxIter, KDim, TwoNorm, RecomputeResidual... | `HYPRE_BoomerAMGSet<Name>` suffix; `"Name:k"` for indexed setters (CycleRelaxType:3, LevelRelaxWt:2); arrays as lists (`NumGridSweeps: [1, 1, 1, 1]`) | `HYPRE_Set<Name>` suffix: SpGemmUseVendor, SpMVUseVendor, SpMVAlgorithm, SpTransUseVendor, UseGpuRand, LogLevel, NumThreads (the driver restarts after a request that sets one: they are library-global) |
| muelu | Belos name ("Pseudoblock CG", "Pseudoblock GMRES", ...) | Belos ParameterList keys | MueLu ParameterList keys, **quoted** (`"smoother: type": CHEBYSHEV`), nested dict = sublist, reals as `0.0` | none |
| petsc | KSP type (cg, gmres, fgmres, bcgs...) | PETSc options without dash (ksp_max_it...) | PETSc options (pc_type, pc_gamg_*, mg_levels_*) | mat_type (aijkokkos, aijcusparse), vec_type |

PETSc: the three sections are merged into one options database, so a key may appear in only one of them;
`ksp_type` is `solver`. Keys are written without their dash.

## What the tools set

Everything a deck does not set keeps the library default, except these (a deck setting the key wins):

| lib | key | value | why |
|---|---|---|---|
| all | the library's own tolerance (hypre `Tol`, Belos `Convergence Tolerance`, PETSc `ksp_rtol`) | the campaign `--tol` | the library stops near the target; validity is checked on the true residual anyway |
| petsc | `pc_type` | `gamg` | PETSc's default PC (ILU) runs on the host |
| petsc | `mat_type` | `aijkokkos` | the GPU matrix type (`aijcusparse` is the other) |
| hypre | BoomerAMG `Tol`, `MaxIter` | 0, 1 | BoomerAMG as a preconditioner: one V-cycle per application |
| muelu | preconditioner side | left for the cg family, right otherwise | Belos CG needs left; GMRES / BiCGStab then monitor the unpreconditioned residual |

## Krylov and AMG families

A campaign allows some families (`--krylov`, `--amg`); a deck whose solver is in no family is refused.

| family | hypre | PETSc | MueLu (Belos names containing) |
|---|---|---|---|
| cg (symmetric) | pcg | cg, pipecg, pipecgrr, groppcg, fcg, pipefcg, cr, pipecr, minres, symmlq | cg, minres |
| gmres | gmres, fgmres, lgmres, cogmres | gmres, fgmres, lgmres, dgmres, pgmres, pipefgmres, gcr, pipegcr | gmres, gcrodr |
| bicgstab | bicgstab | bcgs, ibcgs, fbcgs, fbcgsr, bcgsl, pipebcgs, tfqmr, tcqmr, cgs | bicgstab, tfqmr |

AMG family: hypre = classical; MueLu = aggregation; PETSc = classical with `pc_type: hypre` or
`pc_gamg_type: classical` (in any block), aggregation otherwise.

Every accepted name, with type, default and doc text, comes from the installed library itself:
`sma params hypre|muelu|petsc [--grep REGEX] [--section S] [--full]` (built by `sma catalog`
on the GPU node after each build). hypre's tables are generated from its headers at driver build time,
so every setter taking plain values is accepted; the few that are not (per-row data, files,
callbacks) are listed with the reason.

## GPU only

This page is the reference for the rule; the rules themselves, with their evidence (a documentation quote or
a source location), are in `sma/gpu_support.yaml` (`sma params LIB --gpu`). `sma gpu-check DECK` shows the
status of every value of a deck without running it; the statuses are listed in `sma/gpu.py`.

- **Host values are refused** by `sma run`, before running and without charging the budget. Rules apply to
  effective values, library defaults and the tools' defaults included (MueLu's default smoother, Symmetric
  Gauss-Seidel, runs on the host). A value with no rule is allowed.
- **The coarsest-level solve is exempt**: a host direct solve and a GPU smoother are both allowed there.
- **Host setup steps** (e.g. MueLu `"aggregation: backend": host`, and MueLu's default
  `"aggregation: coloring algorithm": serial`) are allowed when the setup is not measured (k = 0) and refused
  when it is (k > 0).
- **Do-not-try list**: methods that are clearly bad on GPU are refused, without justification: MueLu
  unsmoothed aggregation, MT Gauss-Seidel smoothers, hypre AggInterpType 6.
- **Invalid combinations** are refused with the reason: MueLu MIS2 coloring without a symmetrized graph
  (MueLu throws), PETSc `pc_gamg_prolongator_filter` > 0 with aijkokkos (crashes in PETSc 3.26.1; it runs
  with aijcusparse).

## Driver notes

PETSc driver: `log_view: ""` prints the per-run PETSc log into `runs/<id>/lib.log` (driver restarted after
it); matrix options other than `mat_type` (e.g. `mat_cusparse_spmv_alg` in backend_params) get a fresh matrix
for that run, so they apply and never leak into later runs.

MueLu `"half precision": true` is handled by the driver, not by MueLu (upstream only the Stratimikos
adapter implements it; `CreateTpetraPreconditioner` accepts and ignores it): float copy of A, MueLu
hierarchy in float, applied in the double-precision Belos solve. The float copy counts in the setup time.

## Block preconditioners (`split:`)

When the system is made of fields numbered one after the other (e.g. two unknown types), a deck can
precondition each contiguous row block on its own. `split:` maps block names (yours: letters and digits)
to row ranges `[start, end]` (end excluded), in row order, covering every row. The system's
`analysis.json` (`blocks`) proposes candidates (approximate: use its `zoom` and `sma split-stats`
to fix the exact boundary). The library keys stay native:

```yaml
# PETSc: PCFIELDSPLIT, one IS per split name (the driver sets them), options fieldsplit_<name>_...
lib: petsc
solver: cg
split: {b0: [0, 1000], b1: [1000, 1500]}
precond_params:
  pc_type: fieldsplit
  pc_fieldsplit_type: additive          # multiplicative, symmetric_multiplicative, schur
  fieldsplit_b0_ksp_type: preonly
  fieldsplit_b0_pc_type: gamg
  fieldsplit_b1_ksp_type: preonly
  fieldsplit_b1_pc_type: hypre           # PCHYPRE (BoomerAMG): fieldsplit_b1_pc_hypre_boomeramg_* options
```
```yaml
# hypre: additive block-Jacobi, one BoomerAMG per block (its own HYPRE_BoomerAMGSet<Name> keys)
lib: hypre
solver: pcg
split: {b0: [0, 1000], b1: [1000, 1500]}
blocks:
  b0: {precond_params: {CoarsenType: 8, InterpType: 6, RelaxType: 18}}
  b1: {precond_params: {CoarsenType: 8, InterpType: 14, RelaxType: 18}}
```
```yaml
# MueLu: Teko block preconditioner (Stratimikos ParameterList: inverse library, blocks numbered from 1
# in split order); "Type: MueLu" entries take MueLu ParameterList keys. Block preconditioner types and
# inverse types of this build: sma params muelu --section teko
lib: muelu
solver: Pseudoblock CG
split: {b0: [0, 1000], b1: [1000, 1500]}
precond_params:
  Inverse Type: BJ
  Inverse Factory Library:
    BJ: {Type: Block Jacobi, Inverse Type 1: M0, Inverse Type 2: M1}
    M0: {Type: MueLu, "smoother: type": CHEBYSHEV}
    M1: {Type: MueLu, "smoother: type": CHEBYSHEV}
```
- The off-diagonal blocks are ignored by additive / Jacobi forms and used by multiplicative / Gauss-Seidel /
  Schur forms (library-dependent). A symmetric Krylov method (CG) needs a symmetric form.
- GPU rules apply inside every block (prefixes `fieldsplit_<name>_` are seen through; hypre per-block and
  MueLu per-inverse parameters are checked like whole-matrix ones). PETSc's fieldsplit extracts the
  sub-matrices on the host during setup: allowed when k = 0, refused when k > 0. hypre extracts the blocks
  from the CSR in the driver, inside the timed setup.
- `result.json` gets `blocks`: per block, its preconditioner, levels, rows and nnz per level, complexities.

Stopping: the campaign `--tol` is on the TRUE relative residual ||b-Ax||/||b||, recomputed by the
driver. If the deck gives no internal tolerance, the campaign tolerance is used for the library's
own test; a deck may change it (e.g. a tighter internal tol) to make the true residual pass.
