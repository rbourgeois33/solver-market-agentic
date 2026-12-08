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
nullspace: constant   # petsc only, optional: see "Singular systems"
```

Write variants with `sma derive BASE NEW --set KEY=VALUE --unset KEY` (or `--sweep KEY V1 V2 ...`) rather
than with `sed`: it edits the YAML, places a new key in its section and validates the result.

| lib | solver | solver_params | precond_params | backend_params |
|---|---|---|---|---|
| hypre | pcg, gmres, fgmres, lgmres, cogmres, bicgstab | `HYPRE_<Solver>Set<Name>` suffix: Tol, MaxIter, KDim, TwoNorm, RecomputeResidual... | `precond:` boomeramg (default) \| mgr \| fsai picks the setter family: `HYPRE_BoomerAMGSet<Name>` / `HYPRE_MGRSet<Name>` / `HYPRE_FSAISet<Name>` suffix; `"Name:k"` for indexed setters (CycleRelaxType:3, LevelRelaxWt:2); arrays as lists (`NumGridSweeps: [1, 1, 1, 1]`) | `HYPRE_Set<Name>` suffix: SpGemmUseVendor, SpMVUseVendor, SpMVAlgorithm, SpTransUseVendor, UseGpuRand, LogLevel, NumThreads (the driver restarts after a request that sets one: they are library-global) |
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
| hypre | BoomerAMG `Tol`, `MaxIter` | 0, 1 | BoomerAMG as a preconditioner: one V-cycle per application (also each block's BoomerAMG) |
| hypre | MGR `Tol`, `MaxIter`, `NonCpointsToFpoints` | 0, 1, 1 | one MGR cycle per application; only the deck's C-points (`mgr_levels`) are kept |
| hypre | FSAI `Tolerance`, `MaxIterations`, `ZeroGuess` | 0, 1, 1 | one FSAI application per call |
| muelu | preconditioner side | left for the cg family, right otherwise | Belos CG needs left; GMRES / BiCGStab then monitor the unpreconditioned residual |
| all | timing windows | the timing contract of docs/design.md | the same for every library: nothing applied in the setup; the initial residual is inside the solve timer; what a library defers to its first application (PCMG / GAMG smoothers, Teko) shows in `t_solve_first` and is charged to `t_setup_eff` |

## Krylov and AMG families

A campaign allows some families (`--krylov`, `--amg`); a deck whose solver is in no family is refused.

| family | hypre | PETSc | MueLu (Belos names containing) |
|---|---|---|---|
| cg (symmetric) | pcg | cg, pipecg, pipecgrr, groppcg, fcg, pipefcg, cr, pipecr, minres, symmlq | cg, minres |
| gmres | gmres, fgmres, lgmres, cogmres | gmres, fgmres, lgmres, dgmres, pgmres, pipefgmres, gcr, pipegcr | gmres, gcrodr |
| bicgstab | bicgstab | bcgs, ibcgs, fbcgs, fbcgsr, bcgsl, pipebcgs, tfqmr, tcqmr, cgs | bicgstab, tfqmr |

AMG family: hypre = classical (BoomerAMG, also inside MGR; FSAI is not an AMG and is counted with hypre); MueLu = aggregation; PETSc = classical with `pc_type: hypre` or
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
  Exempt is not free: a host solve copies the coarse vector to the host and back at every cycle. hypre's
  default `CycleRelaxType:3` = 9 (Gaussian elimination) runs on the host; 98 / 99 (LU) and 198 / 199
  (inverse) run on the GPU when hypre has cuSOLVER (CUDA) or MAGMA (CUDA, HIP), else on the host (hypre 3.2.1
  `par_gauss_elim.c`; `sma params hypre --grep CycleRelaxType`). A GPU smoother (e.g. 18 with a few
  `CycleNumSweeps:3`) also stays on the GPU.
- **Host setup steps** (e.g. MueLu `"aggregation: backend": host`, and MueLu's default
  `"aggregation: coloring algorithm": serial`) are allowed when the setup is not measured (k = 0) and refused
  when it is (k > 0).
- **Do-not-try list**: methods that are clearly bad on GPU are refused, without justification: MueLu
  unsmoothed aggregation, MT Gauss-Seidel smoothers, hypre AggInterpType 6.
- **Invalid combinations** are refused with the reason: MueLu MIS2 coloring without a symmetrized graph
  (MueLu throws), PETSc `pc_gamg_prolongator_filter` > 0 with aijkokkos (crashes in PETSc 3.26.1; it runs
  with aijcusparse).

## Driver notes

<!-- lib: petsc -->
PETSc driver: `log_view: ""` prints the per-run PETSc log into `runs/<id>/lib.log` (driver restarted after
it), with GPU event timing on (`-log_view_gpu_time`, so GPU events get a time instead of `n/a`); `sma log RUN`
summarises it (top events, host flops, device-to-host copies), as well as `ksp_view` and `ksp_monitor` output.
GPU timing synchronizes around every event: such a run's t_solve is much slower (e.g. 12.9 ms vs 4.8 ms on a
262k-row Poisson), so use it to see where time goes, not to compare costs; matrix options other than `mat_type` (e.g. `mat_cusparse_spmv_alg` in backend_params) get a fresh matrix
for that run, so they apply and never leak into later runs.

<!-- lib: muelu -->
MueLu `"half precision": true` is handled by the driver, not by MueLu (upstream only the Stratimikos
adapter implements it; `CreateTpetraPreconditioner` accepts and ignores it): float copy of A, MueLu
hierarchy in float, applied in the double-precision Belos solve. The float copy counts in the setup time.

Residual history: every driver records the residual norms of the untimed warm-up solve in `result.json`
(`residual_history`, relative to the first norm; `residual_history_norm` says which norm the library
monitored). `sma run` prints a one-line summary (growth above r0, non-decreasing steps) and `sma show RUN`
the full list: no monitor-only run (`ksp_monitor`, hypre `PrintLevel`) is needed for it.

## Singular systems

When every row of A sums to zero (pure Neumann / periodic Laplacian, pressure Poisson), A is singular with
the constant vector in its null space. `analysis.json` then has an `rhs` section:

- If the column sums are zero too (e.g. A symmetric), the constant vector is also the **left** null space,
  and `rhs.relres_floor = |sum b| / (sqrt(n) ||b||)` is the lowest true relative residual any solver can
  reach. When it is above 1e-12, `sma prepare` **projects b** onto range(A) (`b - mean(b)`), keeps the original
  as `b.orig.vec`, records `rhs_projection` in `system.json` and prints a WARNING (`--no-project-rhs` keeps b
  as given). Validity is then measured against the projected b.
- If the column sums are not zero, the left null space is unknown: nothing is projected and a hint warns
  that b may be incompatible.

Solver advice for singular systems:

- **Coarsest level**: the AMG coarsest operator is singular too. A plain LU there (PETSc GAMG's default
  `bjacobi` + `lu` with a shift) injects large constant components into the iterate and makes the true
  residual erratic. Use a pseudo-inverse or a few smoother sweeps: PETSc `mg_coarse_pc_type: svd`, or
  `mg_coarse_ksp_type: richardson` + `mg_coarse_pc_type: jacobi` + `mg_coarse_ksp_max_it: 8` (stays on the
  GPU); hypre: `CycleRelaxType:3` set to a smoother (e.g. 18, l1-Jacobi) with `CycleNumSweeps:3` a few sweeps
  instead of the default Gaussian elimination (`sma params hypre --grep "Cycle(Relax|NumSweeps)"`); MueLu:
  `"coarse: type"` a smoother (e.g. `RELAXATION` / `CHEBYSHEV`) rather than a direct solver.
<!-- lib: petsc -->
- **PETSc `nullspace: constant`** (top-level deck key): the driver removes the constant from b (inside the
  timed solve) and attaches it as the null space of A, so KSP removes it from the iterates. It is what PETSc
  needs for an inconsistent b; `ksp_constant_null_space` alone (right null space only, b not projected) can
  end with `DIVERGED_INDEFINITE_PC` on such a b. (Not attached as the transpose null space: PETSc would then
  copy and project the right-hand side of every inner smoother solve too, very slow with `vec_type: kokkos`.)
- **CG on an inconsistent b** (one that was not projected) may grow the residual by orders of magnitude
  before converging again (watch the residual history); MINRES / GMRES are robust there but cost more per
  iteration.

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
# hypre: MGR (multigrid reduction) on the split's blocks. mgr_levels: the blocks kept as C-points at each level
# (here level 0 eliminates b0 and keeps b1). precond_params: HYPRE_MGRSet<Name> keys, per-level keys as lists
# (one entry per level). blocks.<name>: the BoomerAMG of that block, as F-solver of the level that eliminates
# exactly that block, or as coarse solver of the block left at the end (a block may have no entry: MGR's
# default for it). sma params hypre --section mgr
lib: hypre
solver: fgmres
precond: mgr
split: {b0: [0, 1000], b1: [1000, 1500]}
mgr_levels: [[b1]]
precond_params: {LevelFRelaxType: [2], LevelInterpType: [2], LevelRestrictType: [0], CoarseGridMethod: [0]}
blocks:
  b0: {precond_params: {CoarsenType: 8, RelaxType: 18}}
  b1: {precond_params: {CoarsenType: 8, InterpType: 6, RelaxType: 18}}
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
