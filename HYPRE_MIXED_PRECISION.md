# hypre mixed precision (`precond_precision: single`): parked, not merged

Branch `hypre-mixed-precision`, 2026-12-05. Goal: a hypre deck key `precond_precision: single` running
BoomerAMG in float under the double Krylov method, with one hypre built `precision=mixed` for everything.
Stopped: hypre 3.2.1's mixed-precision GPU support is not reliable enough (below).

## What the branch contains

- **Spack**: `spack.yaml.in` builds hypre `precision=mixed`. The overlay `packages/hypre/package.py` drops
  the builtin recipe's `precision=mixed` vs `+cuda/+rocm/+sycl` conflicts for 3.2+ (hypre 3.2.0 CHANGELOG:
  "Added GPU support for mixed precision"), and patches 3.2.1's `struct_mv/CMakeLists.txt`, which does not
  install `_hypre_struct_mv_mup.hpp` (PETSc fails to compile against the mixed install without it).
- **Deck**: `precond_precision: single|double` (hypre only; pcg, gmres, fgmres, bicgstab; not with
  `split:`), validation and tests in `sma/deck.py`, `sma/derive.py`, `tests/`; docs in `docs/decks.md`.
- **Driver** (`drivers/hypre/hypre_driver.cpp`, `amg_levels_flt.cpp`):
  - the float copy of A is made at each timed setup on the GPU (`hypre_RealArrayCopy_mp` + IJ assembly
    from A's device CSR), avoiding `HYPRE_ParCSRMatrixClone_mp` (hypre issue #1664: segfault on device
    matrices, same code in 3.2.1 `seq_mv_mp.c` lines 164 and 204);
  - BoomerAMG setters are called under `HYPRE_SetGlobalPrecision(SINGLE)`; float arrays for array setters;
  - its own preconditioner wrapper (`FloatAmg`) instead of `HYPRE_BoomerAMGSolve_mp`, which copies its
    float right-hand side back into the Krylov residual (rounds the double residual to float: true relres
    stalls near 1e-7);
  - float hierarchy statistics from a source compiled with `MP_BUILD_SINGLE`.

## Results (H100, shared node; `verify-mixed/` in $SMA_WORK)

| test | result |
|---|---|
| PETSc best deck, TRUST expert deck, on the mixed hypre | unchanged (28.65 vs 28.62 ms, 57.7 vs 57.3 ms; same iterations) |
| trust_vef_P0P1_2827009, best hypre deck (h33), single, pcg | 18 its, true relres 8.9e-9, solve 29.8 ms (double: 31.4 ms), 4/4 starts identical |
| poisson64, same deck, single | 15 its like double, relres 2.8e-9 |
| single + RelaxType 18 | TRUST: cudaErrorIllegalAddress; poisson64: diverges (418 its) |
| single + CycleRelaxType:3 18 | TRUST 81 its (double 58), poisson 18 its |
| single + gmres / bicgstab (before the wrapper fix) | not converged |

**Blocking finding**: with the mixed-precision hypre, the *double* h33 deck on TRUST gives 18 or 103 PCG
iterations depending on the driver start (two exact, reproducible outcomes, same operator complexity).
The same driver source built against the earlier non-mixed hypre (`tcv2c2c`) gives 18 in 4/4 starts. So the
mixed build also makes double runs unreliable.

## To resume

Isolate the 18/103 double nondeterminism of the mixed build (BoomerAMG setup on GPU), the RelaxType 18
illegal access in float, and check later hypre releases (#1664, mixed-precision GPU fixes) first.
