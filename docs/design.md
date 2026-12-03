# Design

## Goal
Given a matrix, an rhs and campaign constraints, an agent (Claude or another CLI agent) tunes Krylov + AMG
(MueLu, BoomerAMG, GAMG) on GPU libraries built on the target machine, under a budget of N configurations,
logging its reasoning. Results go, by an explicit command, to a public dataset of matrices and configurations.

## Principles
- **Tune for the hardware you run on**: libraries are built on the benchmark node, configurations are measured there.
- **GPU only, portable libraries only**: Trilinos (Tpetra stack; Epetra is deprecated), hypre, PETSc.
- **Native parameters**: decks use each library's documented parameter names; nothing is abstracted or renamed.
- **The matrix is read once**: drivers are persistent servers; the disk read is paid once per library switch.
- **Budget and record are enforced by the tools**, not by the agent's good will.
- **Application-, machine- and user-agnostic**: no application logic (blocks get generic names, the deck names
  them); everything machine-specific is in `machines/<name>/`; nothing user-specific in the repository.

## Campaign parameters
| parameter | default |
|---|---|
| budget (configurations) | 100 |
| tolerance on the true relative residual | 1e-8 |
| solves per setup k | 0 (solve time only) |
| GPU memory limit | GPU capacity |
| libraries | hypre, muelu, petsc |
| Krylov families | cg, gmres, bicgstab |
| AMG families | classical (C/F selection), aggregation |

## Decisions
| topic | decision |
|---|---|
| Objective | runtime: cost = (t_setup + k t_solve)/k; k = 0 means t_solve only. Memory is a constraint only. |
| Validity and measurement | README, "How a configuration is measured": true relative residual recomputed on the host for every timed solve, warm-up, S timed setups, N timed solves, medians; setup repeated only when it is in the cost. |
| Parameters | every parameter the installed library documents is accepted; catalogue from the library itself (`sma params`), enriched from the sources of the built version (`sma/srcscan.py`): allowed values of string parameters, declared keys no code reads (flagged "no effect"), keys read but not declared ("source-only"). |
| GPU only | values that run on the host are refused before running (not charged), checked on the effective options; the coarsest-level solve is exempt; host setup steps are allowed only when the setup is not measured (k = 0). Rules and evidence in `sma/gpu_support.yaml`, unknown = allowed. Details: docs/decks.md, "GPU only". |
| Do not try | a plain list of values refused without justification (the agent must not see results of earlier campaigns), in `gpu_support.yaml`. No runtime host/device-traffic check. |
| Half precision | MueLu `"half precision"` implemented in the driver (float A + float hierarchy + double/float wrapper in the double Belos solve), the way the Stratimikos adapter does it (`CreateTpetraPreconditioner` ignores the key). |
| Blocks | fields numbered one after the other: the analysis proposes contiguous row blocks (generic names b0, b1, ...); a deck may give a `split:` and use native block preconditioners: PETSc fieldsplit, hypre additive block-Jacobi (one BoomerAMG per block, in the driver), MueLu through Teko. |
| Commands | one command, `sma`: subcommands for people (campaign, dataset, prepare, build, worker) and the toolbox the agent uses (run, status, params, ...). `sma-tools` is its old name, kept as an alias. |
| Dataset | separate from campaigns (`sma dataset`, docs/dataset.md): a campaign never writes to it. Application-agnostic: users bring their matrices (MatrixMarket / PETSc binary) and name them; the tool generates none (except the built-in Poisson test matrices of `sma prepare`, for trying it). Contents: matrices (mtx.gz + binary + info), every run, best per (matrix, GPU, k, tol) among exclusive-node runs; no hypotheses or reasoning. Public on Hugging Face (CC-BY-4.0), published by an explicit command; local paths stripped. |
| Hierarchy visibility | every result has the rows/nnz of each level (all three libraries); `runs/<id>/lib.log` keeps the library's own output of that run. |
| Ordering | the system is benchmarked in the application's ordering: no reordering (RCM etc.), since the application solves in its own ordering. |
| Agent shell | `sma shell 'SCRIPT'`: shell scripts (loops, sed, python) run under bubblewrap, writable only in the campaign's `decks/` and `work/`, no network; the record stays read-only. (Claude Code's own sandbox needs socat, which clusters often lack.) |
| Krylov | each library uses its own (Belos, hypre ParCSR solvers, KSP). |
| Drivers | 3 C++ servers (`drivers/`): load matrix once, serve requests over stdin, write result JSON. |
| Matrix format | own raw binary CSR (128-byte header, 64-byte aligned arrays: int64 rowptr, int32/64 colind, float64 values); converters from .mtx and PETSc binary. |
| Decks | YAML: `lib`, `solver`, `solver_params`, `precond_params`, `backend_params` (+ `split`, `blocks`, `comment`), native names; the few defaults the tools set are listed in docs/decks.md. Translated by `sma/deck.py` into ParameterList XML (MueLu), option strings (PETSc), setter lines (hypre). |
| Worker | python dispatcher on the GPU node; exactly one driver alive at a time (it owns the GPU during a measurement); each driver is its own 1-rank job step. Switching library reloads the matrix from the binary file. |
| Cluster mode | orchestrator + agent on the login node (GPU nodes are often offline); worker = Slurm job on an exclusive GPU node, fed by a queue directory on the shared filesystem. Every job goes through `sma/slurm.py` and the machine's `cpu.slurm` / `gpu.slurm`; the account comes from `SBATCH_ACCOUNT`, logs go to `$SMA_WORK/logs`. Each job prints its exit code as the last line of its log, so the outcome is known without Slurm accounting (`sacct`). |
| Local mode | same worker as a local process. |
| No orphan GPU job | the worker stops on a STOP file, on an idle timeout, and at its Slurm time limit; the orchestrator writes STOP and cancels the job when the agent exits for any reason. |
| Budget | `sma run` is the only way to benchmark; each run needs `--why`; refused once the budget is spent. A configuration that ran is charged even if it failed; infrastructure failures (driver cannot start, worker down) are journaled with `charged: false`. The driver is restarted after any library error (a PETSc error or device OOM can leave state that hangs or breaks the next runs). |
| Record | `journal.jsonl` (deck, hypothesis, full result per configuration, node exclusive/shared, NVIDIA driver, versions + spack hashes of the libraries and CUDA toolkit from `$SMA_WORK/env/stack.json`, sma commit), `runs/<id>/`, agent's `reasoning.md`, agent transcripts. |
| Agent launch | `sma campaign`: `--agent claude` runs `claude -p` (model = `--model`) with `prompts/agent.md` filled in, in the campaign directory, permission mode dontAsk + generated settings, no user settings; `--agent cmd:'<template>'` for any other CLI agent. `--no-agent` only creates the campaign (configurations run by hand). |
| Agent permissions | Claude Code settings written per campaign (`sma/campaign.py`, `settings`); what they allow: README, "What the agent may do". Read-only shell commands are allowlisted by prefix, so no command that takes an output-file argument is on the list (`sort -o`, `uniq IN OUT` would bypass the Edit rules that protect the record); those run in `sma shell`. A `cmd:` agent gets no such limits (warned at start). |
| Live status | `sma campaign` prints one line per thinking spell, tool call (full command) and run (with its journal result), plus a live line refreshed every 0.5 s (with the worker job's phase while a run waits), read from the agent's transcript, the queue files and the journal, no Slurm query (`sma/status.py`); the same lines and run phases go to orchestrator.log. |
| Job targets | commands that submit a CPU job (`prepare`, `build --drivers`, `dataset add-matrix`) take `--on cpu\|gpu` (the machine's cpu.slurm or gpu.slurm) and `--partition NAME`; partition names stay in the machine profile. A full build keeps CPU (concretize, needs internet) then GPU (install). |
| Sessions | relaunched until: `DONE` (agent's early stop, with its reason), budget spent (+ a summary-only session if needed), 2 consecutive sessions without a run, or `--max-sessions`. Transcripts kept. |
| Worker on demand | started by the orchestrator when a request is pending and no worker is alive; exits after `--idle-timeout` (10 min); each job ≤ `--worker-time`. `sma run` waits for it under the orchestrator. Stopped at the end in all cases. |
| Final outputs | `index.md`, `report.png` (log evolution), `report.md` (ranking, failures, every configuration linked to `runs/<id>/`), `best.yaml`, `reasoning.md` (final summary), `suggestions.md`, `transcripts/`. |
| Record of the agent | `reasoning.md` in a fixed structure: analysis, plan, per batch hypotheses -> runs -> results -> conclusions, final summary. |
| Build | spack environment `spack/spack.yaml.in`, pinned versions, overlay repo `spack/repo` (subclasses of spack's builtin recipes: newer versions, minimal changes). The agent does not edit the build: it may write suggestions, which we implement (the recipe converges over time). |
| Versions | hypre 3.2.1, PETSc 3.26.1 (+kokkos), Trilinos 17.3.0 (Tpetra, MueLu, Belos, Ifpack2, Amesos2 with KLU2 + Tacho (GPU direct solver, overlay variant `+tacho`), Teko, Stratimikos, Thyra; +cusparse or rocSPARSE, +float), Kokkos / Kokkos Kernels 5.2.2. |
| BLAS/LAPACK | netlib-lapack (only CPU-side small dense work). |
| GPUs | 1 GPU / 1 MPI rank in v1; drivers use distributed objects so multi-GPU is a later option. |

## Build rules
- Resolve versions and download sources where there is internet; **build on a GPU node**: configure-time test
  programs that link CUDA/HIP need the GPU driver.
- GPU runtime: `SMA_GPU_BACKEND=cuda|hip` (machine env.sh). The drivers' few runtime calls go through
  `drivers/common/sma_gpu.hpp`; GPU-rule lists that differ by runtime are keyed by backend in
  `sma/gpu_support.yaml`; one `spack/spack.yaml.in` for every machine, its GPU variants filled per backend
  (`BACKEND_SPECS` in `sma/spackenv.py`: same vendor TPLs on both sides).
- Spack does not expand environment variables in external paths: `sma build` writes them in from the
  loaded modules (`machines/<name>/packages.yaml.in`).
- Drivers keep their RPATH and are configured from scratch on every build (library install paths change).
