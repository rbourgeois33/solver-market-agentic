# Design

## Goal
Given a matrix, an rhs and campaign constraints, an agent (Claude or another CLI agent) tunes Krylov + AMG
(MueLu, BoomerAMG, GAMG) on GPU libraries built on the target machine, under a budget of N configurations,
logging its reasoning. Matrices can come from a public dataset (Hugging Face): matrices added by hand, results published with `sma dataset add-study` + `push`.

## Principles
- **Tune for the hardware you run on**: libraries are built on the benchmark node, configurations are measured there.
- **GPU only, portable libraries only**: Trilinos (Tpetra stack; Epetra is deprecated), hypre, PETSc.
- **Native parameters**: decks use each library's documented parameter names; nothing is abstracted or renamed.
- **The matrix is read once**: drivers are persistent servers; the disk read is paid once per library switch.
- **Budget and record are enforced by the tools**, not by the agent's good will.
- **Application-, machine- and user-agnostic**: no application logic (blocks get generic names, the deck names
  them); everything machine-specific is in `machines/<name>/`; nothing user-specific in the repository.

## Campaign parameters
Budget, tolerance, solves per setup, memory limit, the library / Krylov / AMG families: options of
`sma campaign` (defaults: `sma campaign --help`, docs/usage.md).

## Decisions
| topic | decision |
|---|---|
| Objective | runtime: cost = (t_setup + k t_solve)/k; k = 0 means t_solve only. Memory is a constraint only. |
| Validity and measurement | below, "How a configuration is measured": true relative residual recomputed on the host for every timed solve, warm-ups, S timed setups, N timed solves, medians, the same timing windows for every library; setup repeated only when it is in the cost. |
| Parameters | every parameter the installed library documents is accepted; catalogue from the library itself (`sma params`), enriched from the sources of the built version (`sma/srcscan.py`): allowed values of string parameters, declared keys no code reads (flagged "no effect"), keys read but not declared ("source-only"). |
| GPU only | values that run on the host are refused before running (not charged), checked on the effective options; the coarsest-level solve is exempt; host setup steps are allowed only when the setup is not measured (k = 0). Rules and evidence in `sma/gpu_support.yaml`, unknown = allowed. Details: docs/decks.md, "GPU only". |
| Do not try | a plain list of values refused without justification (the reasons came from our own runs; the prompt and the tools carry no results of earlier campaigns), in `gpu_support.yaml`. No anti-cheat: the agent can read other campaigns in `$SMA_WORK` (accepted). No runtime host/device-traffic check. |
| Half precision | MueLu `"half precision"` implemented in the driver (float A + float hierarchy + double/float wrapper in the double Belos solve), the way the Stratimikos adapter does it (`CreateTpetraPreconditioner` ignores the key). |
| Blocks | fields numbered one after the other: the analysis proposes contiguous row blocks (generic names b0, b1, ...); a deck may give a `split:` and use native block preconditioners: PETSc fieldsplit, hypre additive block-Jacobi (one BoomerAMG per block, in the driver), MueLu through Teko. |
| Commands | one command, `sma`: subcommands for people (campaign, dataset, prepare, build, worker) and the toolbox the agent uses (run, status, params, ...). |
| Dataset | public matrices on Hugging Face (CC-BY-4.0, docs/dataset.md): binary + mtx.gz + info, and optional decks (e.g. the application's own solver per GPU vendor). Maintained by hand; sma only downloads (`sma dataset get NAME`, sha256-checked). A campaign never writes to it. |
| Hierarchy visibility | every result has the rows/nnz of each level (all three libraries); `runs/<id>/lib.log` keeps the library's own output of that run. |
| Ordering | the system is benchmarked in the application's ordering: no reordering (RCM etc.), since the application solves in its own ordering. |
| Agent shell | `sma shell 'SCRIPT'`: shell scripts (loops, sed, python) run under bubblewrap, writable only in the campaign's `decks/` and `work/`, no network; the record stays read-only. (Claude Code's own sandbox needs socat, which clusters often lack.) |
| Krylov | each library uses its own (Belos, hypre ParCSR solvers, KSP). |
| Drivers | 3 C++ servers (`drivers/`): load matrix once, serve requests over stdin, write result JSON. |
| Matrix format | own raw binary CSR (128-byte header, 64-byte aligned arrays: int64 rowptr, int32/64 colind, float64 values); converters from .mtx and PETSc binary. |
| Decks | YAML: `lib`, `solver`, `solver_params`, `precond_params`, `backend_params` (+ `split`, `blocks`, `comment`), native names; the few defaults the tools set are listed in docs/decks.md. Translated by `sma/deck.py` into ParameterList XML (MueLu), option strings (PETSc), setter lines (hypre). |
| Worker | python dispatcher on the GPU node; exactly one driver alive at a time (it owns the GPU during a measurement); each driver is its own 1-rank job step. Switching library reloads the matrix from the binary file. |
| Cluster mode | orchestrator + agent on the login node (compute nodes are often offline); worker = Slurm job on an exclusive GPU node, fed by a queue directory on the shared filesystem. Every job goes through `sma/slurm.py` and the machine's `cpu.slurm` / `gpu.slurm`; the account comes from `SBATCH_ACCOUNT`, logs go to `$SMA_WORK/logs`. Each job prints its exit code as the last line of its log, so the outcome is known without Slurm accounting (`sacct`). |
| Local mode | same worker as a local process. |
| No orphan GPU job | the worker stops on a STOP file, on an idle timeout, and at its Slurm time limit; the orchestrator writes STOP and cancels the job when the agent exits for any reason. |
| Budget | `sma run` is the only way to benchmark; each run needs `--why`; refused once the budget is spent. A configuration that ran is charged even if it failed; infrastructure failures (driver cannot start, worker down) are journaled with `charged: false`. The driver is restarted after any library error (a PETSc error or device OOM can leave state that hangs or breaks the next runs). |
| Record | `journal.jsonl` (deck, hypothesis, full result per configuration, node exclusive/shared, GPU driver, versions + spack hashes of the libraries and GPU toolkit (CUDA or HIP) from `$SMA_WORK/env/stack.json`, sma commit), `runs/<id>/`, agent's `reasoning.md`, agent transcripts. |
| Agent launch | `sma campaign`: `--agent claude` runs `claude -p` (model = `--model`) with `prompts/agent.md` filled in, in the campaign directory, permission mode dontAsk + generated settings, no user settings; `--agent codex` runs `codex exec --json` (sandbox workspace-write, its own CODEX_HOME per campaign; written from Codex's sources, not yet run); `--agent cmd:'<template>'` for any other CLI agent. `--no-agent` only creates the campaign (configurations run by hand). |
| Agent permissions | Claude Code settings written per campaign (`sma/campaign.py`, `settings`), or for Codex a config.toml + rules file in `$SMA_WORK/codex-home/<campaign>-<hash>` (`write_codex_home`); what they allow: below, "What the agent may do". Read-only shell commands are allowlisted by prefix, so no command that takes an output-file argument is on the list (`sort -o`, `uniq IN OUT` would bypass the Edit rules that protect the record); those run in `sma shell`. Codex: its sandbox confines shell writes to the campaign directory (no network), rules run `sma` and the Slurm/GPU queries outside it and forbid the people-only subcommands; the record inside the directory is not protected (warned at start). A `cmd:` agent gets no such limits (warned at start). |
| Live status | `sma campaign` prints one line per thinking spell, tool call (full command) and run (with its journal result), plus a live line refreshed every 0.5 s (with the worker job's phase while a run waits), read from the agent's transcript (Claude Code stream-json or Codex JSON events), the queue files and the journal, no Slurm query (`sma/status.py`); the same lines and run phases go to orchestrator.log. |
| Job targets | commands that submit a CPU job (`prepare`, `build --drivers`) take `--on cpu\|gpu` (the machine's cpu.slurm or gpu.slurm) and `--partition NAME`; partition names stay in the machine profile. Node shapes that vary inside one machine (Adastra MI250X / MI300A) come from `SMA_SBATCH_CPU/GPU/BUILD` in env.sh. |
| Sessions | relaunched until: `DONE` (agent's early stop, with its reason), budget spent (+ a summary-only session if needed), 2 consecutive sessions without a run, or `--max-sessions`. Transcripts kept. |
| Worker on demand | started by the orchestrator when a request is pending and no worker is alive; exits after `--idle-timeout` (10 min); each job ≤ `--worker-time`. `sma run` waits for it under the orchestrator. Stopped at the end in all cases. |
| Final outputs | `index.md`, `report.png` (log evolution), `report.md` (ranking, failures, every configuration linked to `runs/<id>/`), `best.yaml`, `reasoning.md` (final summary), `suggestions.md`, `transcripts/`. |
| Record of the agent | `reasoning.md` in a fixed structure: analysis, plan, per batch hypotheses -> runs -> results -> conclusions, final summary. |
| Build | spack environment `spack/spack.yaml.in`, pinned versions, overlay repo `spack/repo` (subclasses of spack's builtin recipes: newer versions, minimal changes). The agent does not edit the build: it may write suggestions, which we implement (the recipe converges over time). |
| Versions | hypre 3.2.1, PETSc 3.26.1 (+kokkos), Trilinos 17.3.0 (Tpetra, MueLu, Belos, Ifpack2, Amesos2 with KLU2 + Tacho (GPU direct solver, overlay variant `+tacho`), Teko, Stratimikos, Thyra; +cusparse or rocSPARSE, +float), Kokkos / Kokkos Kernels 5.2.2. |
| BLAS/LAPACK | netlib-lapack (only CPU-side small dense work). |
| GPUs | 1 GPU / 1 MPI rank in v1; drivers use distributed objects so multi-GPU is a later option. |

## Build rules
- `sma build`, typed on a login node: Spack bootstrap (here), concretize (CPU job: the compute nodes' module
  paths), download the sources (here), install + drivers + catalogues (GPU job: configure-time test programs
  that link CUDA/HIP need the GPU driver). Compute nodes never need internet; only the login node does.
- One `SMA_WORK` per machine and GPU type: the rendered spack.yaml records them, and a mismatch is refused.
- GPU runtime: `SMA_GPU_BACKEND=cuda|hip` (machine env.sh). The drivers' few runtime calls go through
  `drivers/common/sma_gpu.hpp`; GPU-rule lists that differ by runtime are keyed by backend in
  `sma/gpu_support.yaml`; one `spack/spack.yaml.in` for every machine, its GPU variants filled per backend
  (`BACKEND_SPECS` in `sma/spackenv.py`: same vendor TPLs on both sides).
- Spack does not expand environment variables in external paths: `sma build` writes them in from the
  loaded modules (`machines/<name>/packages.yaml.in`).
- Drivers keep their RPATH and are configured from scratch on every build (library install paths change).

```
            login node                                    GPU node (Slurm job, or local)
 ┌──────────────────────────────┐               ┌─────────────────────────────────────────┐
 │ agent (Claude Code)          │               │ worker (sma/worker/dispatcher.py)       │
 │   reads docs + lib sources   │   queue dir   │   one driver server alive at a time:    │
 │   writes decks (YAML)        │  (shared FS)  │   sma_muelu | sma_hypre | sma_petsc     │
 │   sma run deck --why ────────┼──requests────►│   matrix read + uploaded ONCE,          │
 │   ◄── result (cost, its, ...)┼───results─────┼── then serves many configurations      │
 │ journal.jsonl, reasoning.md  │               │                                         │
 └──────────────────────────────┘               └─────────────────────────────────────────┘
```

## How a configuration is measured

The driver keeps the matrix on the GPU across configurations. For each one:

- **W warm-up** cycles (setup + solve + release), not timed (default W = 5): process-wide first-call costs
  (CUDA context, library handles, memory pools, JIT) are paid there;
- **S timed setups**, then **N timed solves** from x0 = 0 on the last one (defaults: S = 1 when K = 0,
  else 5; N = 10). The **median** is used.
- **cost** = (t_setup_eff + K t_solve) / K, or t_solve when K = 0.
- **valid** = the true relative residual ‖b − Ax‖/‖b‖, recomputed on the host from the original matrix, is
  ≤ tol for every timed solve, and the peak GPU memory (sampled every `mem_sample_us`, default 1 ms) is ≤ the
  limit.

### Timing contract (every driver)

The comparison is only fair if the three drivers time the same work. `drivers/common/sma_common.hpp`
(`measure()`, `fill_result()`) holds the protocol; each driver follows these windows:

- **Setup**: from the operator already on the device to a preconditioner (and Krylov object) ready to
  apply. The device is fenced before and after. Nothing is applied inside it: no library-specific "finish
  the lazy setup" call.
- **Solve**: from (b, x0 = 0) to x. The initial residual and every per-solve preparation the library does
  are inside (hypre's and PETSc's Solve compute r0 internally; for MueLu, Belos `setProblem()` / `reset()`
  are inside the timer). Only zeroing x is outside. The device is fenced before and after.
- **Deferred setup**: libraries defer part of their setup to the first application (PETSc PCMG/GAMG
  smoothers, Teko, first-apply allocations). The first timed solve after the setup is therefore reported
  apart (`t_solve_first`); `t_solve_median/min/max` are over solves 2..N, and the excess
  `max(0, t_solve_first − t_solve_median)` is charged to the setup: `t_setup_eff`. The cost uses
  `t_setup_eff`.

Every run records the node (exclusive or shared), the GPU driver, and the version and Spack hash of each
library and of the GPU toolkit (CUDA or HIP).

## What the agent may do

It runs `sma` (except `campaign`, `dataset`, `build`, `prepare`, `catalog`, `worker start/stop`),
read-only shell commands, and Slurm queries (or `nvidia-smi` / `rocm-smi` locally). It reads the campaign, the
repository, and the installed libraries and their sources, and may fetch the libraries' documentation
sites. It writes only in the campaign directory, never in the record (`journal.jsonl`, `runs/`, `queue/`).
Loops, `sed`, `python` and the like run inside `sma shell`, where only `decks/` and `work/` are writable.
It cannot change the build; it proposes changes in `suggestions.md`.

It is not kept away from earlier results: it can read other campaigns in `$SMA_WORK` and the dataset (with `cat`, or in `sma shell`). This is accepted: there is no anti-cheat, and the prompt itself carries no results.

These limits are Claude Code settings (`DIR/.claude/settings.json`). With Codex (`--agent codex`) they are a Codex
config and rules file in the campaign's own CODEX_HOME (`$SMA_WORK/codex-home/<campaign>-<hash>`), with one
difference: the agent's shell writes only in the campaign directory, but Codex cannot make the record inside it
read-only. Another agent CLI can be used (`--agent cmd:'mycli --prompt-file {prompt_file}'`), but it then runs
with your full user rights.

## Layout

```
bin/             sma (the command, runnable from the checkout)
prompts/         agent.md: the agent's instructions (filled in per campaign)
sma/             Python package
  cli.py           the sma command                        campaign.py  sma campaign (agent sessions, worker on demand)
  campaign_state.py budget, journal, cost, one run        deck.py      deck validation, families, translation
  gpu.py, gpu_support.yaml  GPU-only rules                convert.py, csr_io.py  matrix files -> binary CSR
  analyze.py       matrix properties, blocks, hints       catalog.py, srcscan.py parameter catalogues
  report.py        chart + table                          dataset.py, dataset_cli.py  sma dataset get
  status.py        the live status line of sma campaign   shell.py     sma shell (bubblewrap)
  derive.py        sma derive                             runview.py   sma runs / show
  logdigest.py     sma log
  build.py, spackenv.py, slurm.py  build, jobs            worker/      dispatcher (GPU node) + start/stop/status
drivers/         C++ benchmark servers: common/ (CSR reader, timers, memory sampler, true residual, JSON),
                 hypre/, petsc/, muelu/ (built by drivers/build.sh)
spack/           spack.yaml.in (pinned versions) + overlay repo (versions newer than Spack's builtin recipes)
machines/        per machine: env.sh, packages.yaml.in, cpu.slurm, gpu.slurm (docs/machines.md)
decks/examples/  example decks per library
docs/            usage.md, design.md (this), decks.md (deck reference, GPU rules), dataset.md,
                 machines.md, references.md
tests/           pytest (CPU only)
```
