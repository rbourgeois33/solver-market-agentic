# solver-market-agentic

An AI agent **chooses and tunes GPU algebraic multigrid** (Krylov + AMG preconditioner) for one linear
system, **on the machine where it will run**. You give it a matrix and a budget of configurations; it
benchmarks configurations one by one on a GPU node, writes why it tried each one, and gives you the
fastest valid one.

| library | AMG | Krylov | GPU backend |
|---|---|---|---|
| Trilinos 17.3 (Tpetra) | MueLu: aggregation (SA, emin, ...); Teko block preconditioners | Belos (CG, GMRES, ...) | Kokkos 5.2 + cuSPARSE |
| hypre 3.2.1 | BoomerAMG: classical C/F splitting | PCG, GMRES, FlexGMRES, LGMRES, COGMRES, BiCGSTAB | CUDA (device memory) |
| PETSc 3.26.1 | GAMG (aggregation or classical), BoomerAMG through PCHYPRE, fieldsplit | KSP (cg, gmres, ...) | aijkokkos / aijcusparse |

Only GPU options are explored ([GPU-only rules](#gpu-only-rules)). Results can be shared in a public
dataset of matrices and configurations ([below](#the-public-dataset)). Design decisions: [docs/design.md](docs/design.md).

Two commands: **`sma`** for you (`sma campaign`, `sma dataset`) and **`sma-tools`**, the agent's toolbox,
which you can use by hand too. Every command has `--help`.

---

## Install (once per machine)

Needs: a Slurm cluster with NVIDIA GPU nodes (or a GPU workstation: `--mode local` everywhere), git,
Python >= 3.10 with numpy, scipy, pyyaml and matplotlib, and for the agent the
[Claude Code](https://claude.com/claude-code) CLI (`claude`), logged in, on the node where you run `sma campaign`.

```bash
git clone git@github.com:rbourgeois33/solver-market-agentic.git && cd solver-market-agentic
export SMA_WORK=/a/large/directory/sma-work     # every generated file: spack, builds, data, campaigns
git clone --depth 1 -b v1.2.2 https://github.com/spack/spack $SMA_WORK/spack
export SBATCH_ACCOUNT=<your Slurm account>       # if your site needs one (also before each later session)
source machines/jean-zay/env.sh                  # your machine's profile (see "Another machine" below)
sma-tools build                                  # ~1-2 h: libraries, drivers, parameter catalogues
```
`sma-tools build` runs a CPU job (concretize, fetch the sources), then a GPU job (spack install, the three
drivers, the parameter catalogues), waits for both and prints the end of their logs (`$SMA_WORK/logs`).
Spack reuses what is installed, so re-running it is cheap. `sma-tools build --drivers` rebuilds only the drivers.

**Every new shell:** `export SBATCH_ACCOUNT=...` if needed, then `source machines/<machine>/env.sh` from the
repository root.

### Another machine

A machine profile is a directory `machines/<name>/` with four files; copy `machines/jean-zay/` and edit:

| file | what |
|---|---|
| `env.sh` | modules (gcc, CUDA, CUDA-aware MPI, cmake, python), `SMA_MACHINE=<name>`, `SMA_WORK`, `SMA_CUDA_ARCH` (e.g. 90 for H100), `SMA_DRIVER_LAUNCHER` (how a driver starts inside a GPU job, e.g. `srun --ntasks=1 ...`), the compiler/CUDA/MPI/cmake prefixes for spack, spack's `setup-env.sh` |
| `packages.yaml.in` | spack externals (compiler, CUDA, MPI, cmake), with `@GCC_PREFIX@`-style placeholders |
| `cpu.slurm` | header of a CPU job with internet access (`#SBATCH` partition, cores, time), then `source machines/<name>/env.sh; "$@"` |
| `gpu.slurm` | header of a one-GPU job (constraint, QoS, `--gres=gpu:1`), then `source machines/<name>/env.sh; "$@"` |

Nothing else in the repository depends on the machine or the user.

---

## Quick start

```bash
source machines/jean-zay/env.sh

# 1. A system: your matrix (CPU job: binary conversion + analysis), or one from the public dataset
sma-tools prepare my_matrix.mtx --out $SMA_WORK/data/mysys       # --rhs ones (default) | zeros | FILE
sma dataset get trust_vef_P0P1_2827009                             # -> $SMA_WORK/data/trust_vef_P0P1_2827009

# 2. A campaign: run it inside tmux (it lasts minutes to hours and stops if the terminal closes)
tmux new -s sma
sma campaign $SMA_WORK/campaigns/mysys --system $SMA_WORK/data/mysys --budget 40 --tol 1e-8
```
Matrix files: MatrixMarket (`.mtx`) or PETSc binary (32/64-bit indices). That is all: `sma campaign` starts
the agent, starts a GPU worker job when the agent submits its first configuration, relaunches the agent if
a session ends early, stops the worker at the end, and writes the final report.

### `sma campaign` options

| option | default | what |
|---|---|---|
| `--system DIR` | (required for a new campaign) | the system directory |
| `--budget N` | 100 | max configurations (1 run = 1 unit); the agent may stop earlier (`DONE`) |
| `--tol T` | 1e-8 | target **true** relative residual ‖b − Ax‖/‖b‖ |
| `--solves-per-setup K` | 0 | cost = (t_setup + K t_solve) / K; 0 = solve time only |
| `--libs` | hypre,muelu,petsc | libraries the agent may use |
| `--krylov` | cg,gmres,bicgstab | Krylov families (cg = methods for symmetric matrices) |
| `--amg` | classical,aggregation | AMG families |
| `--mem-limit-gb G` | GPU capacity | peak GPU memory limit |
| `--agent` | claude | `claude` (Claude Code CLI), or `cmd:'mycli --prompt-file {prompt_file}'` ({prompt_file}, {workdir}, {model}) |
| `--model M` | the agent's default | e.g. `claude-opus-5-5` |
| `--no-exclusive` | exclusive node | share the GPU node: cheaper, noisier timings (tests) |
| `--mode local` | slurm | the worker runs on this machine (a GPU workstation) |
| `--note "..."` | | added to the agent's prompt in every session, e.g. a target to beat (kept on resume) |
| `--worker-time` / `--idle-timeout` | 02:00:00 / 600 s | each worker job's time limit / exit after this idle time (it is restarted on demand) |
| `--setup-repeats`, `--solve-repeats`, `--warmup` | 1 (5 if K > 0), 10, 1 | measurement repetitions |
| `--max-sessions` | 20 | max agent sessions |

For reference: a 40-run campaign on a 2.6M-row matrix took ~17 min of agent time and ~10 min of GPU.

### Follow, stop, resume

```bash
C=$SMA_WORK/campaigns/mysys
tail -f $C/orchestrator.log          # sessions, worker start/stop, end reason
sma-tools status --campaign $C       # budget used, best so far
less $C/reasoning.md                 # the agent's hypotheses and conclusions
sma-tools report --campaign $C       # refresh report.png / report.md
squeue --me                          # the worker job (sma-worker)
```
- **Stop**: Ctrl-C in the tmux window. The agent and the worker job are always stopped with it.
- **Resume**: the same `sma campaign DIR ...` command. The parameters come from `DIR/campaign.json`
  (other campaign options are ignored, with a message), except `--budget`, which you may raise to continue.
  Repeat the run options (`--model`, `--no-exclusive`, `--agent`). An agent that wrote `DONE` has finished:
  delete `DONE` to continue.

### Results

Open `$C/index.md`: it links everything.

| file | content |
|---|---|
| `best.yaml` | the fastest valid configuration (a deck you can re-run) |
| `report.png` | cost of every configuration in submission order, per library, best-so-far line |
| `report.md` | best per library, ranked table, failures with their reason, every configuration |
| `reasoning.md` | analysis, plan, hypotheses -> runs -> conclusions, final summary |
| `suggestions.md` | what the agent would change in the build (versions, variants, patches) |
| `runs/<id>/` | one configuration: `deck.yaml`, native inputs, `result.json` (timings, iterations, residual, memory, rows/nnz per level), `lib.log` (the library's own output) |
| `journal.jsonl` | the raw record (deck, hypothesis, full result per configuration) |
| `transcripts/` | the agent sessions |

---

## The public dataset

Matrices, every configuration benchmarked on them per GPU, and the best one:
<https://huggingface.co/datasets/moletteremi/solver-market-agentic-database> (CC-BY-4.0). Details: [docs/dataset.md](docs/dataset.md).

```bash
sma dataset pull                     # the tables, card and matrix info -> $SMA_WORK/dataset (no matrix files)
sma dataset get NAME                 # one matrix -> $SMA_WORK/data/NAME, ready for sma campaign

# add your matrix and your results, then publish
sma dataset add-matrix my_matrix.mtx --name my_case_1M --origin "my code, 3D pressure Poisson, P1 FEM"
sma campaign $SMA_WORK/campaigns/my_case_1M --system $SMA_WORK/data/my_case_1M --budget 40
sma dataset add-campaign $SMA_WORK/campaigns/my_case_1M
sma dataset publish                  # needs a write token: hf auth login (once)
```
`--repo OWNER/NAME` (or `SMA_HF_REPO`) works with another dataset repository. `publish` refuses to
upload if the repository holds matrices or runs your local copy lacks (`sma dataset pull` first), or if a
published file contains a local path.

---

## Running a campaign by hand (no agent)

The agent uses exactly these tools; you can too.

```bash
C=$SMA_WORK/campaigns/byhand
sma-tools campaign-init $C --system $SMA_WORK/data/mysys --budget 20 --tol 1e-8
export SMA_CAMPAIGN=$C                         # or --campaign $C on every command
sma-tools worker start                         # exclusive GPU node (--no-exclusive: shared)
sma-tools run decks/examples/muelu/cg_sa_cheby.yaml --why "baseline: SA + Chebyshev"
sma-tools status
sma-tools worker stop                          # it also exits after 10 idle minutes
```

| command | what |
|---|---|
| `sma-tools run DECK --why "..."` | benchmark one deck (1 unit of budget); prints the result, with the hierarchy per level |
| `sma-tools params LIB [--grep RE] [--section S] [--full] [--all]` | every parameter LIB accepts, from the installed library: type, default, doc, allowed values with their GPU status |
| `sma-tools params LIB --gpu` | the GPU rules with their evidence, host setup options, the do-not-try list |
| `sma-tools gpu-check DECK` | GPU status of every value of a deck and whether it would be refused (no run) |
| `sma-tools split-stats SYSTEM --at ROW` | exact statistics of a split into contiguous row blocks |
| `sma-tools shell 'SCRIPT'` | a shell script confined to the campaign's `decks/` and `work/` (e.g. generate variants in a loop) |
| `sma-tools status` / `report` | budget and best so far / chart + ranked table |
| `sma-tools worker start\|stop\|status` | the GPU worker job |
| `sma-tools prepare`, `build`, `catalog` | a system from a matrix file / the build / the parameter catalogues |

---

## Decks

A deck is one configuration in YAML, in **each library's own parameter names**; full reference and the
defaults the tools set: [docs/decks.md](docs/decks.md); examples: [decks/examples](decks/examples).

```yaml
lib: petsc
solver: cg
solver_params: {ksp_max_it: 1000, ksp_norm_type: unpreconditioned}
precond_params: {pc_type: gamg, mg_levels_ksp_type: chebyshev, mg_levels_pc_type: jacobi}
backend_params: {mat_type: aijcusparse, vec_type: cuda}
```

## GPU-only rules

Checked by `sma-tools run` before running; refused decks are **not charged**. Rules and evidence:
`sma/gpu_support.yaml` (`sma-tools params LIB --gpu`).

- Values that run on the host are refused, defaults included (e.g. MueLu's default smoother, Symmetric
  Gauss-Seidel). Values with no rule are allowed. The coarsest-level solve is exempt.
- Setup steps on the host: **allowed when the setup is not measured (k = 0), refused when it is (k > 0)**.
- Combinations the library rejects or crashes on are refused, with the reason; a short do-not-try list too.

## How a configuration is measured

The driver keeps the matrix on the GPU across configurations. For each one:

- **warm-up** setup + solve (not timed: first-touch allocations, memory pools, JIT, eigenvalue estimates);
- **S timed setups** (only the last is kept), then **N timed solves** from x0 = 0 on it. Defaults: k = 0 ->
  S = 1, N = 10; k > 0 -> S = 5, N = 10. The device is synchronized before each timer stops.
- min / median / max of setups and solves are reported; the **median** is used.
- **cost** = (t_setup + k t_solve) / k; k = 0 means the solve time only.
- in `result.json`: `converged` = the **true** relative residual ‖b − Ax‖/‖b‖, recomputed on the host from
  the original matrix, is ≤ tol for every timed solve; `lib_converged` = the library's own stopping test said so.
  In the journal, **`valid`** = `converged` and peak GPU memory (sampled every ~1 ms) ≤ the limit.

## How a campaign works

```
            login node                                    GPU node (Slurm job, or local)
 ┌──────────────────────────────┐               ┌─────────────────────────────────────────┐
 │ agent (Claude / other CLI)   │               │ worker (sma/worker/dispatcher.py)       │
 │   reads docs + lib sources   │   queue dir   │   one driver server alive at a time:    │
 │   writes decks (YAML)        │  (shared FS)  │   sma_muelu | sma_hypre | sma_petsc     │
 │   sma-tools run deck --why ──┼──requests────►│   matrix read + uploaded ONCE,          │
 │   ◄── result (cost, its, ...)┼───results─────┼── then serves many configurations      │
 │ journal.jsonl, reasoning.md  │               │                                         │
 └──────────────────────────────┘               └─────────────────────────────────────────┘
```

`sma campaign` writes the agent's prompt (`prompts/agent.md`, filled in) and permissions
(`.claude/settings.json`), then runs agent sessions until the agent writes `DONE`, the budget is spent, or
2 sessions in a row make no run.

What the agent may do: run `sma-tools` (not `worker start/stop`, `campaign-init`, `prepare`, `build`,
`catalog`); read-only shell commands (`cd`, `cat`, `grep`, ... chainable), anything else inside
`sma-tools shell`; Slurm queries (cluster) or `nvidia-smi` (local); read the campaign, the repository, the
installed libraries and their sources; write only in the campaign directory (never the record:
`journal.jsonl`, `runs/`, `queue/`); fetch the libraries' documentation sites. It cannot change the build:
proposals go to `suggestions.md`.

## Troubleshooting

| symptom | what to do |
|---|---|
| `spack not found` | install spack (see Install), then `source machines/<machine>/env.sh` |
| `no catalogue for ...` | `sma-tools build` |
| a run says a driver cannot start | `$C/queue/drivers/<lib>.stderr.log`; rebuild the drivers: `sma-tools build --drivers` |
| the campaign waits before the first run | the worker job is queued: `squeue --me` (the REASON column says why) |
| `sbatch failed: ... account` | `export SBATCH_ACCOUNT=<your account>` |
| a deck is "refused (not charged)" | `sma-tools gpu-check DECK` says which value and why |
| `--campaign DIR (or export SMA_CAMPAIGN=DIR) is required` | add `--campaign $C` or `export SMA_CAMPAIGN=$C` |

## Layout

```
bin/             sma (campaign, dataset), sma-tools (toolbox)
prompts/         agent.md: the agent's instructions (filled in per campaign)
sma/             Python package
  campaign.py      sma campaign (agent sessions, worker on demand)   main.py      the sma command
  campaign_state.py budget, journal, cost, one run                   cli.py       sma-tools
  deck.py          deck validation, families, translation            gpu.py       GPU-only rules (gpu_support.yaml)
  convert.py, csr_io.py  matrix files -> binary CSR                  analyze.py   matrix properties, blocks, hints
  catalog.py, srcscan.py parameter catalogues                        report.py    chart + table
  dataset.py, dataset_cli.py   the public dataset (sma dataset)      build.py, spackenv.py, slurm.py  build, jobs
  worker/          dispatcher (GPU node) + start/stop/status
drivers/         C++ bench servers: common/ (CSR reader, timers, memory sampler, true residual, JSON),
                 hypre/, petsc/, muelu/ (built by drivers/build.sh)
spack/           spack.yaml.in (pinned versions) + overlay repo (versions newer than spack's builtin recipes)
machines/        per machine: env.sh, packages.yaml.in, cpu.slurm, gpu.slurm
decks/examples/  example decks per library
docs/            design.md (decisions), decks.md (deck reference), dataset.md, references.md (parameter docs)
tests/           pytest (CPU only)
```
