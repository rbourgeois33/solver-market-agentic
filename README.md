# solver-market-agentic

Give it a sparse linear system `Ax = b`. An AI agent then searches for the fastest **GPU** solver for it,
made of a Krylov method and an algebraic multigrid (AMG) preconditioner, among three libraries built on
your machine. It benchmarks one configuration at a time on a GPU node, writes down why it tried each one,
and hands you the fastest configuration that meets your tolerance.

| library | AMG | Krylov methods | GPU backend |
|---|---|---|---|
| Trilinos 17.3 (Tpetra) | MueLu (smoothed aggregation, ...), Teko block preconditioners | Belos (CG, GMRES, ...) | Kokkos 5.2 + cuSPARSE / rocSPARSE |
| hypre 3.2.1 | BoomerAMG (classical C/F splitting) | PCG, GMRES, FlexGMRES, LGMRES, COGMRES, BiCGSTAB | CUDA / HIP |
| PETSc 3.26.1 | GAMG, BoomerAMG through PCHYPRE, fieldsplit | KSP (cg, gmres, ...) | aijkokkos / aijcusparse / aijhipsparse |

## What you get

An example: the public matrix `trust_vef_P0_2592000` (2.6M rows, 2D diffusion, SPD), MueLu only,
tolerance 1e-8 on the true relative residual, one H100 (shared node).

![cost of each configuration in submission order, with the best so far](docs/img/example-report.png)

- The agent's first configuration (CG + smoothed aggregation + Chebyshev, close to
  [decks/examples/muelu/cg_sa_cheby.yaml](decks/examples/muelu/cg_sa_cheby.yaml)) took **28.4 ms** per solve.
- After 75 configurations (32 minutes), the best one takes **17.05 ms**: a half-precision hierarchy, Jacobi
  smoothing, single-reduction Block CG, and three over-relaxed sweeps on the third level, which the agent
  found was limiting convergence.
- Next to the chart you get the best configuration as a runnable file (`best.yaml`), a ranked table, and the
  agent's notes. An excerpt of those notes:

  > The key insight: convergence was limited by the coarse correction. L1 has 24 nnz/row, so its
  > aggregates are huge (21x coarsening) and L2 is a crude space. Extra smoothing on the tiny L2 cut its
  > from 23 to 20 (an exact L2 solve only reaches 19).

What this example does not show: how the agent compares with library defaults or with a non-LLM search
(see [Limitations](#limitations)).

## Requirements

- A Linux cluster with **Slurm** and **NVIDIA or AMD GPU** nodes, a filesystem shared between the login and
  compute nodes, and internet access somewhere (a CPU partition or the login node, to download sources). A single GPU workstation
  also works (`--mode local`).
- **gcc, CUDA or ROCm, a GPU-aware MPI, cmake** (as modules or system packages), **git**, **Python >= 3.10** with
  numpy, scipy, pyyaml and matplotlib, and **bubblewrap** (`bwrap`, for the agent's confined shell).
- **[Claude Code](https://claude.com/claude-code)** (`claude`), logged in, on the node where you start
  campaigns.
- Time: about 1-2 h of build, once per machine. A campaign takes minutes to hours of agent time and GPU
  time (example above: 75 configurations in 32 minutes).

## Install (once per machine)

```bash
git clone git@github.com:rbourgeois33/solver-market-agentic.git && cd solver-market-agentic
export SMA_WORK=/a/large/directory/sma-work     # everything the tools generate goes here
git clone --depth 1 -b v1.2.2 https://github.com/spack/spack $SMA_WORK/spack
export SBATCH_ACCOUNT=<your Slurm account>       # if you have several (Slurm reads it from the environment)
source machines/jean-zay/env.sh                  # your machine's profile: see "Another machine"
sma build                                        # about 1-2 h
```

`sma build` submits a CPU job (resolve versions, download sources), then a GPU job (build the libraries,
the three benchmark drivers and the parameter catalogues). It waits for both and prints the end of their
logs (in `$SMA_WORK/logs`). Spack reuses what is already installed, so running it again is cheap.
`sma build --drivers` rebuilds only the drivers.

In every new shell: `export SBATCH_ACCOUNT=...` if needed, then `source machines/<machine>/env.sh` from the
repository root.

## First campaign

```bash
# 1. A system: a built-in test matrix, your own matrix, or one from the public dataset
sma prepare poisson3d:64 --out $SMA_WORK/data/poisson64       # 262k unknowns, takes seconds
sma prepare my_matrix.mtx --out $SMA_WORK/data/mysys           # MatrixMarket or PETSc binary; --rhs FILE
#    (a singular A with an incompatible b: b is projected onto range(A), with a WARNING; --no-project-rhs
#     keeps it; see docs/decks.md, "Singular systems")
sma dataset get trust_vef_P0_2592000                           # -> $SMA_WORK/data/trust_vef_P0_2592000

# 2. A campaign. Run it inside tmux: it lasts minutes to hours and stops if the terminal closes.
tmux new -s sma
sma campaign $SMA_WORK/campaigns/poisson64 --system $SMA_WORK/data/poisson64 --budget 10
```

`sma prepare` converts the matrix to a binary format and analyses it (symmetry, signs, row sums, block
structure). The right-hand side is all ones unless you give `--rhs FILE`. The system is written to the
`--out` directory, which is what you pass to `sma campaign --system`.

Where it runs: by default in a CPU job (the machine's `cpu.slurm`) and waits for it. `--on gpu` uses a GPU job
instead (`gpu.slurm`: one GPU, shared node), e.g. when the CPU partition is busy; `--partition NAME`
overrides the partition of that job script; `--mode local` runs it here (fine for small matrices). The same
options exist for `sma build --drivers` and `sma dataset add-matrix`.

`sma campaign` starts the agent, starts a GPU worker job when the agent submits its first configuration,
relaunches the agent if a session ends early, stops the worker at the end and writes the final report.

Main options (all of them, with their defaults: `sma campaign --help`):

| option | default | meaning |
|---|---|---|
| `--budget N` | 100 | maximum number of configurations; the agent may stop earlier |
| `--tol T` | 1e-8 | target **true** relative residual ‖b − Ax‖/‖b‖ |
| `--solves-per-setup K` | 0 | cost = (t_setup + K t_solve) / K; 0 means solve time only |
| `--libs`, `--krylov`, `--amg` | all | restrict the libraries (hypre, muelu, petsc), Krylov families (cg, gmres, bicgstab), AMG families (classical, aggregation) |
| `--mem-limit-gb G` | GPU capacity | peak GPU memory a valid configuration may use |
| `--note "..."` | | a message added to the agent's instructions, e.g. a target to beat |
| `--model M` | Claude Code's default | e.g. `claude-opus-5-5` |
| `--mode local` | slurm | run the worker on this machine (a GPU workstation) |
| `--no-exclusive` | exclusive node | share the GPU node: cheaper, noisier timings |

### Follow, stop, resume

While a session runs, `sma campaign` prints one line per thing the agent did, with its full command, and
keeps a live line (rewritten twice a second, terminal only) for what it is doing now:

```
[14:02:05]    6s  thinking
[14:02:11]    2s  Bash  grep -n converged runs/r0005/lib.log
[14:02:13] 4m10s  run   sma run decks/d05.yaml --why 'PMIS + ext+i'
                         -> d05.yaml: valid, 12.31 ms, 25 iterations, relres 8.2e-09
[14:06:23]   12s  thinking  | session 1, runs 6/100, best 12.31 ms
```

While a run waits, the live line says on what: `worker job queued`, `worker picking it up`,
`running on the GPU (node)`. `orchestrator.log` gets the same finished lines and each phase of each run.
From another terminal:

```bash
C=$SMA_WORK/campaigns/poisson64
tail -f $C/orchestrator.log          # sessions, worker start and stop, why the campaign ended
sma status --campaign $C             # budget used, best so far
less $C/reasoning.md                 # the agent's hypotheses and conclusions
```

- **Stop**: Ctrl-C in the tmux window (or SIGTERM/SIGHUP), at any time, in stages:
  1. stops the agent, lets the run in progress finish and journals it, gives the agent a short session
     (`--summary-timeout`, default 600 s; it cannot run anything) to append a final summary to
     `reasoning.md`, then stops the worker and writes `index.md`;
  2. a second Ctrl-C abandons the run in progress (journaled, not charged) and the summary, and cleans up fast;
  3. a third one exits at once (check `squeue --me`); the next `sma campaign DIR` journals what was left behind.
- **Resume**: run the same `sma campaign DIR` command. The campaign's parameters are fixed in
  `DIR/campaign.json`, except `--budget`, which you may change (e.g. raise it to continue). An agent that
  wrote a `DONE` file has finished: delete it to continue.

### Results

`$C/index.md` links everything:

| file | content |
|---|---|
| `best.yaml` | the fastest valid configuration, runnable with `sma run` |
| `report.png`, `report.md` | the chart above; best per library, ranked table, failures with their reason |
| `reasoning.md` | the agent's analysis, plan, hypotheses, results and final summary |
| `suggestions.md` | changes the agent would make to the build (versions, options, patches) |
| `runs/<id>/` | one configuration: `deck.yaml`, the library's native input files, `result.json`, `lib.log` |
| `journal.jsonl` | the raw record: configuration, hypothesis, full result, node and library versions per run |
| `transcripts/` | the agent's sessions |

## Running configurations by hand

The agent uses the same commands; you can too.

```bash
C=$SMA_WORK/campaigns/byhand
sma campaign $C --system $SMA_WORK/data/poisson64 --budget 20 --no-agent    # create it, no agent
export SMA_CAMPAIGN=$C                         # or --campaign $C on every command
sma worker start                               # a GPU job on an exclusive node
sma run decks/examples/muelu/cg_sa_cheby.yaml --why "baseline: SA + Chebyshev"
sma status
sma worker stop                                # it also exits after 10 idle minutes
```

| command | what it does |
|---|---|
| `sma run DECK --why "..."` | benchmark one configuration (1 unit of budget) and print the result |
| `sma params LIB [--grep RE]` | every parameter LIB accepts, read from the installed library, with its GPU status |
| `sma params LIB --gpu` | the GPU rules, with their evidence |
| `sma gpu-check DECK` | whether a configuration would be refused as not GPU-only (no run) |
| `sma split-stats SYSTEM --at ROW` | exact statistics of a split of the matrix into row blocks |
| `sma shell 'SCRIPT'` | a shell script that may only write in the campaign's `decks/` and `work/` |
| `sma derive BASE NEW --set K=V [--unset K] [--sweep K V1 V2 ...]` | a deck from another one, key by key, validated (writes only in the campaign's `decks/`) |
| `sma runs [--sort cost] [--valid] [--grep RE]` | one line per run: cost, iterations, true relres, reason, why |
| `sma show RUN [RUN2]` | one run in detail (per-solve times and iterations, residual history, hierarchy, deck), or two compared (metrics, overlap of the timing ranges, deck changes); RUN = id, id fragment, deck name, `best`, `last` |
| `sma log RUN` | digest of the run's library output (PETSc log_view / ksp_view / ksp_monitor, hypre tables, MueLu summary) |
| `sma status`, `sma report` | budget and best so far; refresh the chart and table |
| `sma worker start\|stop\|status` | the GPU worker job |

## Configurations ("decks")

A deck is one configuration in YAML, in **each library's own parameter names** (nothing is renamed):

```yaml
lib: petsc
solver: cg
solver_params: {ksp_max_it: 1000, ksp_norm_type: unpreconditioned}
precond_params: {pc_type: gamg, mg_levels_ksp_type: chebyshev, mg_levels_pc_type: jacobi}
backend_params: {mat_type: aijcusparse, vec_type: cuda}
```

Reference, including block preconditioners and the few defaults the tools set:
[docs/decks.md](docs/decks.md). Examples: [decks/examples](decks/examples).

Only GPU configurations are run. Options that run on the host are refused before running and not charged
to the budget; the rules and their evidence are in [docs/decks.md](docs/decks.md#gpu-only).

## How it works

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

### How a configuration is measured

The driver keeps the matrix on the GPU across configurations. For each one:

- one **warm-up** setup + solve, not timed (first-touch allocations, memory pools, eigenvalue estimates);
- **S timed setups**, then **N timed solves** from x0 = 0 on the last one (defaults: S = 1 when K = 0,
  else 5; N = 10). The device is synchronized before each timer stops. The **median** is used.
- **cost** = (t_setup + K t_solve) / K, or t_solve when K = 0.
- **valid** = the true relative residual ‖b − Ax‖/‖b‖, recomputed on the host from the original matrix, is
  ≤ tol for every timed solve, and the peak GPU memory (sampled every ~1 ms) is ≤ the limit.

Every run records the node (exclusive or shared), the GPU driver, and the version and Spack hash of each
library and of the GPU toolkit (CUDA or HIP).

### What the agent may do

It runs `sma` (except `campaign`, `dataset`, `build`, `prepare`, `catalog`, `worker start/stop`),
read-only shell commands, and Slurm queries (or `nvidia-smi` locally). It reads the campaign, the
repository, and the installed libraries and their sources, and may fetch the libraries' documentation
sites. It writes only in the campaign directory, never in the record (`journal.jsonl`, `runs/`, `queue/`).
Loops, `sed`, `python` and the like run inside `sma shell`, where only `decks/` and `work/` are writable.
It cannot change the build; it proposes changes in `suggestions.md`.

These limits are Claude Code settings (`DIR/.claude/settings.json`). Another agent CLI can be used
(`--agent cmd:'mycli --prompt-file {prompt_file}'`), but it then runs with your full user rights.

## The public dataset

Matrices, every configuration benchmarked on them per GPU, and the best one:
<https://huggingface.co/datasets/moletteremi/solver-market-agentic-database> (CC-BY-4.0).

```bash
sma dataset pull                     # the tables and matrix info -> $SMA_WORK/dataset (no matrix files)
sma dataset get NAME                 # one matrix -> $SMA_WORK/data/NAME, ready for sma campaign

# add your matrix and your results, then publish
sma dataset add-matrix my_matrix.mtx --name my_case_1M --origin "my code, 3D pressure Poisson, P1 FEM"
sma campaign $SMA_WORK/campaigns/my_case_1M --system $SMA_WORK/data/my_case_1M --budget 40
sma dataset add-campaign $SMA_WORK/campaigns/my_case_1M
sma dataset publish                  # needs a write token: hf auth login (once)
```

Details (contents, how the best is chosen, Hugging Face access): [docs/dataset.md](docs/dataset.md).

## Another machine

A machine profile is a directory `machines/<name>/` with four files. Copy
`machines/jean-zay/` (NVIDIA) or `machines/adastra-mi250/` (AMD) and edit:

| file | what |
|---|---|
| `env.sh` | modules (gcc, CUDA or ROCm, GPU-aware MPI, cmake, python); `SMA_MACHINE=<name>`, `SMA_WORK`, `SMA_GPU_BACKEND` (`cuda` or `hip`), `SMA_GPU_ARCH` (Spack's `cuda_arch`, e.g. 90 for H100, or `amdgpu_target`, e.g. gfx90a for MI250X); `SMA_DRIVER_LAUNCHER`, how a driver starts inside a GPU job (e.g. `srun --ntasks=1 ...`); `SMA_<X>_PREFIX` for every `@<X>_PREFIX@` of `packages.yaml.in`; Spack's `setup-env.sh` |
| `packages.yaml.in` | Spack externals (compiler, CUDA or ROCm, MPI, cmake), with `@GCC_PREFIX@`-style placeholders; other machine-specific package settings (providers, `require: [target=...]` when concretizing on a login node of another CPU). The specs are the shared `spack/spack.yaml.in`, whose GPU variants (`+cuda cuda_arch=` / `+rocm amdgpu_target=`, vendor TPLs) `sma build` fills from `SMA_GPU_BACKEND` and `SMA_GPU_ARCH` |
| `cpu.slurm` | header of a CPU job (`#SBATCH` partition, cores, time), then `source machines/<name>/env.sh; "$@"`. Without internet on compute nodes, resolve versions and download sources on the login node: `sma build --step concretize`, then the install step in a GPU job |
| `gpu.slurm` | header of a one-GPU job (constraint, QoS, `--gres=gpu:1`), then `source machines/<name>/env.sh; "$@"` |

Nothing else in the repository depends on the machine or the user. Slurm accounting (`sacct`) is optional.

## Limitations

- **No comparison yet with library defaults or with a non-LLM search** (random search, Bayesian
  optimisation) on the same budget. The example above compares the agent with its own first try.
- **NVIDIA or AMD GPUs, Slurm or a single workstation, one GPU and one MPI rank.** The best configuration on one GPU
  may not be the best on many.
- **What a system can describe**: one matrix and one right-hand side, solved from x0 = 0. No near-null space
  or coordinates (e.g. rigid-body modes for elasticity), no sequence of matrices, no initial guess. Block
  preconditioners need fields numbered one after the other (contiguous row blocks), not interleaved.
- The `--rhs` default (all ones) may not be representative of your application's right-hand sides.

## Troubleshooting

| symptom | what to do |
|---|---|
| `spack not found` | install Spack (see Install), then `source machines/<machine>/env.sh` |
| `no catalogue for ...` | `sma build` |
| a run says a driver cannot start | read `$C/queue/drivers/<lib>.stderr.log`; rebuild the drivers: `sma build --drivers` |
| the campaign waits before the first run | the worker job is queued: `squeue --me` (the REASON column says why) |
| `sbatch failed: ... account` | you have several Slurm accounts: `export SBATCH_ACCOUNT=<your account>` (or put it in your machine's `env.sh`) |
| a job waits for a busy CPU partition | `--on gpu` (shared GPU node) or `--partition NAME`, on `prepare`, `build --drivers`, `dataset add-matrix` |
| the campaign seems stuck | the status line says whether the agent is thinking, using a tool, or waiting on a run (and whether the worker job is queued); details in `transcripts/session-NN.jsonl` |
| a deck is "refused (not charged)" | `sma gpu-check DECK` says which value and why |
| `--campaign DIR (or export SMA_CAMPAIGN=DIR) is required` | add `--campaign $C` or `export SMA_CAMPAIGN=$C` |

## Layout

```
bin/             sma (the command; sma-tools is its old name)
prompts/         agent.md: the agent's instructions (filled in per campaign)
sma/             Python package
  cli.py           the sma command                        campaign.py  sma campaign (agent sessions, worker on demand)
  campaign_state.py budget, journal, cost, one run        deck.py      deck validation, families, translation
  gpu.py, gpu_support.yaml  GPU-only rules                convert.py, csr_io.py  matrix files -> binary CSR
  analyze.py       matrix properties, blocks, hints       catalog.py, srcscan.py parameter catalogues
  report.py        chart + table                          dataset.py, dataset_cli.py  the public dataset
  status.py        the live status line of sma campaign
  build.py, spackenv.py, slurm.py  build, jobs            worker/      dispatcher (GPU node) + start/stop/status
drivers/         C++ benchmark servers: common/ (CSR reader, timers, memory sampler, true residual, JSON),
                 hypre/, petsc/, muelu/ (built by drivers/build.sh)
spack/           spack.yaml.in (pinned versions) + overlay repo (versions newer than Spack's builtin recipes)
machines/        per machine: env.sh, packages.yaml.in, cpu.slurm, gpu.slurm
decks/examples/  example decks per library
docs/            design.md (decisions), decks.md (deck reference, GPU rules), dataset.md, references.md
tests/           pytest (CPU only)
```
