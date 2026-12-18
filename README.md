# solver-market-agentic

A toolbox that lets an AI agent (Claude Code or Codex) find the fastest **GPU** solver for your sparse linear system
`Ax = b`: a Krylov method plus an algebraic multigrid (AMG) preconditioner, chosen and tuned among three
libraries built on your machine. The tools enforce a budget of configurations, measure each one on a GPU
node, check the true residual, and record why the agent tried it. You get the fastest valid configuration
as a deck (`best.yaml`): the library's own parameter names, ready to re-run with `sma run` or to copy into
your code.

| library | AMG | Krylov | GPU backend |
|---|---|---|---|
| Trilinos 17.3 (Tpetra) | MueLu, Teko block preconditioners | Belos | Kokkos 5.2 (CUDA / HIP) |
| hypre 3.2.1 | BoomerAMG | PCG, GMRES, BiCGSTAB, ... | CUDA / HIP |
| PETSc 3.26.1 | GAMG, BoomerAMG, fieldsplit | KSP | aijkokkos / aijcusparse / aijhipsparse |

Example: a 2.6M-row 2D diffusion matrix on one H100, MueLu only. The agent went from 28.4 ms per solve
(its first configuration) to 17.05 ms after 75 configurations (32 minutes).

![cost of each configuration in submission order, with the best so far](docs/img/example-report.png)

## Requirements

- An account on **Jean Zay** (H100) or **Adastra** (MI250X or MI300A), with GPU hours. Other machines:
  [docs/machines.md](docs/machines.md).
- **[Claude Code](https://claude.com/claude-code)** installed and **logged in** on the login node: `claude`, then
  `/login`. Check with `claude auth status` (`"loggedIn": true`; logins expire). `sma campaign` refuses to
  start without it, and stops if the login is lost mid-campaign (resume with the same command after `/login`).
  **Or [Codex](https://developers.openai.com/codex/cli)** (`--agent codex`; not tested yet): install
  (`curl -fsSL https://chatgpt.com/codex/install.sh | sh`), log in on the login node (`codex login --device-auth`, or
  an API key), check with `codex login status`. Details and the one difference with Claude Code (the record is
  not protected from the agent's shell): [docs/usage.md](docs/usage.md#codex). Another agent CLI:
  [docs/usage.md](docs/usage.md#another-agent-cli).
- About 10 GB and 120k files (inodes) in a work directory, and 1-2 h for the build (once per machine).

## Install

### Jean Zay (H100)

```bash
git clone https://github.com/rbourgeois33/solver-market-agentic.git $WORK/solver-market-agentic
cd $WORK/solver-market-agentic
export SMA_WORK=$WORK/sma-work                       # everything the tools generate goes here
git clone --depth 1 -b v1.2.2 https://github.com/spack/spack $SMA_WORK/spack
export SBATCH_ACCOUNT=<project>@h100                 # your projects: idrproj
source machines/jean-zay/env.sh
sma build                                            # 1-2 h: keep the terminal open (or use tmux)
```

### Adastra (MI250X or MI300A)

```bash
git clone https://github.com/rbourgeois33/solver-market-agentic.git && cd solver-market-agentic
export SMA_ADASTRA_GPU=mi250                         # or mi300
export SMA_WORK=<a directory on /lus/work>/sma-work-$SMA_ADASTRA_GPU   # one per GPU type
git clone --depth 1 -b v1.2.2 https://github.com/spack/spack $SMA_WORK/spack
export SBATCH_ACCOUNT=<project>
source machines/adastra/env.sh
sma build                                            # 1-2 h: keep the terminal open (or use tmux)
```

`sma build` downloads the sources on the login node, resolves versions in a CPU job, then compiles the
libraries, the benchmark drivers and the parameter catalogues in a GPU job. It waits for each job and prints
the end of its log (all logs: `$SMA_WORK/logs`). Running it again only rebuilds what changed.

**In every new shell**, from the repository: the same `export` lines (`SMA_WORK`, `SBATCH_ACCOUNT`, and
`SMA_ADASTRA_GPU` on Adastra), then `source machines/<jean-zay|adastra>/env.sh`.

## First campaign

```bash
tmux new -s sma                     # a campaign lasts minutes to hours; then the "every new shell" lines
sma prepare poisson3d:64 --out $SMA_WORK/data/poisson64            # a test system (262k unknowns)
sma campaign $SMA_WORK/campaigns/poisson64 --system $SMA_WORK/data/poisson64 --lib hypre --budget 10
```

- Your own matrix: `sma prepare my_matrix.mtx --out $SMA_WORK/data/mysys` (MatrixMarket or PETSc binary,
  `--rhs FILE`; the right-hand side is all ones by default).
- A matrix of the [public dataset](https://huggingface.co/datasets/moletteremi/solver-market-agentic-database)
  (systems from applications): `sma dataset get NAME` (into `$SMA_WORK/data/NAME`).
- `sma campaign` tunes one library (`--lib hypre`, `muelu` or `petsc`; one campaign per library to compare
  them). It runs the agent, starts a GPU job when it submits its first configuration, and stops
  everything at the end. Main options: `--tol` (default 1e-8, true relative residual), `--solves-per-setup`,
  `--agent codex` (Codex instead of Claude Code), `--model`, `--effort`; all of them: `sma campaign --help`.
- **Result**: `$SMA_WORK/campaigns/poisson64/index.md` links the best configuration (`best.yaml`), the chart,
  the ranked table and the agent's notes (`reasoning.md`).
- **Publish** to the public dataset (Hugging Face write access): `sma dataset add-study CAMPAIGN_DIR...`
  (one campaign per library, same matrix and GPU; `--expert DIR:RUN_ID --expert-label TEXT` for a reference
  run), then the `sma dataset push --yes --message ...` command it prints ([docs/dataset.md](docs/dataset.md)).
- **Stop**: Ctrl-C (the run in progress finishes and the agent writes a summary). **Resume**: run the same
  command again. On Jean Zay, note the login node (`hostname`) to reattach tmux there.

## Go further

| | |
|---|---|
| [docs/usage.md](docs/usage.md) | campaign options, following and stopping, result files, running configurations by hand, limitations, troubleshooting |
| [docs/decks.md](docs/decks.md) | configuration files ("decks"): format, block preconditioners, GPU-only rules |
| [docs/dataset.md](docs/dataset.md) | the public dataset: matrices from applications with their own solver as decks, published results (`sma dataset add-study`, `push`) ([Hugging Face](https://huggingface.co/datasets/moletteremi/solver-market-agentic-database)) |
| [docs/design.md](docs/design.md) | how it works, how a configuration is measured, what the agent may do, code layout |
| [docs/machines.md](docs/machines.md) | adding another machine |
