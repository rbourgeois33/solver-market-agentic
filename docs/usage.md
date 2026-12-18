# Using solver-market-agentic

The README gets you to a first campaign. This page is the reference for everything after that.

## Systems and campaigns

```bash
sma prepare poisson3d:64 --out $SMA_WORK/data/poisson64       # built-in test matrix (also poisson2d:N)
sma prepare my_matrix.mtx --out $SMA_WORK/data/mysys           # MatrixMarket or PETSc binary; --rhs FILE
sma dataset get trust_vef_P0_2592000                           # a public matrix -> $SMA_WORK/data/<name>
```

A singular A with an incompatible b: b is projected onto range(A), with a WARNING (`--no-project-rhs` keeps
it; see decks.md, "Singular systems").

`sma prepare` converts the matrix to a binary format and analyses it (symmetry, signs, row sums, block
structure). The right-hand side is all ones unless you give `--rhs FILE`. The system is written to the
`--out` directory, which is what you pass to `sma campaign --system`.

Where it runs: by default in a CPU job (the machine's `cpu.slurm`) and waits for it. `--on gpu` uses a GPU job
instead (`gpu.slurm`: one GPU, shared node), e.g. when the CPU partition is busy; `--partition NAME`
overrides the partition of that job script; `--mode local` runs it here (fine for small matrices). The same
options exist for `sma build --drivers`.

`sma campaign` starts the agent, starts a GPU worker job when the agent submits its first configuration,
relaunches the agent if a session ends early, stops the worker at the end and writes the final report.

Main options (all of them, with their defaults: `sma campaign --help`):

| option | default | meaning |
|---|---|---|
| `--budget N` | 100 | maximum number of configurations; the agent may stop earlier |
| `--tol T` | 1e-8 | target **true** relative residual ‖b − Ax‖/‖b‖ |
| `--solves-per-setup K` | 0 | cost = (t_setup + K t_solve) / K; 0 means solve time only |
| `--lib LIB` | required | the campaign's one library: hypre, muelu or petsc (one campaign per library to compare them); petsc may use hypre through PCHYPRE |
| `--krylov`, `--amg` | all | restrict the Krylov families (cg, gmres, bicgstab), AMG families (classical, aggregation) |
| `--mem-limit-gb G` | GPU capacity | peak GPU memory a valid configuration may use |
| `--note "..."` | | a message added to the agent's instructions, e.g. a target to beat |
| `--agent A` | claude | the agent CLI: `claude` (Claude Code), `codex` (OpenAI Codex, [below](#codex)), or `cmd:'TEMPLATE'` ([below](#another-agent-cli)) |
| `--model M` | the agent's default | e.g. `claude-opus-5-5`; for Codex an OpenAI model name |
| `--effort E` | the agent's default | reasoning effort: low, medium, high, xhigh, max (passed as is; Codex accepts the levels its model supports) |
| `--mode local` | slurm | run the worker on this machine (a GPU workstation) |
| `--no-exclusive` | exclusive node | share the GPU node: cheaper, noisier timings |

## Follow, stop, resume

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
- **Resume**: run the same `sma campaign DIR` command (in a shell where env.sh is sourced). The campaign's parameters are fixed in
  `DIR/campaign.json`, except `--budget`, which you may change (e.g. raise it to continue). An agent that
  wrote a `DONE` file has finished: delete it to continue.

## Results

`$C/index.md` links everything:

| file | content |
|---|---|
| `best.yaml` | the fastest valid configuration, runnable with `sma run` |
| `report.png`, `report.md` | the cost of each configuration in submission order; best per library, ranked table, failures with their reason |
| `reasoning.md` | the agent's analysis, plan, hypotheses, results and final summary |
| `suggestions.md` | changes the agent would make to the build (versions, options, patches) |
| `runs/<id>/` | one configuration: `deck.yaml`, the library's native input files, `result.json`, `lib.log` |
| `journal.jsonl` | the raw record: configuration, hypothesis, full result, node, and per run the versions of the library and of what it links (e.g. petsc: hypre, Kokkos, CUDA) |
| `transcripts/` | the agent's sessions |

## Running configurations by hand

The agent uses the same commands; you can too.

```bash
C=$SMA_WORK/campaigns/byhand
sma campaign $C --system $SMA_WORK/data/poisson64 --lib muelu --budget 20 --no-agent    # create it, no agent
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
[decks.md](decks.md). Examples: [decks/examples](../decks/examples).

Only GPU configurations are run. Options that run on the host are refused before running and not charged
to the budget; the rules and their evidence are in [decks.md](decks.md#gpu-only).

## The public dataset

Matrices saved from applications, with their origin and, when known, the application's own solver as decks:
<https://huggingface.co/datasets/moletteremi/solver-market-agentic-database> (CC-BY-4.0).

```bash
sma dataset get NAME                 # one matrix -> $SMA_WORK/data/NAME, ready for sma campaign
```

Details: [dataset.md](dataset.md).

## Codex

**Not tested yet**: written from Codex's sources (openai/codex, December 2026) and documentation, never run.
Please report what breaks.

`--agent codex` runs the OpenAI Codex CLI instead of Claude Code, with the same prompt, the same relaunches,
live status line, login check and wait for a usage-limit reset:

```bash
curl -fsSL https://chatgpt.com/codex/install.sh | sh      # or: npm install -g @openai/codex
codex login --device-auth                                 # ChatGPT plan; or: printenv OPENAI_API_KEY | codex login --with-api-key
codex login status                                        # exit code 0 = logged in
sma campaign $C --system $SMA_WORK/data/NAME --lib muelu --agent codex [--model M] [--effort E]
```

Each session is `codex exec --json --ephemeral --sandbox workspace-write` in the campaign directory (transcript:
`transcripts/session-NN.jsonl`, Codex's JSON events). sma gives the campaign a Codex home of its own (`CODEX_HOME`),
`$SMA_WORK/codex-home/<campaign>-<hash>/`, rewritten before each session, so your own Codex config, rules, memories,
MCP servers and AGENTS.md files are not used:

- `config.toml`: no approval prompts, sandbox `workspace-write` (the agent's shell commands may write only in the
  campaign directory and /tmp), no network, no web search;
- `rules/sma.rules`: `sma` (and `cd`) run outside the sandbox, as do `squeue`/`sacct` (or `nvidia-smi`/`rocm-smi`
  with `--mode local`); `sma campaign`, `dataset`, `build`, `prepare`, `catalog`, `worker start/stop` are forbidden;
- `auth.json`: a link to your login (`${CODEX_HOME:-~/.codex}/auth.json`; Codex keeps a refreshed login there).
  A keyring login is not visible to sma: use the default file storage, or set `CODEX_API_KEY`.

**Difference with Claude Code**: Codex's sandbox cannot make part of the campaign directory read-only, so the
agent's own shell commands could edit the record (`journal.jsonl`, `runs/`, `queue/`). sma's own writes and the
budget are not affected. `sma campaign` prints a warning. Everything else in "What the agent may do"
([design.md](design.md#what-the-agent-may-do)) holds.

## Another agent CLI

The built-in agents are Claude Code (`--agent claude`, the default) and Codex (`--agent codex`). Any other CLI agent
runs with `--agent cmd:'TEMPLATE'`, where `{prompt_file}`, `{workdir}`, `{model}` and `{effort}` are replaced (run through bash, in
the campaign directory), e.g. `--agent cmd:'mycli --prompt-file {prompt_file}'`. Before that:

- **log that CLI in yourself** (sma checks the login of Claude Code and Codex only): a CLI that is not logged in fails
  each session, and the campaign ends after 2 sessions without a run; its output is in `transcripts/session-NN.jsonl` / `.err`;
- it runs with **your full user rights**: the limits of "What the agent may do" (docs/design.md) are Claude
  Code settings (or Codex config), so a `cmd:` agent could edit the record. `sma campaign` prints a warning.

## Limitations

- **No comparison yet with library defaults or with a non-LLM search** (random search, Bayesian
  optimisation) on the same budget. The README example compares the agent with its own first try.
- **NVIDIA or AMD GPUs, Slurm or a single workstation, one GPU and one MPI rank.** The best configuration on one GPU
  may not be the best on many.
- **What a system can describe**: one matrix and one right-hand side, solved from x0 = 0. No near-null space
  or coordinates (e.g. rigid-body modes for elasticity), no sequence of matrices, no initial guess. Block
  preconditioners need fields numbered one after the other (contiguous row blocks), not interleaved.
- The `--rhs` default (all ones) may not be representative of your application's right-hand sides.

## Troubleshooting

| symptom | what to do |
|---|---|
| `spack not found` | install Spack (README, Install), then `source machines/<machine>/env.sh` |
| `SMA_WORK was built for another machine or GPU` | one `SMA_WORK` per machine and GPU type: export the right one (Adastra: one for mi250, one for mi300) |
| `machines/adastra/env.sh: export SMA_ADASTRA_GPU=...` | export `SMA_ADASTRA_GPU` (mi250 or mi300) and `SMA_WORK` before sourcing |
| `sma build` fails in `bootstrap` or `fetch` | these steps run on the node where you typed `sma build` and need internet: run it on a login node |
| `no catalogue for ...` | `sma build` |
| a run says a driver cannot start | read `$C/queue/drivers/<lib>.stderr.log`; rebuild the drivers: `sma build --drivers` |
| the campaign waits before the first run | the worker job is queued: `squeue --me` (the REASON column says why) |
| `sbatch failed: ... account` | `export SBATCH_ACCOUNT=<project>` (Jean Zay: `<project>@h100`, list with `idrproj`) |
| a job waits for a busy CPU partition | `--on gpu` (shared GPU node) or `--partition NAME`, on `prepare`, `build --drivers` |
| `Claude Code is not logged in on this node` (at start, or `end: agent not logged in ...` in a campaign) | run `claude`, then `/login`; check `claude auth status`; rerun the same `sma campaign` command (it resumes) |
| `Codex is not logged in on this node` / `codex (Codex CLI) not found in PATH` | install Codex and run `codex login --device-auth` (or set `CODEX_API_KEY`); check `codex login status`; rerun the same `sma campaign` command (it resumes) |
| `no Codex login file ...` | your login is in the keyring: log in again with the file storage (Codex's default), or set `CODEX_API_KEY` |
| a `cmd:` agent campaign ends at once: "2 consecutive sessions without a new run", 0 runs | read `transcripts/session-01.*`: often the CLI is not logged in |
| the campaign seems stuck | the status line says whether the agent is thinking, using a tool, or waiting on a run (and whether the worker job is queued); details in `transcripts/session-NN.jsonl` |
| a deck is "refused (not charged)" | `sma gpu-check DECK` says which value and why |
| `--campaign DIR (or export SMA_CAMPAIGN=DIR) is required` | add `--campaign $C` or `export SMA_CAMPAIGN=$C` |
| the campaign stopped when I closed the terminal | run it inside tmux; on Jean Zay, reattach on the same login node (`hostname` before detaching) |
