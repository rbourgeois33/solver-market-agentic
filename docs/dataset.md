# Public dataset (`sma dataset`)

A shareable record of what was learned: matrices, every configuration benchmarked on them, per GPU, and
the best one. It is **separate from campaigns**: a campaign never writes to it; you add a campaign's
results when you choose, and publish when you choose. Application-agnostic: you bring your matrices
(MatrixMarket or PETSc binary) and name them; nothing here generates them.

Published instance: <https://huggingface.co/datasets/moletteremi/solver-market-agentic-database> (CC-BY-4.0),
the default of `--repo` (or set `SMA_HF_REPO` to work with another repository). Local copy:
`$SMA_WORK/dataset` (`--dir DIR` for another one).

## What it contains

No hypotheses, comments or reasoning: decks and measurements only.

| file | content |
|---|---|
| `best.jsonl` | best valid configuration per (matrix, GPU, k, tol): `time_per_solve_ms`, `iterations`, `setup_ms`, deck |
| `runs.jsonl` | every configuration run, valid or not (`error` says why), same readable columns first; `node` (exclusive or shared), `gpu_toolkit` (e.g. `cuda 12.8.0`, `hip 6.4.3`), `gpu_driver` (NVIDIA or AMD kernel driver), `stack` (version and spack hash of each library) |
| `matrices.jsonl`, `matrices/<name>/` | `A.mtx.gz` (MatrixMarket), `b.mtx.gz` (or rhs `ones`), `A.csr` + `b.vec` (binary, `sma/csr_io.py`), `info.json` (origin, blocks, analysis) |
| `best/<matrix>/<gpu>/k<k>_tol<tol>.yaml` | the best deck, runnable with `sma run` |
| `excluded_runs.json` | runs never added, with the reason (they measured something else than their deck: driver bugs fixed since) |
| `README.md` | dataset card (leaderboard, matrices, how configurations are measured), generated |

- A matrix already present (same binary content) is not added twice: its entry gets the new name in `also_from`.
- The best configuration is the lowest valid cost (`time_per_solve_ms` = (t_setup + k t_solve) / k, k = 0:
  solve time only) among runs on an exclusive node (shared-node timings are noisier; runs recorded before
  the node was, are kept); a matrix/GPU/k/tol with shared-node runs only takes its best from them, and its
  `best.jsonl` row says `node: shared`. Repeats of the same deck are listed.
- Local paths are stripped from everything published: any absolute path keeps only its file name.

## Commands

```bash
# use it
sma dataset pull                     # tables, card and matrix info -> $SMA_WORK/dataset (no matrix files)
sma dataset get NAME                 # one matrix -> $SMA_WORK/data/NAME (A.csr, b.vec, system.json,
                                     # analysis.json), sha256-checked, ready for `sma campaign --system`

# contribute
sma dataset pull                     # first: publish keeps only what your local copy has
sma dataset add-matrix my_matrix.mtx --name my_case_1M \
    --origin "my code, 3D pressure Poisson, P1 FEM, 1M unknowns"   # --rhs ones|zeros|FILE, --blocks TEXT
sma campaign $SMA_WORK/campaigns/my_case_1M --system $SMA_WORK/data/my_case_1M --budget 40
sma dataset add-campaign $SMA_WORK/campaigns/my_case_1M
sma dataset build                    # prints the best per matrix / GPU
sma dataset publish
```
- `add-matrix` runs a CPU job (`--mode local`: here) that converts and analyses the matrix into
  `$SMA_WORK/data/NAME` and packages it; `refresh-matrix NAME` rewrites its info after a new analysis.
- `publish` rebuilds the tables, refuses if a published text file contains a local path or if the
  repository holds matrices or runs the local copy lacks (`--new` for a repository with nothing yet), then
  runs `hf upload-large-folder` (resumable; network errors are retried).

## Hugging Face access

The `hf` CLI (package `huggingface_hub`) must be on the PATH, or loaded by the shell commands in
`SMA_HF_SETUP` (machine `env.sh`, e.g. a module). Reading needs nothing more. Publishing needs a write
token, stored once with `hf auth login` (in `$HF_HOME`, default `~/.cache/huggingface`); check it with
`hf auth whoami`.
