# Public dataset of matrices

<https://huggingface.co/datasets/moletteremi/solver-market-agentic-database> (CC-BY-4.0): sparse linear
systems saved from applications, to tune a GPU solver for with `sma campaign`, and the results of the published
campaigns. Matrices are added by hand; `sma dataset add-study` + `sma dataset push` publish results.

## What it contains

| file | content |
|---|---|
| `README.md` | dataset card: what the files hold, column meanings, one SQL example (no tables: the data is in the files) |
| `matrices.jsonl` | one row per matrix: `name`, `nrows`, `nnz`, `origin` (application, version, discretization, test case), `files`, `csr_bytes`, `expert_decks` (the application's own solver as sma decks, per GPU vendor: link, `?` unknown, or why there is none), properties (symmetry, signs, bandwidth) |
| `matrices/<name>/` | `A.csr` + `b.vec` (binary, `sma/csr_io.py`), `A.mtx.gz` (MatrixMarket), the right-hand side (`b.mtx.gz` or `ones`), `info.json` (the `matrices.jsonl` row + `system_sha256` + the analysis), `expert_<vendor>.yaml` (expert decks) |
| `results.jsonl` | one row per charged run of every published campaign (failed runs included): timings, iterations, `true_relres` (text), `failure_reason`, the deck, links to the run file and the agent's reasoning, campaign settings, the agent (`agent`: claude or codex, `agent_model`, `agent_effort`), versions |
| `matrices/<name>/results/<gpu>/<lib>/` | `runs/<run>.yaml` (run file: comment header with the result, versions and the same configuration in the library's own input form, then the sma deck, runnable as is), `expert/<run>.yaml` (the expert run), `reasoning.md` |

The card has one SQL example for the viewer's "SQL Console" (subset "results", table `results`): the valid
configurations of one matrix on one GPU, fastest first.

## Getting a matrix

```bash
sma dataset get NAME                 # -> $SMA_WORK/data/NAME (A.csr, b.vec, system.json, analysis.json),
                                     #    sha256-checked, ready for `sma campaign --system`
```

The download goes to `$SMA_WORK/dataset/matrices/NAME` (`--dir DIR` for another place); the system directory
links to it. A deck shipped with the matrix runs by hand in a campaign on that system: `sma campaign C
--system $SMA_WORK/data/NAME --lib LIB --no-agent` (LIB: the deck's `lib`), then `sma run $SMA_WORK/dataset/matrices/NAME/DECK.yaml --why ...`
(usage.md, "Running configurations by hand").

The `hf` CLI (package `huggingface_hub`) must be on the PATH, or loaded by the shell commands in
`SMA_HF_SETUP` (machine `env.sh`, e.g. a module). Reading needs no token. `SMA_HF_REPO` (or `--repo`) points
to another dataset repository with the same layout.

## Publishing a study

A study = the finished campaigns of one matrix of the dataset on one GPU, one campaign per library, plus optionally
one expert run (a valid run measured by sma of a reference configuration, e.g. an `expert_<vendor>.yaml` deck run
in a `--no-agent` campaign). Two commands:

```bash
sma dataset add-study $SMA_WORK/campaigns/C-hypre $SMA_WORK/campaigns/C-muelu $SMA_WORK/campaigns/C-petsc \
    [--expert $SMA_WORK/campaigns/C-expert:RUN_ID --expert-label "MyApp 2.1"]
sma dataset push --yes --message "Add study MATRIX on GPU"     # the command add-study prints
```

`add-study` first refreshes the local copy (`$SMA_WORK/dataset`, `--dir`) from Hugging Face (README.md, the
`.jsonl` files, `info.json`; `--offline` skips it), finds the matrix from the sha256 of the campaign's system
(it must be a dataset matrix: run campaigns on `sma dataset get` systems), writes one row per charged run,
replacing the rows of the same matrix, GPU, library and kind, the run files and the reasoning and prints the best run
per library. The card (README.md) is written by hand: no generated tables, the data is in the files. It refuses any text
holding this machine's paths (`$HOME`, `$WORK`, `$SMA_WORK`, `$SCRATCH`), `$USER` or an e-mail address. The GPU
folder is named from the GPU (`h100`, `mi250x`; `--gpu-dir` to override).

`push` compares the local copy with the repository, lists the files to upload (new or changed; large binaries
only when they differ) and to delete (run files of the local studies that are gone locally, and `--delete PATH`),
asks (`--yes`: does not) and makes one commit with `hf upload`. Writing needs a Hugging Face token with write
access (`hf auth login`, stored in `$HF_HOME`, default `~/.cache/huggingface`).
