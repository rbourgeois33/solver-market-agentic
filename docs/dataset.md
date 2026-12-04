# Public dataset of matrices

<https://huggingface.co/datasets/moletteremi/solver-market-agentic-database> (CC-BY-4.0): sparse linear
systems saved from applications, to tune a GPU solver for with `sma campaign`. It is maintained by hand;
sma only downloads from it.

## What it contains

| file | content |
|---|---|
| `README.md` | dataset card: the matrix table (size, origin, decks) |
| `matrices.jsonl` | one row per matrix: `name`, `nrows`, `nnz`, `origin` (application, version, discretization, test case), `files`, `csr_bytes`, the application's solver as decks when known, properties (symmetry, signs, bandwidth) |
| `matrices/<name>/` | `A.csr` + `b.vec` (binary, `sma/csr_io.py`), `A.mtx.gz` (MatrixMarket), the right-hand side (`b.mtx.gz` or `ones`), `info.json` (the `matrices.jsonl` row + `system_sha256` + the analysis), optional decks (`*.yaml`, e.g. the application's own solver per GPU vendor) |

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
