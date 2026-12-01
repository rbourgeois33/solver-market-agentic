"""Public dataset (Hugging Face layout): matrices + every configuration tested on them, per GPU, and the
best one per (matrix, GPU, k, tolerance). No hypotheses, comments or reasoning: decks and measurements only.

Layout of DATASET_DIR (a Hugging Face dataset repository):
  README.md                          dataset card (YAML configs for the viewer + leaderboard), generated
  matrices.jsonl                     one row per matrix: name, n, nnz, origin, files, sha256, properties
  runs.jsonl                         one row per configuration run (all campaigns, valid or not)
  best.jsonl                         best valid configuration per (matrix, gpu, k, tol)
  matrices/<name>/A.mtx.gz, b.mtx.gz (or rhs "ones"), A.csr + b.vec (binary CSR, sma/csr_io.py),
                                     info.json (provenance + analysis)
  best/<name>/<gpu>/k<k>_tol<tol>.yaml   the best deck, runnable with sma run
  excluded_runs.json                 {run_id: reason}: runs of a campaign that are never added (they
                                     measured something else than their deck: driver bugs fixed since)

Separate from campaigns (a campaign never writes here): `sma dataset` (sma/dataset_cli.py) downloads it,
adds matrices and campaign results, builds the tables and card, and publishes to Hugging Face.
See docs/dataset.md.

Best = lowest cost among valid runs measured on an exclusive node.
"""
from __future__ import annotations

import datetime as dt
import gzip
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import yaml

DEFAULT_REPO = "moletteremi/solver-market-agentic-database"   # the project's public dataset

RUN_FIELDS = ["matrix", "gpu", "k", "tol", "lib", "lib_version", "solver", "deck", "valid", "cost_s",
              "t_setup_median", "t_setup_min", "t_setup_max", "t_solve_median", "t_solve_min", "t_solve_max",
              "iterations", "true_relres", "gpu_mem_peak_bytes", "operator_complexity", "grid_complexity",
              "levels", "level_rows", "level_nnz", "error", "setup_repeats", "solve_repeats", "node", "cuda",
              "nvidia_driver", "gpu_toolkit", "gpu_driver", "stack", "date", "run_id", "campaign", "sma_commit"]


def _toolkit(stack: dict | None) -> str | None:
    """GPU toolkit the drivers were built with, e.g. "cuda 12.8.0" or "hip 6.4.3" (from stack.json)."""
    for name in ("cuda", "hip"):
        if v := ((stack or {}).get(name) or {}).get("version"):
            return f"{name} {v}"
    return None


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_")


def _read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def _write_jsonl(p: Path, rows: list[dict]) -> None:
    tmp = p.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, sort_keys=False) + "\n" for r in rows))
    tmp.replace(p)


def _run_date(run_id: str) -> dt.datetime | None:
    m = re.match(r"(\d{8}-\d{6})", run_id)
    return dt.datetime.strptime(m.group(1), "%Y%m%d-%H%M%S") if m else None


# An absolute local path: a '/' that does not follow a word character, ':' or '/' (so not a relative path, a
# URL or a ratio like rows/nnz), then at least one directory. Machine-independent: any mount point matches.
LOCAL_PATH = r"(?<![\w:/.~])/(?:[^\s/\"'`()\[\]{}<>,;]+/)+"


def scrub(text: str) -> str:
    """Remove local paths (account, project, build dirs) from text that is published: keep the file name."""
    text = re.sub(r"/\S*?/spack-src/", "", text)  # library sources: keep packages/<pkg>/src/... only
    return re.sub(LOCAL_PATH, "", text)


def _matrix_entry(ds: Path, csr_sha256: str) -> dict | None:
    """The dataset entry of a matrix, by the sha256 of its binary CSR."""
    return next((m for m in _read_jsonl(ds / "matrices.jsonl")
                 if m.get("system_sha256", {}).get("A.csr") == csr_sha256), None)


# ------------------------------------------------------------------ matrices
def _write_mtx_gz(A, out: Path, chunk: int = 4_000_000) -> None:
    """MatrixMarket coordinate (1-based), gzip, from a CSR matrix, written in chunks of entries."""
    import numpy as np
    coo = A.tocoo()
    tmp = out.with_suffix(".tmp")
    with gzip.open(tmp, "wb", compresslevel=6) as fo:
        fo.write(f"%%MatrixMarket matrix coordinate real general\n{A.shape[0]} {A.shape[1]} {A.nnz}\n".encode())
        for k in range(0, A.nnz, chunk):
            blk = np.column_stack((coo.row[k:k + chunk] + 1, coo.col[k:k + chunk] + 1, coo.data[k:k + chunk]))
            np.savetxt(fo, blk, fmt=("%d", "%d", "%.17g"))
    tmp.replace(out)


def _write_vec_mtx_gz(b, out: Path) -> None:
    """MatrixMarket dense array (one column), gzip."""
    import numpy as np
    tmp = out.with_suffix(".tmp")
    with gzip.open(tmp, "wb", compresslevel=6) as fo:
        fo.write(f"%%MatrixMarket matrix array real general\n{b.size} 1\n".encode())
        np.savetxt(fo, b, fmt="%.17g")
    tmp.replace(out)


def blocks_detected(ana: dict) -> dict:
    """Compact view of analysis.json `blocks`: per detector, the contiguous blocks [start, end)."""
    out = {}
    for det, d in ana.get("blocks", {}).get("detectors", {}).items():
        if d.get("splits"):
            out[det] = {"blocks": {b["name"]: b["rows"] for b in d["blocks"]},
                        "cross_fraction_of_offdiag": d["cross_fraction_of_offdiag"]}
        else:
            out[det] = {}
    return out


def add_matrix(system: str, ds_dir: str, name: str | None = None, origin: str = "", blocks: str = "",
               refresh: bool = False) -> str:
    """Package a converted system. MatrixMarket sources are gzipped as is; other sources (PETSc binary)
    are written as MatrixMarket from the converted CSR. Matrices are deduplicated on the CSR sha256: an
    existing entry with the same matrix only gets `name` appended to its `also_from`. refresh=True
    rewrites the entry `name` (info.json, matrices.jsonl) from the system's current analysis, keeping
    origin/blocks/also_from unless given."""
    system, ds = Path(system), Path(ds_dir)
    meta = json.loads((system / "system.json").read_text())
    ana = json.loads((system / "analysis.json").read_text()) if (system / "analysis.json").exists() else {}
    name = name or system.name
    also_from: list[str] = []
    m = _matrix_entry(ds, meta["sha256"]["A.csr"])
    if m is not None:  # same matrix already in the dataset
        if not refresh:
            m["also_from"] = sorted(set(m.get("also_from", [])) | {name} - {m["name"]})
            _write_jsonl(ds / "matrices.jsonl", [x if x["name"] != m["name"] else m
                                                 for x in _read_jsonl(ds / "matrices.jsonl")])
            return m["name"]
        if m["name"] != name:
            raise ValueError(f"{system}: this matrix is {m['name']!r} in the dataset, not {name!r}")
        origin, blocks, also_from = origin or m.get("origin", ""), blocks or m.get("blocks", ""), m.get("also_from", [])
    mdir = ds / "matrices" / name
    mdir.mkdir(parents=True, exist_ok=True)
    src = Path(meta["source_matrix"])
    files = {}
    # binary CSR, fast to load (format: sma/csr_io.py); b.orig.vec: b before its projection onto range(A)
    for f in ("A.csr", "b.vec", *(["b.orig.vec"] if (system / "b.orig.vec").exists() else [])):
        if not (mdir / f).exists():
            shutil.copyfile(system / f, mdir / f".{f}.tmp")
            (mdir / f".{f}.tmp").replace(mdir / f)
        files["b_orig_binary" if f == "b.orig.vec" else f"{f[0]}_binary"] = f"matrices/{name}/{f}"
    out = mdir / "A.mtx.gz"
    if not out.exists():
        if src.suffix == ".mtx":
            with open(src, "rb") as fi, gzip.open(out.with_suffix(".tmp"), "wb", compresslevel=6) as fo:
                shutil.copyfileobj(fi, fo, 64 << 20)
            out.with_suffix(".tmp").replace(out)
        else:
            from .csr_io import read_csr
            _write_mtx_gz(read_csr(system / "A.csr"), out)
    files["A"] = f"matrices/{name}/A.mtx.gz"
    rhs = meta.get("source_rhs", "ones")
    if rhs in ("ones", "zeros"):
        files["b"] = rhs
    else:  # whatever the source format: MatrixMarket, from the converted vector
        from .csr_io import read_vec
        if not (mdir / "b.mtx.gz").exists():
            _write_vec_mtx_gz(read_vec(system / "b.vec"), mdir / "b.mtx.gz")
        files["b"] = f"matrices/{name}/b.mtx.gz"
    st = ana.get("structure", {})
    mtx_bytes = src.stat().st_size if src.suffix == ".mtx" else None
    info = {"name": name, "nrows": meta["nrows"], "nnz": meta["nnz"], "origin": origin, "files": files,
            "blocks": blocks, "blocks_detected": blocks_detected(ana),
            "also_from": sorted(set(also_from) - {name}),
            "source_file": src.name, "mtx_bytes": mtx_bytes, "mtx_gz_bytes": (mdir / "A.mtx.gz").stat().st_size,
            "system_sha256": meta["sha256"], **({"rhs_projection": meta["rhs_projection"]}
                                                 if meta.get("rhs_projection") else {}),
            "symmetric": ana.get("symmetry", {}).get("numerically_symmetric"),
            "positive_diagonal": ana.get("diagonal", {}).get("negative_diagonal") == 0 and
            ana.get("diagonal", {}).get("zero_diagonal") == 0,
            "offdiag_positive": ana.get("offdiag_signs", {}).get("offdiag_positive"),
            "nnz_per_row_mean": st.get("nnz_per_row", {}).get("mean"), "bandwidth": st.get("bandwidth")}
    ana = json.loads(scrub(json.dumps(ana)))
    (mdir / "info.json").write_text(json.dumps({**info, "analysis": ana}, indent=1) + "\n")
    rows = [m for m in _read_jsonl(ds / "matrices.jsonl") if m["name"] != name] + [info]
    _write_jsonl(ds / "matrices.jsonl", sorted(rows, key=lambda m: m["name"]))
    return name


def new_matrix(path: str, name: str, origin: str, blocks: str = "", rhs: str = "ones",
               ds_dir: str | None = None) -> str:
    """The user's matrix file (MatrixMarket or PETSc binary) -> converted + analyzed system
    ($SMA_WORK/data/<name>) -> packaged in the dataset. Heavy: run on a compute node."""
    from . import sma_work
    from .analyze import prepare
    system = sma_work() / "data" / name
    prepare(path, rhs, str(system))
    return add_matrix(str(system), ds_dir or str(sma_work() / "dataset"), name, origin, blocks)


# ------------------------------------------------------------------ Hugging Face
def hf(args: str, retries: int = 1) -> int:
    """Run the `hf` CLI (from $SMA_HF_SETUP if the machine needs a module; token from `hf auth login`, in
    $HF_HOME, default ~/.cache/huggingface). Proxy errors are transient: retried after 60 s."""
    import time
    setup = os.environ.get("SMA_HF_SETUP", "")
    hf_home = os.environ.get("HF_HOME") or str(Path.home() / ".cache" / "huggingface")
    cmd = f"{setup + '; ' if setup else ''}export HF_HOME={hf_home}; hf {args}"
    for attempt in range(1, retries + 1):
        rc = subprocess.run(["bash", "-lc", cmd]).returncode
        if rc == 0 or attempt == retries:
            return rc
        print(f"hf failed (attempt {attempt}/{retries}, rc={rc}): retrying in 60 s")
        time.sleep(60)
    return rc


HEAVY = '"matrices/*/A.*" "matrices/*/b.*"'


def pull(ds_dir: str, repo: str) -> None:
    """Download the dataset's tables, card and matrix info (not the matrix files) into ds_dir: do this
    before adding to it, so that a publish keeps what others published."""
    if hf(f"download {repo} --repo-type dataset --local-dir {ds_dir} --exclude {HEAVY}", retries=3):
        raise SystemExit("download failed: check the repository name and the network (proxy)")
    print(f"{repo} -> {ds_dir}: {len(_read_jsonl(Path(ds_dir) / 'matrices.jsonl'))} matrices, "
          f"{len(_read_jsonl(Path(ds_dir) / 'runs.jsonl'))} runs")


def get(name: str, ds_dir: str, repo: str, out: str) -> Path:
    """Download one matrix of the dataset and make it a system directory (A.csr, b.vec, system.json,
    analysis.json) ready for a campaign, checking the sha256 of the binary files."""
    from .convert import sha256
    ds = Path(ds_dir)
    if hf(f"download {repo} --repo-type dataset --local-dir {ds} --include 'matrices/{name}/*'", retries=3):
        raise SystemExit("download failed: check the repository, the matrix name and the network")
    mdir = ds / "matrices" / name
    if not (mdir / "info.json").exists():
        raise SystemExit(f"no matrix {name!r} in {repo} (sma dataset pull, then see matrices.jsonl)")
    info = json.loads((mdir / "info.json").read_text())
    system = Path(out)
    system.mkdir(parents=True, exist_ok=True)
    for f, h in info["system_sha256"].items():
        if sha256(mdir / f) != h:
            raise SystemExit(f"{mdir / f}: sha256 differs from info.json (incomplete download? run it again)")
        (system / f).unlink(missing_ok=True)
        (system / f).symlink_to((mdir / f).resolve())
    (system / "system.json").write_text(json.dumps({
        "source_matrix": f"hf://datasets/{repo}/matrices/{name}/A.csr", "source_rhs": info["files"]["b"],
        "nrows": info["nrows"], "nnz": info["nnz"], "sha256": info["system_sha256"],
        **({"rhs_projection": info["rhs_projection"]} if info.get("rhs_projection") else {})}, indent=2) + "\n")
    (system / "analysis.json").write_text(json.dumps({**info["analysis"], "csr_sha256": info["system_sha256"]["A.csr"],
                                                      "b_sha256": info["system_sha256"].get("b.vec")},
                                                     indent=2) + "\n")
    return system


def _remote_missing(ds: Path, repo: str) -> list[str]:
    """Matrices and runs published in `repo` that the local dataset lacks (they would be dropped)."""
    with tempfile.TemporaryDirectory() as tmp:
        if hf(f"download {repo} matrices.jsonl runs.jsonl --repo-type dataset --local-dir {tmp} --quiet", retries=3):
            raise SystemExit(f"cannot read the tables published in {repo} (network? new repository?): rerun, "
                             "or pass --new if nothing was published there yet")
        miss = [f"matrix {m['name']}" for m in _read_jsonl(Path(tmp) / "matrices.jsonl")
                if m["name"] not in {x["name"] for x in _read_jsonl(ds / "matrices.jsonl")}]
        local = {r["run_id"] for r in _read_jsonl(ds / "runs.jsonl")}
        n = sum(1 for r in _read_jsonl(Path(tmp) / "runs.jsonl") if r["run_id"] not in local)
        return miss + ([f"{n} runs"] if n else [])


def publish(ds_dir: str, repo: str, new: bool = False) -> None:
    """Upload the dataset directory with `hf upload-large-folder` (resumable). Refuses if a published text
    file still contains a local path, or if the repository holds matrices or runs the local copy lacks."""
    ds = Path(ds_dir)
    build(ds_dir)
    leaks = [str(p.relative_to(ds)) for p in ds.rglob("*") if p.suffix in (".json", ".jsonl", ".md", ".yaml")
             and ".cache" not in p.parts and re.search(LOCAL_PATH, p.read_text(errors="replace"))]
    if leaks:
        raise SystemExit(f"local paths in {leaks}: not published (see dataset.scrub)")
    missing = [] if new else _remote_missing(ds, repo)
    if missing:
        raise SystemExit(f"{repo} has {', '.join(missing)} that {ds} lacks: `sma dataset pull` first, then "
                         "add your matrices / campaigns again")
    if hf(f"upload-large-folder {repo} {ds} --repo-type=dataset --num-workers=4", retries=3):
        raise SystemExit("upload failed: check `hf auth whoami` and the network (the upload resumes when rerun)")
    print(f"published: https://huggingface.co/datasets/{repo}")


# ------------------------------------------------------------------ runs
def add_campaign(campaign: str, ds_dir: str) -> tuple[int, int]:
    """Append a campaign's runs (dedup by run_id). Returns (added, excluded)."""
    cdir, ds = Path(campaign), Path(ds_dir)
    ds.mkdir(parents=True, exist_ok=True)
    params = json.loads((cdir / "campaign.json").read_text())
    system = Path(params["system"])
    m = _matrix_entry(ds, json.loads((system / "system.json").read_text())["sha256"]["A.csr"])
    mname = m["name"] if m else system.name
    rows = _read_jsonl(ds / "runs.jsonl")
    seen = {r["run_id"] for r in rows}
    exclude = json.loads((ds / "excluded_runs.json").read_text()) if (ds / "excluded_runs.json").exists() else {}
    added = excluded = 0
    for e in _read_jsonl(cdir / "journal.jsonl"):
        r, deck = e.get("result", {}), e.get("deck", {})
        if e["id"] in seen or not e.get("charged", True) or r.get("infra_error"):
            continue
        if e["id"] in exclude:
            excluded += 1
            continue
        when = _run_date(e["id"])
        row = {"matrix": mname, "gpu": r.get("gpu") or "unknown",
               "k": params["solves_per_setup"], "tol": params["tol"], "lib": deck.get("lib"),
               "lib_version": r.get("lib_version"), "solver": deck.get("solver"),
               "deck": yaml.safe_dump({k: v for k, v in deck.items() if k != "comment"}, sort_keys=False),
               "valid": bool(e.get("valid")),
               "cost_s": e.get("cost"),
               **{k: r.get(k) for k in ("t_setup_median", "t_setup_min", "t_setup_max", "t_solve_median",
                                        "t_solve_min", "t_solve_max", "iterations", "true_relres",
                                        "gpu_mem_peak_bytes", "operator_complexity", "grid_complexity",
                                        "levels", "level_rows", "level_nnz")},
               "error": scrub(r.get("error") or "")[:2000],
               "setup_repeats": params.get("setup_repeats"), "solve_repeats": params.get("solve_repeats"),
               # node: exclusive | shared (shared-node timings are noisier: the best only when no exclusive run exists)
               "node": e.get("node"), "cuda": ((e.get("stack") or {}).get("cuda") or {}).get("version"),
               "nvidia_driver": r.get("nvidia_driver"), "gpu_toolkit": _toolkit(e.get("stack")),
               "gpu_driver": r.get("gpu_driver") or r.get("nvidia_driver"), "stack": e.get("stack"),
               "date": when.isoformat() if when else None, "run_id": e["id"], "campaign": cdir.name,
               "sma_commit": e.get("sma_commit") or ""}
        rows.append({k: row.get(k) for k in RUN_FIELDS})
        seen.add(e["id"])
        added += 1
    _write_jsonl(ds / "runs.jsonl", rows)
    return added, excluded


# ------------------------------------------------------------------ best + card
READABLE = ("time_per_solve_ms", "iterations", "setup_ms", "valid")


def _readable(r: dict) -> dict:
    """Columns a person reads first in the dataset viewer: cost in ms (time per solve; with k > 0 it includes
    the setup share), iterations, setup in ms, validity."""
    ms = lambda x: round(x * 1e3, 2) if isinstance(x, (int, float)) else None
    return {"time_per_solve_ms": ms(r.get("cost_s")), "iterations": r.get("iterations"),
            "setup_ms": ms(r.get("t_setup_median")), "valid": r.get("valid", True)}


def build(ds_dir: str) -> list[dict]:
    ds = Path(ds_dir)
    # The best of a (matrix, gpu, k, tol) group comes from its exclusive-node runs (shared-node timings are
    # noisier); a group with shared-node runs only takes its best from them, flagged node = shared.
    runs = [r for r in _read_jsonl(ds / "runs.jsonl") if r["valid"] and r["cost_s"]]
    groups: dict[tuple, list[dict]] = {}
    for r in runs:
        groups.setdefault((r["matrix"], r["gpu"], r["k"], r["tol"]), []).append(r)
    for key, rs in groups.items():
        excl = [r for r in rs if r.get("node") != "shared"]
        groups[key] = excl or rs
    best = []
    tested: dict[tuple, int] = {}
    allruns = _read_jsonl(ds / "runs.jsonl")
    for r in allruns:
        key = (r["matrix"], r["gpu"], r["k"], r["tol"])
        tested[key] = tested.get(key, 0) + 1
    shutil.rmtree(ds / "best", ignore_errors=True)
    for (m, gpu, k, tol), rs in sorted(groups.items()):
        b = min(rs, key=lambda r: r["cost_s"])
        same = [r for r in rs if r["deck"] == b["deck"]]
        path = ds / "best" / m / _slug(gpu) / f"k{k}_tol{tol:g}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(b["deck"])
        best.append({"matrix": m, "gpu": gpu, **_readable(b), "k": k, "tol": tol, "lib": b["lib"],
                     "solver": b["solver"], "cost_s": b["cost_s"], "t_setup_median": b["t_setup_median"],
                     "t_solve_median": b["t_solve_median"],
                     "repeats_of_this_deck": len(same),
                     "cost_s_all_repeats": sorted(r["cost_s"] for r in same),
                     "node": "shared" if b.get("node") == "shared" else "exclusive",
                     "deck": b["deck"], "deck_file": str(path.relative_to(ds)), "run_id": b["run_id"],
                     "configs_tested": tested[(m, gpu, k, tol)]})
    _write_jsonl(ds / "best.jsonl", best)
    # runs: the same readable columns first (viewer), raw seconds kept
    _write_jsonl(ds / "runs.jsonl", [{"matrix": r["matrix"], "gpu": r["gpu"], **_readable(r),
                                     **{k: v for k, v in r.items() if k not in ("matrix", "gpu") and k not in READABLE},
                                     "error": scrub(r.get("error") or "")}  # rows added before a scrub fix too
                                    for r in allruns])
    (ds / "README.md").write_text(_card(ds, best))
    return best


def _card(ds: Path, best: list[dict]) -> str:
    mats = _read_jsonl(ds / "matrices.jsonl")
    runs = _read_jsonl(ds / "runs.jsonl")
    gpus = sorted({r["gpu"] for r in runs})
    lines = [
        "---",
        "license: cc-by-4.0",
        "pretty_name: GPU AMG solver configurations",
        "tags: [sparse-matrix, linear-solver, algebraic-multigrid, gpu, hpc]",
        "configs:",
        "- config_name: best",
        "  data_files: best.jsonl",
        "  default: true",
        "- config_name: runs",
        "  data_files: runs.jsonl",
        "- config_name: matrices",
        "  data_files: matrices.jsonl",
        "---",
        "",
        "# GPU AMG solver configurations",
        "",
        "Sparse linear systems from applications (the origin of each is given), and for each GPU every Krylov +",
        "algebraic multigrid configuration that was benchmarked on them (hypre BoomerAMG, Trilinos MueLu, PETSc GAMG),",
        "with the fastest valid one per matrix, GPU, solves-per-setup k and tolerance.",
        "",
        "## Best configuration per matrix and GPU",
        "",
        "| matrix | GPU | k | tol | time per solve | library | solver | iterations | deck |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for b in best:
        shared = " (shared node)" if b.get("node") == "shared" else ""
        lines.append(f"| {b['matrix']} | {b['gpu']} | {b['k']} | {b['tol']:g} | {b['cost_s'] * 1e3:.2f} ms{shared} | "
                     f"{b['lib']} | {b['solver']} | {b['iterations']} | [{Path(b['deck_file']).name}]"
                     f"({b['deck_file']}) |")
    lines += ["", "## Matrices", "",
              "| matrix | rows | nonzeros | MatrixMarket size | detected blocks (rows [start, end)) | origin |",
              "|---|---|---|---|---|---|"]
    for m in mats:
        size = f"{m['mtx_bytes'] / 1e9:.2f} GB" if m.get("mtx_bytes") else f"{m.get('mtx_gz_bytes', 0) / 1e9:.2f} GB (gz)"
        bd = m.get("blocks_detected", {}).get("multi_feature", {}).get("blocks")
        bdt = ", ".join(f"{k} [{a}, {b})" for k, (a, b) in bd.items()) if bd else "-"
        lines.append(f"| {m['name']} | {m['nrows']:,} | {m['nnz']:,} | {size} | {bdt} | {m['origin']} |")
    lines += [
        "", f"{len(runs)} configurations in total, GPUs: {', '.join(gpus)}.", "",
        "## How a configuration is measured", "",
        "- The matrix and right-hand side are uploaded once to the GPU; then untimed warm-up(s) (setup + solve),",
        "  S timed setups and N timed solves from x0 = 0 (`setup_repeats`, `solve_repeats`); medians are used.",
        "- `cost_s` = (t_setup + k t_solve) / k with k = solves per setup; k = 0 means the solve time only.",
        "- `valid`: the TRUE relative residual ||b - A x|| / ||b||, recomputed in double on the host, is <= `tol`",
        "  for every timed solve (and peak GPU memory within the limit).",
        "- Only GPU options are used (host-only smoothers etc. are refused; the coarsest-level solve may run on",
        "  the host; host setup options only when k = 0).",
        "",
        "## Files", "",
        "- `best.jsonl`: best valid configuration per (matrix, gpu, k, tol); the deck is also in `best/`.",
        "- `runs.jsonl`: every configuration run, valid or not (`error` says why not); `deck` is the YAML input.",
        "- `matrices.jsonl` + `matrices/<name>/`: `A.mtx.gz` (MatrixMarket, gzip), `A.csr` + `b.vec` (binary CSR,",
        "  format in solver-market-agentic `sma/csr_io.py`), right-hand side, `info.json`.",
        "",
        "A deck uses each library's own parameter names; it runs with the `solver-market-agentic` tools",
        "(`sma dataset get MATRIX`, then `sma run DECK`). Library versions: see `lib_version`.",
        "",
    ]
    return "\n".join(lines)
