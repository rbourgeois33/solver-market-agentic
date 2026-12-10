"""The public dataset of matrices (Hugging Face): `sma dataset get NAME` downloads one matrix as a system
directory. Publishing results: sma/publish.py (`sma dataset add-study`, `push`). See docs/dataset.md.

Layout of the dataset repository:
  README.md                          dataset card (the matrix table)
  matrices.jsonl                     one row per matrix: name, n, nnz, origin, files, sha256, properties
  matrices/<name>/A.csr + b.vec      binary CSR (sma/csr_io.py) and right-hand side, A.mtx.gz (MatrixMarket),
                                     info.json (provenance + analysis), expert decks (expert_<vendor>.yaml)
  results.jsonl, matrices/<name>/results/  published campaigns (sma/publish.py)
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

DEFAULT_REPO = "moletteremi/solver-market-agentic-database"   # the project's public dataset


# ------------------------------------------------------------------ Hugging Face
def hf(args: str, retries: int = 1) -> int:
    """Run the `hf` CLI (from $SMA_HF_SETUP if the machine needs a module; $HF_HOME defaults to
    ~/.cache/huggingface; reading a public dataset needs no token). Proxy errors are transient: retried after 60 s."""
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


def get(name: str, ds_dir: str, repo: str, out: str) -> Path:
    """Download one matrix of the dataset and make it a system directory (A.csr, b.vec, system.json,
    analysis.json) ready for a campaign, checking the sha256 of the binary files."""
    from .convert import sha256
    ds = Path(ds_dir)
    if hf(f"download {repo} --repo-type dataset --local-dir {ds} --include 'matrices/{name}/*'", retries=3):
        raise SystemExit("download failed: check the repository, the matrix name and the network")
    mdir = ds / "matrices" / name
    if not (mdir / "info.json").exists():
        raise SystemExit(f"no matrix {name!r} in {repo} (the matrix table: https://huggingface.co/datasets/{repo})")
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
