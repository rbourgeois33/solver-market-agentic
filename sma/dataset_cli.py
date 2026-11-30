"""sma dataset: the public dataset (matrices + every configuration run + best per GPU), separate from
campaigns. Bring your own matrices; nothing here generates them. See docs/dataset.md.

  sma dataset pull                          download the tables, card and matrix info (not the matrix files)
  sma dataset get NAME [--out DIR]          download one matrix as a system directory ready for a campaign
  sma dataset add-matrix FILE --name NAME --origin TEXT [--blocks TEXT] [--rhs ones|zeros|FILE]
                                            convert + analyze (a CPU job) and package your matrix
  sma dataset refresh-matrix NAME           rewrite NAME's info from its system's current analysis.json
  sma dataset add-campaign CAMPAIGN_DIR...  add the configurations a campaign ran
  sma dataset build                         regenerate best.jsonl, best/ and the card README.md
  sma dataset publish                       upload (refused if the repository has rows the local copy lacks)
Every command takes --dir DIR (local copy, default $SMA_WORK/dataset); pull, get and publish take
--repo OWNER/NAME (default $SMA_HF_REPO, else the project's public dataset).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from functools import partial

from . import HelpFormatter, slurm, sma_work
from . import dataset as D


def main(argv=None) -> int:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--dir", default=None, help="local copy of the dataset (default $SMA_WORK/dataset)")
    repo = argparse.ArgumentParser(add_help=False)
    repo.add_argument("--repo", default=os.environ.get("SMA_HF_REPO", D.DEFAULT_REPO),
                      help=f"Hugging Face dataset OWNER/NAME (default $SMA_HF_REPO, else {D.DEFAULT_REPO})")
    p = argparse.ArgumentParser(prog="sma dataset", description=__doc__, formatter_class=HelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser = partial(sub.add_parser, formatter_class=HelpFormatter)
    sub.add_parser("pull", parents=[common, repo], help="download the tables, card and matrix info")
    s = sub.add_parser("get", parents=[common, repo], help="download one matrix as a system directory")
    s.add_argument("name")
    s.add_argument("--out", default=None, help="system directory (default $SMA_WORK/data/NAME)")
    s = sub.add_parser("add-matrix", parents=[common], help="add your matrix (convert, analyze, package)")
    s.add_argument("file", help="MatrixMarket (.mtx) or PETSc binary")
    s.add_argument("--name", required=True, help="dataset name of the matrix (your choice, unique)")
    s.add_argument("--origin", required=True, help="where it comes from: application, case, discretization...")
    s.add_argument("--blocks", default="", help="unknown blocks in row order, e.g. 'u: rows 0-999; p: rows 1000-1499'")
    s.add_argument("--rhs", default="ones", help="ones | zeros | rhs file")
    s.add_argument("--mode", choices=["slurm", "local"], default="slurm",
                   help="slurm: in a Slurm job, waiting for it; local: here")
    slurm.add_job_args(s, "the conversion + analysis job")
    s = sub.add_parser("refresh-matrix", parents=[common], help="rewrite a matrix's info from its analysis.json")
    s.add_argument("name")
    s.add_argument("--system", default=None, help="system dir (default $SMA_WORK/data/NAME)")
    s = sub.add_parser("add-campaign", parents=[common], help="add the configurations run by campaign(s)")
    s.add_argument("campaigns", nargs="+")
    sub.add_parser("build", parents=[common], help="regenerate best.jsonl, best/ and README.md")
    s = sub.add_parser("publish", parents=[common, repo], help="upload to Hugging Face")
    s.add_argument("--new", action="store_true", help="the repository is new: skip the check against its tables")
    a = p.parse_args(argv)
    ds = a.dir or str(sma_work() / "dataset")

    if a.cmd == "pull":
        D.pull(ds, a.repo)
    elif a.cmd == "get":
        print("system:", D.get(a.name, ds, a.repo, a.out or str(sma_work() / "data" / a.name)))
    elif a.cmd == "add-matrix":
        f = str(Path(a.file).resolve())
        if a.mode == "local":
            print("matrix:", D.new_matrix(f, a.name, a.origin, a.blocks, a.rhs, ds))
            return 0
        cmd = ["sma", "dataset", "add-matrix", f, "--name", a.name, "--origin", a.origin, "--rhs", a.rhs,
               "--blocks", a.blocks, "--dir", ds, "--mode", "local"]
        return slurm.run_and_wait(a.on, cmd, f"sma-matrix-{a.name}", slurm.job_options(a))
    elif a.cmd == "refresh-matrix":
        print("refreshed:", D.add_matrix(a.system or str(sma_work() / "data" / a.name), ds, a.name, refresh=True))
    elif a.cmd == "add-campaign":
        for c in a.campaigns:
            n, x = D.add_campaign(c, ds)
            print(f"{c}: {n} runs added" + (f", {x} excluded (excluded_runs.json)" if x else ""))
        D.build(ds)
    elif a.cmd == "build":
        for b in D.build(ds):
            print(f"{b['matrix']} | {b['gpu']} | k={b['k']} tol={b['tol']:g} | {b['time_per_solve_ms']} ms, "
                  f"{b['iterations']} its, {b['lib']} ({b['configs_tested']} configs)")
    elif a.cmd == "publish":
        D.publish(ds, a.repo, a.new)
    return 0


if __name__ == "__main__":
    sys.exit(main())
