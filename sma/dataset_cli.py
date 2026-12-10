"""sma dataset: the public dataset (Hugging Face): matrices, and the results of finished campaigns.
See docs/dataset.md.

  sma dataset get NAME [--out DIR]          download one matrix as a system directory ready for a campaign

Publishing a study (the campaigns of one matrix on one GPU, one per library), two commands:
  sma dataset add-study CAMPAIGN_DIR... [--expert CAMPAIGN_DIR:RUN_ID --expert-label TEXT]
  sma dataset push --yes --message 'Add study MATRIX on GPU'
add-study refreshes the local copy from Hugging Face, checks the campaigns ran on a dataset matrix, writes the
rows of every charged run (replacing older rows of the same matrix, GPU, library and kind), the run files and the
reasoning, and prints the push command. push uploads what changed in one commit
(shows the list; without --yes it asks).

--dir DIR: the local copy (default $SMA_WORK/dataset); --repo OWNER/NAME (default $SMA_HF_REPO, else the
project's public dataset).
"""
from __future__ import annotations

import argparse
import os
import sys
from functools import partial
from pathlib import Path

from . import HelpFormatter, sma_work
from . import dataset as D


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="sma dataset", description=__doc__, formatter_class=HelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser = partial(sub.add_parser, formatter_class=HelpFormatter)

    def common(s):
        s.add_argument("--dir", default=None, help="local copy of the dataset (default $SMA_WORK/dataset)")
        s.add_argument("--repo", default=os.environ.get("SMA_HF_REPO", D.DEFAULT_REPO),
                       help=f"Hugging Face dataset OWNER/NAME (default $SMA_HF_REPO, else {D.DEFAULT_REPO})")

    s = sub.add_parser("get", help="download one matrix as a system directory")
    s.add_argument("name")
    s.add_argument("--out", default=None, help="system directory (default $SMA_WORK/data/NAME)")
    common(s)

    s = sub.add_parser("add-study", help="format finished campaigns (one matrix, one GPU) into the local copy")
    s.add_argument("campaigns", nargs="*", metavar="CAMPAIGN_DIR", help="one campaign per library")
    s.add_argument("--expert", metavar="CAMPAIGN_DIR:RUN_ID",
                   help="a valid run measured by sma used as the reference (speedup_vs_expert)")
    s.add_argument("--expert-label", help="what the reference is, e.g. 'MyApp 2.1 default solver' (with --expert)")
    s.add_argument("--gpu-dir", help="folder name of the GPU (default: from its name, e.g. h100, mi250x)")
    s.add_argument("--offline", action="store_true",
                   help="do not refresh the local copy from Hugging Face first (it must be up to date)")
    common(s)

    s = sub.add_parser("push", help="upload what changed in the local copy, in one commit")
    s.add_argument("--message", help="commit message (default 'Update results')")
    s.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    s.add_argument("--delete", action="append", default=[], metavar="PATH",
                   help="also delete this file of the repository (already removed from the local copy); repeatable")
    common(s)

    a = p.parse_args(argv)
    ds = Path(a.dir or sma_work() / "dataset")
    if a.cmd == "get":
        print("system:", D.get(a.name, str(ds), a.repo, a.out or str(sma_work() / "data" / a.name)))
        return 0
    from . import publish as P
    if a.cmd == "add-study":
        P.add_study(a.campaigns, a.expert, a.expert_label, a.gpu_dir, ds, a.repo, a.offline)
        return 0
    return P.push(ds, a.repo, a.message, a.yes, a.delete)


if __name__ == "__main__":
    sys.exit(main())
