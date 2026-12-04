"""sma dataset: the public dataset of matrices (Hugging Face), maintained by hand. See docs/dataset.md.

  sma dataset get NAME [--out DIR]          download one matrix as a system directory ready for a campaign
--dir DIR: where the downloaded files go (default $SMA_WORK/dataset); --repo OWNER/NAME (default
$SMA_HF_REPO, else the project's public dataset).
"""
from __future__ import annotations

import argparse
import os
import sys
from functools import partial

from . import HelpFormatter, sma_work
from . import dataset as D


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="sma dataset", description=__doc__, formatter_class=HelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser = partial(sub.add_parser, formatter_class=HelpFormatter)
    s = sub.add_parser("get", help="download one matrix as a system directory")
    s.add_argument("name")
    s.add_argument("--out", default=None, help="system directory (default $SMA_WORK/data/NAME)")
    s.add_argument("--dir", default=None, help="where the downloaded files go (default $SMA_WORK/dataset)")
    s.add_argument("--repo", default=os.environ.get("SMA_HF_REPO", D.DEFAULT_REPO),
                   help=f"Hugging Face dataset OWNER/NAME (default $SMA_HF_REPO, else {D.DEFAULT_REPO})")
    a = p.parse_args(argv)
    ds = a.dir or str(sma_work() / "dataset")
    print("system:", D.get(a.name, ds, a.repo, a.out or str(sma_work() / "data" / a.name)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
