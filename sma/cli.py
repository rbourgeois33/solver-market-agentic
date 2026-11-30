"""sma: the single command of solver-market-agentic (`sma-tools` is an alias kept for old campaigns).

For people:
  campaign DIR         run an agent on a tuning campaign (--no-agent: only create it, to run decks by hand)
  dataset COMMAND      the public dataset: pull, get, add-matrix, add-campaign, build, publish
  prepare MATRIX       matrix file -> system directory (binary CSR + analysis)
  build                build the libraries, the drivers and the parameter catalogues on this machine
  worker ACTION        start / stop / status of the GPU worker of a campaign
The toolbox (what the agent uses; you can use it by hand too):
  run DECK --why ...   benchmark one deck (1 unit of budget)
  status, report       budget and best so far / chart + ranked table
  params LIB           every parameter LIB accepts; --gpu: the GPU rules
  gpu-check DECK       GPU status of every value of a deck (no run)
  split-stats SYSTEM   exact statistics of a split into contiguous row blocks
  shell 'SCRIPT'       a shell script confined to the campaign's decks/ and work/
Every command has --help.
"""
import argparse
import json
import os
import sys
from pathlib import Path


def cmd_prepare(a):
    from . import slurm
    if a.mode == "local":
        from .analyze import prepare, summary
        r = prepare(a.matrix, a.rhs, a.out, a.eigs, a.force)
        print(json.dumps({k: v for k, v in r["system"].items() if k != "timings_s"}, indent=1))
        print(summary(r["analysis"]))
        print(f"system ready: {Path(a.out).resolve()}")
        return 0
    from .convert import SYNTHETIC
    matrix = a.matrix if SYNTHETIC.match(a.matrix) else str(Path(a.matrix).resolve())
    cmd = ["sma", "prepare", matrix, "--out", str(Path(a.out).resolve()),
           "--rhs", a.rhs if a.rhs in ("ones", "zeros") else str(Path(a.rhs).resolve()), "--mode", "local",
           *(["--eigs"] if a.eigs else []), *(["--force"] if a.force else [])]
    return slurm.run_and_wait(a.on, cmd, f"sma-prepare-{Path(a.out).name}", slurm.job_options(a))


def cmd_split_stats(a):
    """Exact per-block statistics of one split (e.g. to check a boundary read in the analysis zoom)."""
    from .analyze import block_stats
    from .csr_io import read_csr
    csr = Path(a.system) / "A.csr" if Path(a.system).is_dir() else Path(a.system)
    names = None
    if a.deck:
        from . import deck as deckmod
        sp = deckmod.load(a.deck).get("split") or {}
        if not sp:
            raise SystemExit(f"{a.deck} has no split:")
        names, at = list(sp), [r[0] for r in list(sp.values())[1:]]
    else:
        at = [int(x) for x in a.at.split(",")]
    print(json.dumps(block_stats(read_csr(csr, mmap=False), at, names), indent=1))


def _campaign(a):
    from .campaign_state import Campaign
    c = a.campaign or os.environ.get("SMA_CAMPAIGN")
    if not c:
        raise SystemExit("--campaign DIR (or export SMA_CAMPAIGN=DIR) is required")
    return Campaign(c)


def cmd_run(a):
    from .campaign_state import short
    from .deck import DeckError
    c = _campaign(a)
    try:
        e = c.submit_and_wait(a.deck, a.why, timeout=a.timeout)
    except DeckError as err:
        raise SystemExit(f"deck rejected (no budget used): {err}")
    print(json.dumps(short(e, c), indent=2))


def cmd_status(a):
    from .campaign_state import short
    c = _campaign(a)
    j, best = c.journal(), c.best()
    print(json.dumps({"budget": c.params["budget"], "used": c.used(), "remaining": c.remaining(),
                      "valid_runs": sum(e["valid"] for e in j),
                      "best": short(best, c) if best else None, "params": c.params}, indent=2))


def cmd_worker(a):
    from .worker import control
    c = _campaign(a)
    if a.action == "start":
        r = control.start(c.dir, c.params["system"], a.mode, a.time, a.idle_timeout, exclusive=not a.no_exclusive)
    elif a.action == "stop":
        r = control.stop(c.dir)
    else:
        r = control.status(c.dir)
    print(json.dumps(r, indent=2))


def cmd_report(a):
    from .report import report
    png, md = report(str(_campaign(a).dir))
    print(f"chart: {png}\ntable: {md}")


def cmd_build(a):
    from . import slurm
    from .build import build
    if (a.on != "cpu" or a.partition) and not a.drivers:
        raise SystemExit("--on / --partition apply to `sma build --drivers` only (a full build needs a CPU job with "
                         "internet access, then a GPU job)")
    return build(a.mode, a.rebuild, a.step, a.drivers, a.on, slurm.job_options(a))


def cmd_catalog(a):
    from .catalog import build
    build(a.launcher, a.libs.split(","), a.parse_only)


def cmd_params(a):
    if a.gpu:
        from .gpu import show as gpu_show
        print(gpu_show(a.lib))
        return
    from .catalog import show
    print(show(a.lib, a.grep, a.section, a.full, a.all))


def cmd_shell(a):
    from .shell import run
    return run(_campaign(a).dir, a.script, a.timeout)


def cmd_gpu_check(a):
    from . import deck as deckmod
    from .gpu import classify, is_refused
    k = _campaign(a).params["solves_per_setup"] if (a.campaign or os.environ.get("SMA_CAMPAIGN")) else 0
    findings = classify(deckmod.load(a.deck), setup_measured=k > 0)
    for f in findings:
        f["refused"] = is_refused(f, k > 0)
    print(json.dumps(findings, indent=1))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["campaign"]:  # these two have their own parsers
        from .campaign import main as run
        return run(argv[1:])
    if argv[:1] == ["dataset"]:
        from .dataset_cli import main as run
        return run(argv[1:])
    from . import slurm
    from .deck import LIBS
    from functools import partial
    from . import HelpFormatter
    p = argparse.ArgumentParser(prog="sma", description=__doc__, usage="sma COMMAND [options]",
                                formatter_class=HelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True, metavar="COMMAND", help=argparse.SUPPRESS)
    sub.add_parser = partial(sub.add_parser, formatter_class=HelpFormatter)
    sub.add_parser("campaign", add_help=False)  # dispatched above; listed for the usage error message
    sub.add_parser("dataset", add_help=False)
    mode = dict(choices=["slurm", "local"], default="slurm",
                help="slurm: in a Slurm job, waiting for it; local: on this machine")

    s = sub.add_parser("prepare", help="matrix file -> system directory (binary CSR + analysis), in a CPU job")
    s.add_argument("matrix", help="MatrixMarket (.mtx), PETSc binary or .csr; or a built-in test matrix: "
                                  "poisson2d:N, poisson3d:N")
    s.add_argument("--out", required=True, help="system directory to write")
    s.add_argument("--rhs", default="ones", help="ones | zeros | file (.mtx, PETSc binary, .vec)")
    s.add_argument("--eigs", action="store_true", help="also Lanczos eigenvalue estimates (slower)")
    s.add_argument("--force", action="store_true", help="redo even if the directory holds this system")
    s.add_argument("--mode", **mode)
    slurm.add_job_args(s, "the conversion + analysis job")
    s.set_defaults(func=cmd_prepare)

    s = sub.add_parser("split-stats", help="exact per-block statistics of a split (contiguous row blocks)")
    s.add_argument("system", help="system directory (or its A.csr)")
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--at", help="first row of each block after the first, e.g. 9000 or 9000,10500")
    g.add_argument("--deck", help="a deck with split: (its names are used)")
    s.set_defaults(func=cmd_split_stats)

    s = sub.add_parser("run", help="benchmark ONE deck (uses 1 unit of budget)")
    s.add_argument("deck")
    s.add_argument("--why", required=True, help="hypothesis this configuration tests")
    s.add_argument("--campaign")
    s.add_argument("--timeout", type=float, default=900, help="seconds for the run once started")
    s.set_defaults(func=cmd_run)

    s = sub.add_parser("status", help="budget and best configuration so far")
    s.add_argument("--campaign")
    s.set_defaults(func=cmd_status)

    s = sub.add_parser("report", help="evolution chart (report.png) + ranked table (report.md)")
    s.add_argument("--campaign")
    s.set_defaults(func=cmd_report)

    s = sub.add_parser("build", help="build libraries (spack, cache reuse) + drivers + catalogues on this machine")
    s.add_argument("--mode", **mode)
    s.add_argument("--drivers", action="store_true", help="rebuild only the drivers")
    slurm.add_job_args(s, "the driver build job (with --drivers)")
    s.add_argument("--rebuild", action="store_true", help="uninstall the GPU stack first (needs SMA_ALLOW_REBUILD=1)")
    s.add_argument("--step", choices=["concretize", "install", "drivers", "stack"], help=argparse.SUPPRESS)  # inside the jobs
    s.set_defaults(func=cmd_build)

    s = sub.add_parser("catalog", help="build the parameter catalogues from the installed libraries (GPU node)")
    s.add_argument("--launcher", default=os.environ.get("SMA_DRIVER_LAUNCHER", ""),
                   help="prefix for the drivers (default $SMA_DRIVER_LAUNCHER)")
    s.add_argument("--libs", default=",".join(LIBS))
    s.add_argument("--parse-only", action="store_true",
                   help="rebuild the catalogues from the raw dumps already made (no driver run: no GPU needed)")
    s.set_defaults(func=cmd_catalog)

    s = sub.add_parser("params", help="every parameter a library accepts (names, types, defaults, docs)")
    s.add_argument("lib", choices=LIBS)
    s.add_argument("--grep", help="regex on name or doc")
    s.add_argument("--section", help="hypre: amg|pcg|gmres|fgmres|bicgstab; muelu: muelu|ifpack2|belos[:Solver]|"
                                     "amesos2|teko; petsc: substring of the help section title")
    s.add_argument("--full", action="store_true", help="full doc text")
    s.add_argument("--all", action="store_true", help="also host-only / do-not-try values and options that only "
                                                     "exist with host-only types")
    s.add_argument("--gpu", action="store_true", help="the GPU rules (with evidence), host setup options and the "
                                                     "do-not-try list")
    s.set_defaults(func=cmd_params)

    s = sub.add_parser("shell", help="run a shell script confined to the campaign's decks/ and work/ (loops, sed, ...)")
    s.add_argument("script")
    s.add_argument("--campaign")
    s.add_argument("--timeout", type=float, default=600)
    s.set_defaults(func=cmd_shell)

    s = sub.add_parser("gpu-check", help="GPU status of every value of a deck, and whether it would be refused (no run)")
    s.add_argument("deck")
    s.add_argument("--campaign", help="campaign, for k (host setup is refused when k > 0); default k = 0")
    s.set_defaults(func=cmd_gpu_check)

    from .worker.control import IDLE_TIMEOUT
    s = sub.add_parser("worker", help="start/stop/status of the GPU bench worker")
    s.add_argument("action", choices=["start", "stop", "status"])
    s.add_argument("--campaign")
    s.add_argument("--mode", choices=["slurm", "local"], default="slurm",
                   help="slurm: a Slurm job; local: a process on this machine")
    s.add_argument("--time", default="02:00:00", help="Slurm time limit")
    s.add_argument("--idle-timeout", type=int, default=IDLE_TIMEOUT,
                   help="exit after this many idle seconds")
    s.add_argument("--no-exclusive", action="store_true",
                   help="share the node (cheaper, noisier; benchmarks are exclusive by default)")
    s.set_defaults(func=cmd_worker)

    a = p.parse_args(argv)
    return a.func(a) or 0


if __name__ == "__main__":
    sys.exit(main())
