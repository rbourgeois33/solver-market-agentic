"""sma: the single command of solver-market-agentic.

For people:
  campaign DIR         run an agent on a tuning campaign (--no-agent: only create it, to run decks by hand)
  dataset get NAME     download a matrix of the public dataset (Hugging Face) as a system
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
  derive BASE NEW      a deck from another one, key by key (--set/--unset/--sweep), validated
  runs                 one line per run (cost, iterations, relres, reason, why)
  show RUN [RUN2]      one run in detail (per-solve times, residual history, deck), or two compared
  log RUN              digest of the run's library output (log_view, ksp_view, monitor, hypre, MueLu)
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
        r = prepare(a.matrix, a.rhs, a.out, a.eigs, a.force, project=not a.no_project_rhs)
        print(json.dumps({k: v for k, v in r["system"].items() if k != "timings_s"}, indent=1))
        print(summary(r["analysis"]))
        print(f"system ready: {Path(a.out).resolve()}")
        return 0
    from .convert import SYNTHETIC
    matrix = a.matrix if SYNTHETIC.match(a.matrix) else str(Path(a.matrix).resolve())
    cmd = ["sma", "prepare", matrix, "--out", str(Path(a.out).resolve()),
           "--rhs", a.rhs if a.rhs in ("ones", "zeros") else str(Path(a.rhs).resolve()), "--mode", "local",
           *(["--eigs"] if a.eigs else []), *(["--force"] if a.force else []),
           *(["--no-project-rhs"] if a.no_project_rhs else [])]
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
        raise SystemExit("--on / --partition apply to `sma build --drivers` only (a full build is a CPU job, then a "
                         "GPU job, with the downloads on this node)")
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


def _campaign_dir_opt(a) -> Path | None:
    c = getattr(a, "campaign", None) or os.environ.get("SMA_CAMPAIGN")
    if c:
        return Path(c)
    return Path.cwd() if (Path.cwd() / "campaign.json").exists() else None


def cmd_derive(a):
    from .deck import DeckError
    from .derive import derive
    cdir = _campaign_dir_opt(a)
    try:
        print(derive(a.base, a.out, a.set or [], a.unset or [], a.sweep or [], a.comment,
                     cdir / "decks" if cdir else None, a.force))
    except DeckError as e:
        raise SystemExit(f"derive: {e}")


def cmd_runs(a):
    from .runview import runs_table
    print(runs_table(_campaign(a).journal(), a.sort, a.valid, a.lib, a.grep))


def cmd_show(a):
    from .runview import compare_runs, find_run, show_run
    c = _campaign(a)
    j = c.journal()
    e = find_run(j, a.run)
    print(compare_runs(c.dir, e, find_run(j, a.run2)) if a.run2 else show_run(c.dir, e))


def cmd_log(a):
    from .logdigest import log_digest
    from .runview import find_run
    c = _campaign(a)
    e = find_run(c.journal(), a.run)
    print(log_digest(c.dir / "runs" / e["id"] / "lib.log", a.top))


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
    s.add_argument("--no-project-rhs", action="store_true",
                   help="keep b as given even when it is incompatible with a singular A (by default, b is "
                        "projected onto range(A) when the constant vector spans both null spaces, with a warning; "
                        "the original is kept as b.orig.vec)")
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
    s.add_argument("--step", choices=["bootstrap", "concretize", "fetch", "install", "drivers", "stack"],
                   help=argparse.SUPPRESS)  # one step here (inside the jobs, or by hand)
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
    s.add_argument("--section", help="hypre: amg|mgr|fsai|pcg|gmres|fgmres|lgmres|cogmres|bicgstab|backend; muelu: muelu|ifpack2|belos[:Solver]|"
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

    s = sub.add_parser("derive", help="a deck from another one, key by key (YAML-aware, validated; no budget)",
                       description="Write NEW from BASE with keys set / removed. A bare KEY is replaced where it "
                                   "already is in BASE; a new key goes to its section (PETSc: ksp_* -> solver_params, "
                                   "mat_*/vec_* -> backend_params, else precond_params; hypre / MueLu: from the "
                                   "catalogue; a MueLu deck's Ifpack2-only key -> precond_params.\"smoother: params\"). "
                                   "SECTION.KEY (solver_params, precond_params, backend_params, split, "
                                   "blocks.<name>) forces the place; PARENT.KEY follows PARENT where it is in BASE "
                                   "(e.g. --sweep \"smoother: params.chebyshev: degree\" 1 2 3). Values use YAML syntax; an empty value is a "
                                   "PETSc flag (log_view=). Examples: sma derive decks/p14.yaml decks/p21.yaml "
                                   "--set mg_levels_ksp_max_it=2 --set ksp_rtol=9e-5 --unset log_view;  "
                                   "sma derive decks/p14.yaml --sweep pc_gamg_threshold 0 0.01 0.02 "
                                   "(writes decks/p14_pc_gamg_threshold0.yaml, ...; NEW may be a pattern with {v}, "
                                   "{stem}, {i}).")
    s.add_argument("base")
    s.add_argument("out", nargs="?", help="output deck (relative names go next to BASE); with --sweep a pattern")
    s.add_argument("--set", action="append", metavar="KEY=VALUE")
    s.add_argument("--unset", action="append", metavar="KEY")
    s.add_argument("--sweep", action="append", nargs="+", metavar=("KEY", "VALUE"),
                   help="one deck per value (several --sweep: every combination)")
    s.add_argument("--comment", help="the deck's comment: field")
    s.add_argument("--force", action="store_true", help="overwrite an existing deck")
    s.add_argument("--campaign")
    s.set_defaults(func=cmd_derive)

    s = sub.add_parser("runs", help="one line per run of the campaign (no budget)")
    s.add_argument("--sort", choices=["time", "cost"], default="time", help="time: in run order; cost: best first")
    s.add_argument("--valid", action="store_true", help="valid runs only")
    s.add_argument("--lib", choices=LIBS)
    s.add_argument("--grep", help="regex on deck name, why and deck content")
    s.add_argument("--campaign")
    s.set_defaults(func=cmd_runs)

    s = sub.add_parser("show", help="one run in detail, or two runs compared (no budget)")
    s.add_argument("run", help="run id, id fragment (e.g. 0472c1), deck name (its latest run), best or last")
    s.add_argument("run2", nargs="?", help="a second run: side-by-side metrics and the deck changes")
    s.add_argument("--campaign")
    s.set_defaults(func=cmd_show)

    s = sub.add_parser("log", help="digest of a run's library output, runs/<id>/lib.log (no budget)")
    s.add_argument("run", help="run id, id fragment, deck name, best or last")
    s.add_argument("--top", type=int, default=15, help="PETSc log_view: events shown")
    s.add_argument("--campaign")
    s.set_defaults(func=cmd_log)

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
