"""sma build: libraries (spack, cache reuse) + the three drivers + parameter catalogues.

Steps (each runnable on its own with --step):
  bootstrap   spack's own tools (clingo) + its package index           here: needs internet
  concretize  render the spack environment for this machine, concretize  CPU job (module paths of the compute nodes)
  fetch       download the sources of what is not installed               here: needs internet
  install     spack install, the drivers, the stack record, the catalogues  GPU job (configure tests of GPU
              libraries run GPU code; the catalogues run the drivers)
Mode slurm (`sma build` on a login node): bootstrap, concretize job, fetch, install job; it waits for the jobs
and reports. Compute nodes never need internet. Mode local (a machine with a GPU and internet): every step here.
--drivers rebuilds only the drivers (CPU job in mode slurm).

spack reuses what is installed: a build with nothing to change is quick. --rebuild (uninstall the
GPU stack first, ~1 h) needs SMA_ALLOW_REBUILD=1 in the environment: the agent cannot trigger it.
Every build is appended to $SMA_WORK/env/build_log.md.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time

from pathlib import Path

from . import REPO_DIR, gpu_backend, slurm, sma_work

STACK = "kokkos kokkos-kernels umpire camp hypre petsc trilinos"
# Recorded with every run (stack.json): what the measured libraries were built from, plus the GPU toolkit
# (spack package cuda or hip, by SMA_GPU_BACKEND).
RECORDED = ("hypre", "petsc", "trilinos", "kokkos", "kokkos-kernels")
# The spack package of each deck library (a run records this package and what it links among the recorded ones).
PACKAGE = {"hypre": "hypre", "petsc": "petsc", "muelu": "trilinos"}


def stack_file() -> Path:
    return sma_work() / "env" / "stack.json"


def write_stack() -> int:
    """$SMA_WORK/env/stack.json: version, spack hash and recorded dependencies (`deps`) of the libraries and GPU
    toolkit the drivers link."""
    out = subprocess.run(["bash", "-c", f"spack -e {sma_work() / 'env'} find --json {' '.join(RECORDED)} {gpu_backend()}"],
                         cwd=REPO_DIR, capture_output=True, text=True)
    if out.returncode:
        print(out.stderr[-2000:], flush=True)
        return out.returncode
    found = json.loads(out.stdout)
    names = {s["name"] for s in found}
    specs = {s["name"]: {"version": s["version"], "spack_hash": s["hash"][:7],
                         "deps": sorted(d["name"] for d in s.get("dependencies", []) if d["name"] in names)}
             for s in found}
    stack_file().write_text(json.dumps(specs, indent=2) + "\n")
    print(f"stack: {stack_file()}: " + ", ".join(f"{k} {v['version']}/{v['spack_hash']}" for k, v in specs.items()))
    return 0


def read_stack() -> dict | None:
    """The recorded stack (None before the first build that writes it)."""
    try:
        return json.loads(stack_file().read_text())
    except (OSError, ValueError):
        return None


def lib_stack(stack: dict | None, lib: str) -> dict | None:
    """The part of the stack a deck library runs on: its package and, transitively, the recorded packages it
    links (petsc: petsc, hypre, kokkos, kokkos-kernels, cuda). A stack.json without `deps` (older build):
    the whole stack."""
    pkg = PACKAGE.get(lib)
    if not stack or pkg not in stack or any("deps" not in v for v in stack.values()):
        return stack
    keep, todo = set(), [pkg]
    while todo:
        n = todo.pop()
        if n not in keep and n in stack:
            keep.add(n)
            todo += stack[n]["deps"]
    return {k: {"version": v["version"], "spack_hash": v["spack_hash"]} for k, v in stack.items() if k in keep}


def _log(entry: str) -> None:
    p = sma_work() / "env" / "build_log.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as f:
        f.write(f"\n## {time.strftime('%Y-%m-%d %H:%M')} sma build\n{entry}\n")


def _run(cmd: str) -> int:
    print("+", cmd, flush=True)
    return subprocess.run(["bash", "-c", cmd], cwd=REPO_DIR).returncode


def _cores() -> int:
    """Cores this process may use (the job's allocation, not the whole node)."""
    return len(os.sched_getaffinity(0)) or 8


def step(name: str, rebuild: bool) -> int:
    """One build step, in this process."""
    env = f"spack env activate {sma_work() / 'env'} &&"
    if name == "bootstrap":
        return _run("spack bootstrap now")
    if name == "concretize":
        from .spackenv import render
        render(os.environ["SMA_MACHINE"])
        return _run(f"{env} spack concretize -f")
    if name == "fetch":
        out = subprocess.run(["bash", "-c", f"{env} spack fetch -m"], cwd=REPO_DIR, capture_output=True, text=True)
        print(out.stdout[-3000:], out.stderr[-3000:], flush=True)
        # spack fails when there is nothing to fetch (everything installed): a success here
        return 0 if out.returncode == 0 or "no uninstalled specs" in out.stdout + out.stderr else out.returncode
    if name == "install":
        rc = _run(f"{env} spack uninstall -y -a --dependents {STACK}") if rebuild else 0
        rc = rc or _run(f"{env} spack install --fail-fast -j {_cores()}") or _run("drivers/build.sh")
        return rc or write_stack() or _run("sma catalog")
    if name == "drivers":
        return _run("drivers/build.sh") or write_stack()
    if name == "stack":
        return write_stack()
    raise SystemExit(f"unknown step {name}")


def _job(kind: str, args: list[str], name: str, options: list[str] = ()) -> int:
    """One step in a Slurm job, waited for; prints the end of its log."""
    print(f"--- {name}: {kind.upper()} job", flush=True)
    return slurm.run_and_wait(kind, ["sma", "build", *args], name, options)


def build(mode: str, rebuild: bool, only: str | None = None, drivers: bool = False, on: str = "cpu",
          options: list[str] = ()) -> int:
    if rebuild and os.environ.get("SMA_ALLOW_REBUILD") != "1":
        raise SystemExit("--rebuild uninstalls the GPU stack (~1 h): set SMA_ALLOW_REBUILD=1 to confirm")
    if not shutil.which("spack"):
        raise SystemExit("spack not found: install it once (README, 'Install') and source machines/<machine>/env.sh")
    if only:  # inside a job, or by hand
        return step(only, rebuild)
    if mode == "local":
        steps = ["drivers"] if drivers else ["bootstrap", "concretize", "fetch", "install"]
        rc = 0
        for s in steps:
            rc = rc or step(s, rebuild)
        _log(("OK" if rc == 0 else "FAILED") + f" (local: {', '.join(steps)})")
        return rc
    if drivers:
        rc = _job(on, ["--step", "drivers"], "sma-drivers", options)
        _log(("OK" if rc == 0 else "FAILED") + " (drivers)")
        return rc
    done = []
    for s in ("bootstrap", "concretize", "fetch", "install"):
        if s == "concretize":
            rc = _job("cpu", ["--step", s], "sma-concretize")
        elif s == "install":
            rc = _job("gpu", ["--step", s, *(["--rebuild"] if rebuild else [])], "sma-build",
                      [*slurm.profile_options("build"), "--time=02:00:00"])
        else:
            print(f"--- {s}: here (needs internet)", flush=True)
            rc = step(s, rebuild)
        done.append(f"{s} {'OK' if rc == 0 else 'FAILED'}")
        if rc:
            break
    report = ", ".join(done) + f" (rebuild={rebuild}); job logs in {slurm.log_dir()}"
    print(report)
    _log(("OK" if rc == 0 else "FAILED") + f": {report}")
    return rc
