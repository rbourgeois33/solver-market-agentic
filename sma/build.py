"""sma-tools build: libraries (spack, cache reuse) + the three drivers + parameter catalogues.

Two steps, each runnable on its own with --step:
  concretize  render the spack environment for this machine, concretize, fetch the sources of what is
              not installed (needs internet; GPU nodes are often offline)
  install     spack install, build the drivers, build the catalogues (needs a GPU: configure tests
              of CUDA libraries run GPU code)
Mode slurm: concretize in a CPU job, install in a GPU job after it (machines/<machine>/{cpu,gpu}.slurm);
the command waits for both and reports. Mode local (a machine with a GPU and internet): both steps here.
--drivers rebuilds only the drivers (CPU job in mode slurm).

spack reuses what is installed: a build with nothing to change is quick. --rebuild (uninstall the
GPU stack first, ~1 h) needs SMA_ALLOW_REBUILD=1 in the environment: the agent cannot trigger it.
Every build is appended to $SMA_WORK/env/build_log.md.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import time

from . import REPO_DIR, slurm, sma_work

STACK = "kokkos kokkos-kernels umpire camp hypre petsc trilinos"


def _log(entry: str) -> None:
    p = sma_work() / "env" / "build_log.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as f:
        f.write(f"\n## {time.strftime('%Y-%m-%d %H:%M')} sma-tools build\n{entry}\n")


def _run(cmd: str) -> int:
    print("+", cmd, flush=True)
    return subprocess.run(["bash", "-c", cmd], cwd=REPO_DIR).returncode


def step(name: str, rebuild: bool) -> int:
    """One build step, in this process."""
    env = f"spack env activate {sma_work() / 'env'} &&"
    if name == "concretize":
        from .spackenv import render
        render(os.environ["SMA_MACHINE"], None, os.cpu_count() or 8)
        rc = _run(f"{env} spack concretize -f")
        if rc:
            return rc
        out = subprocess.run(["bash", "-c", f"{env} spack fetch -m"], cwd=REPO_DIR, capture_output=True, text=True)
        print(out.stdout[-3000:], out.stderr[-3000:], flush=True)
        # spack fails when there is nothing to fetch (everything installed): a success here
        return 0 if out.returncode == 0 or "no uninstalled specs" in out.stdout + out.stderr else out.returncode
    if name == "install":
        rc = _run(f"{env} spack uninstall -y -a --dependents {STACK}") if rebuild else 0
        rc = rc or _run(f"{env} spack install --fail-fast") or _run("drivers/build.sh")
        return rc or _run("sma-tools catalog")
    if name == "drivers":
        return _run("drivers/build.sh")
    raise SystemExit(f"unknown step {name}")


def build(mode: str, rebuild: bool, only: str | None = None, drivers: bool = False) -> int:
    if rebuild and os.environ.get("SMA_ALLOW_REBUILD") != "1":
        raise SystemExit("--rebuild uninstalls the GPU stack (~1 h): set SMA_ALLOW_REBUILD=1 to confirm")
    if not shutil.which("spack"):
        raise SystemExit("spack not found: install it once (README, 'Install') and source machines/<machine>/env.sh")
    rb = ["--rebuild"] if rebuild else []
    if only:  # inside a job, or by hand
        return step(only, rebuild)
    if mode == "local":
        steps = ["drivers"] if drivers else ["concretize", "install"]
        rc = 0
        for s in steps:
            rc = rc or step(s, rebuild)
        _log(("OK" if rc == 0 else "FAILED") + f" (local: {', '.join(steps)})")
        return rc
    if drivers:
        rc = slurm.run_and_wait("cpu", ["sma-tools", "build", "--step", "drivers"], "sma-drivers")
        _log(("OK" if rc == 0 else "FAILED") + " (drivers)")
        return rc
    j1 = slurm.sbatch("cpu", ["sma-tools", "build", "--step", "concretize"], "sma-concretize")
    j2 = slurm.sbatch("gpu", ["sma-tools", "build", "--step", "install", *rb], "sma-build",
                      [f"--dependency=afterok:{j1}", "--time=02:00:00"])
    print(f"submitted: concretize + fetch job {j1}, GPU build job {j2} (waiting; logs in {slurm.log_dir()})",
          flush=True)
    states = slurm.wait([j1, j2])
    ok = all(s == "COMPLETED" for s in states.values())
    report = (f"jobs: {j1} {states[j1]}, {j2} {states[j2]} (rebuild={rebuild})\n"
              f"concretize log: {slurm.log_of(j1)}\nGPU build log: {slurm.log_of(j2)}\n"
              f"--- end of the {'GPU build' if states[j1] == 'COMPLETED' else 'concretize'} log ---\n"
              + slurm.tail(slurm.log_of(j2 if states[j1] == "COMPLETED" else j1)))
    print(report)
    _log(("OK" if ok else "FAILED") + "\n```\n" + report + "\n```")
    return 0 if ok else 1
