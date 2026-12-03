"""Slurm jobs of the tools. A machine profile (machines/<machine>/) provides two job scripts that set the
node shape and run their arguments: cpu.slurm (CPU work: conversion, analysis, concretization, driver
builds) and gpu.slurm (one GPU: library builds, catalogues, the bench worker). Nothing user-specific is
in them: the account comes from Slurm's own SBATCH_ACCOUNT variable, logs go to $SMA_WORK/logs.
A profile may add sbatch options per kind of job in its env.sh: $SMA_SBATCH_CPU, $SMA_SBATCH_GPU, and
$SMA_SBATCH_BUILD for the library build job (e.g. the node shape of one of several GPU types).
"""
from __future__ import annotations

import os
import shlex
import subprocess
import time
from pathlib import Path

from . import REPO_DIR, sma_work

TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED", "ENDED"}
OK = {"COMPLETED"}
EXIT_MARK = "sma: job exit code "  # last line of every job log (sbatch below): the outcome without sacct


def machine_script(kind: str) -> Path:
    """machines/$SMA_MACHINE/<kind>.slurm (kind: cpu | gpu)."""
    m = os.environ.get("SMA_MACHINE")
    if not m:
        raise SystemExit("SMA_MACHINE is not set: source machines/<machine>/env.sh")
    p = REPO_DIR / "machines" / m / f"{kind}.slurm"
    if not p.exists():
        raise SystemExit(f"{p} missing: machine profile {m} has no {kind} job script")
    return p


def log_dir() -> Path:
    d = sma_work() / "logs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def profile_options(name: str) -> list[str]:
    """sbatch options the machine profile adds to one kind of job: $SMA_SBATCH_<NAME> (CPU, GPU, BUILD)."""
    return shlex.split(os.environ.get(f"SMA_SBATCH_{name.upper()}", ""))


_NAMES: dict[str, str] = {}  # job id -> job name, for the log path of a job that never started


def sbatch(kind: str, cmd: list[str], name: str, options: list[str] = (), output: str | None = None) -> str:
    """Submit `cmd` in the machine's <kind> job script; returns the job id. Options: the profile's
    $SMA_SBATCH_<KIND>, then `options` (which win)."""
    wrapped = ["bash", "-c", f'"$@"; rc=$?; echo "{EXIT_MARK}$rc"; exit $rc', "sma-job", *cmd]
    out = subprocess.run(
        ["timeout", "100", "sbatch", "--parsable", f"--job-name={name}",
         f"--output={output or log_dir() / '%x-%j.out'}", *profile_options(kind), *options,
         str(machine_script(kind)), *wrapped],
        cwd=REPO_DIR, capture_output=True, text=True)
    if out.returncode != 0:
        msg = out.stderr.strip() or out.stdout.strip()
        if "account" in msg.lower():
            msg += ("\n\nSet the Slurm account to use (Slurm reads it from the environment), e.g.\n"
                    "  export SBATCH_ACCOUNT=<account>      # in this shell, or in machines/<machine>/env.sh")
        raise SystemExit(f"sbatch failed: {msg}")
    job = out.stdout.strip().split(";")[0]
    _NAMES[job] = name
    return job


def log_of(job: str) -> Path:
    return next(log_dir().glob(f"*-{job}.out"), log_dir() / f"{_NAMES.get(job, 'sma')}-{job}.out")


def state(job: str) -> str:
    """The job's state: squeue while it is queued or running, then sacct. Without accounting (sacct missing or
    failing, as on some sites): the exit code the job printed in its log, else ENDED (killed: time limit, scancel,
    node failure)."""
    q = subprocess.run(["squeue", "-h", "-j", job, "-o", "%T"], capture_output=True, text=True)
    if q.returncode == 0 and q.stdout.strip():
        return q.stdout.split()[0]
    try:
        a = subprocess.run(["sacct", "-j", job, "-X", "-n", "--format=State"], capture_output=True, text=True)
        s = a.stdout.split() if a.returncode == 0 else []
    except FileNotFoundError:
        s = []
    if s:
        return s[0].rstrip("+")
    # Not in the queue and no accounting record: just submitted (not listed yet), or ended.
    if q.returncode == 0 and _young(job):
        return "PENDING"
    codes = [l[len(EXIT_MARK):].strip() for l in tail(log_of(job), 5).splitlines() if l.startswith(EXIT_MARK)]
    return ("COMPLETED" if codes[-1] == "0" else "FAILED") if codes else "ENDED"


_SEEN: dict[str, float] = {}


def _young(job: str, grace: float = 120.0) -> bool:
    """True during the first `grace` seconds this process asks about `job` (a new job may not be listed yet)."""
    return time.time() - _SEEN.setdefault(job, time.time()) < grace


def wait(jobs: list[str], poll: float = 30.0) -> dict[str, str]:
    """Wait until every job ends (or one fails: its dependents are cancelled)."""
    while True:
        states = {j: state(j) for j in jobs}
        if any(s in TERMINAL - OK for s in states.values()) or all(s in TERMINAL for s in states.values()):
            break
        time.sleep(poll)
    for j, s in states.items():
        if s not in TERMINAL:
            subprocess.run(["scancel", j])
            states[j] = "CANCELLED (dependency failed)"
    return states


def tail(path: Path, n: int = 25) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-n:])
    except OSError:
        return f"(no log {path})"


def add_job_args(p, what: str = "the job") -> None:
    """--on cpu|gpu and --partition: where a command's Slurm job runs."""
    p.add_argument("--on", choices=["cpu", "gpu"], default="cpu",
                   help=f"where {what} runs in mode slurm: cpu = the machine's cpu.slurm, gpu = its gpu.slurm "
                        "(one GPU, shared node), e.g. when the CPU partition is busy")
    p.add_argument("--partition", help="override the partition of that job script (sbatch --partition)")


def job_options(a) -> list[str]:
    return [f"--partition={a.partition}"] if getattr(a, "partition", None) else []


def run_and_wait(kind: str, cmd: list[str], name: str, options: list[str] = ()) -> int:
    """Submit, wait, print the end of the log; returns 0 if the job completed."""
    job = sbatch(kind, cmd, name, options)
    print(f"job {job} ({name}) submitted; waiting (Ctrl-C does not cancel it). Log: {log_of(job)}", flush=True)
    st = wait([job])[job]
    print(f"job {job}: {st}\n--- end of {log_of(job)} ---\n{tail(log_of(job))}")
    return 0 if st in OK else 1
