"""Bench worker: runs on the GPU node and serves the request queue one request at a time.

Exactly ONE driver server is alive at a time (it owns the whole GPU: no other process holds GPU
memory or a CUDA context during a measurement). It keeps the matrix loaded across requests for the
same library; a request for another library stops the current driver and starts the new one
(reload from the binary file). The load times of a (re)start are added to that request's result
under "driver_load" so the cost of switching libraries is visible in the journal.

Queue directory layout (shared filesystem between the login node and the GPU node):
  requests/<id>.req   written atomically by `sma run` (tmp + rename); key `out` = result path
  done/<id>.req       processed requests
  <out>               the result json (runs/<id>/result.json), written by the driver (or by the
                      dispatcher on driver failure)
  <out dir>/lib.log   the library's own output during that request (driver stdout lines that are not
                      protocol lines, and stderr): MueLu hierarchy tables, hypre/PETSc prints...
  drivers/<lib>.json  load statistics of each driver start (read/upload time)
  heartbeat.json      refreshed every loop: host, job id, pid, time, state
  STOP                create this file to make the worker exit
The worker exits after `idle_timeout` seconds without requests (safety net against orphan jobs).

Usage: python -m sma.worker.dispatcher --system DIR --queue DIR --bin DIR [--idle-timeout S]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

from ..deck import LIBS
from .control import IDLE_TIMEOUT

CAPTURE_MAX_LINES = 20000


def read_kv(path: Path) -> dict:
    kv = {}
    for line in path.read_text().splitlines():
        if line and not line.startswith("#"):
            k, _, v = line.partition(" ")
            kv[k] = v
    return kv


def write_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(tmp, path)


def _cmd(args: list[str]) -> str:
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def gpu_env() -> dict:
    """GPU driver version, recorded with every result: gpu_driver (NVIDIA or AMD kernel driver), plus for NVIDIA
    the CUDA version the driver supports (the GPU toolkit the drivers were built with is in
    $SMA_WORK/env/stack.json)."""
    nv = parse_nvidia_smi(_cmd(["nvidia-smi"]))
    drv = nv["nvidia_driver"] or parse_rocm_smi(_cmd(["rocm-smi", "--showdriverversion"]))
    return {"host": socket.gethostname(), "gpu_driver": drv, **nv}


def parse_rocm_smi(text: str) -> str | None:
    """AMD kernel driver version from `rocm-smi --showdriverversion` (None when absent)."""
    m = re.search(r"Driver version:\s*([\w.-]+)", text)
    return m and m.group(1)


def parse_nvidia_smi(text: str) -> dict:
    """{nvidia_driver, cuda_driver_api} from the header of plain `nvidia-smi` (None when absent)."""
    drv = re.search(r"Driver Version:\s*([\d.]+)", text)
    cuda = re.search(r"CUDA Version:\s*([\d.]+)", text)
    return {"nvidia_driver": drv and drv.group(1), "cuda_driver_api": cuda and cuda.group(1)}


class InfraError(RuntimeError):
    """Failure of the benchmark infrastructure (driver cannot start), not of the configuration."""


class Driver:
    def __init__(self, lib: str, exe: Path, system: Path, queue: Path, launcher: list[str]):
        self.lib, self.exe, self.system, self.queue = lib, exe, system, queue
        self.launcher = launcher
        self.proc: subprocess.Popen | None = None
        self.log = None  # drivers/<lib>.stderr.log, open while the driver runs
        self.stderr_tail: deque[str] = deque(maxlen=60)
        self.lines: deque[str] = deque()
        self.cv = threading.Condition()
        self.capture: list[str] | None = None  # library output of the current request

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def _pump(self, stream, sink):
        for line in iter(stream.readline, ""):
            sink(line.rstrip("\n"))

    def _keep(self, line: str):  # called with self.cv held
        if self.capture is not None:
            if len(self.capture) < CAPTURE_MAX_LINES:
                self.capture.append(line)
            elif len(self.capture) == CAPTURE_MAX_LINES:
                self.capture.append(f"[... truncated after {CAPTURE_MAX_LINES} lines ...]")

    def _on_stdout(self, line: str):
        with self.cv:
            self.lines.append(line)
            self.cv.notify_all()

    def _wait_line(self, prefix: str, timeout: float) -> str | None:
        end = time.time() + timeout
        with self.cv:
            while True:
                while self.lines:
                    line = self.lines.popleft()
                    if line.startswith(prefix):
                        return line[len(prefix):].strip()
                    self.stderr_tail.append("[stdout] " + line)
                    self._keep(line)
                if not self.alive() or time.time() > end:
                    return None
                self.cv.wait(timeout=1.0)

    def start(self, load_timeout: float = 1800):
        log = self.queue / "drivers" / f"{self.lib}.stderr.log"
        self.proc = subprocess.Popen([*self.launcher, str(self.exe), "--system", str(self.system)], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
        self.stderr_tail.clear()
        self.lines.clear()

        self.log = open(log, "a")

        def err_sink(line, f=self.log):
            f.write(line + "\n"); f.flush()
            with self.cv:
                self.stderr_tail.append(line)
                self._keep("[stderr] " + line)

        threading.Thread(target=self._pump, args=(self.proc.stdout, self._on_stdout), daemon=True).start()
        threading.Thread(target=self._pump, args=(self.proc.stderr, err_sink), daemon=True).start()
        t0 = time.time()
        ready = self._wait_line("READY", load_timeout)
        if ready is None:
            self.stop()
            raise RuntimeError(f"{self.lib} driver failed to start:\n" + "\n".join(self.stderr_tail))
        info = json.loads(ready)
        info.update({"lib": self.lib, "wall_start_s": time.time() - t0, "started_at": time.time()})
        write_json(self.queue / "drivers" / f"{self.lib}.json", info)

    def request(self, req: Path, timeout: float, log: Path | None = None) -> str | None:
        with self.cv:
            self.capture = []
            self.stderr_tail.clear()  # a crash report must show this request's output, not an earlier one
        self.proc.stdin.write(f"{req}\n")
        self.proc.stdin.flush()
        try:
            return self._wait_line("DONE", timeout)
        finally:
            with self.cv:
                lines, self.capture = self.capture, None
            if log is not None:
                try:
                    log.parent.mkdir(parents=True, exist_ok=True)
                    log.write_text("\n".join(lines) + ("\n" if lines else ""))
                except OSError:
                    pass

    def stop(self):
        if self.proc is None:
            return
        if self.alive():
            try:
                self.proc.stdin.write("QUIT\n"); self.proc.stdin.flush()
                self.proc.wait(timeout=30)
            except Exception:
                self.proc.kill()
        self.proc = None
        if self.log is not None:
            self.log.close()
            self.log = None


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--system", required=True)
    p.add_argument("--queue", required=True)
    p.add_argument("--bin", required=True, help="directory with sma_hypre, sma_muelu, sma_petsc")
    p.add_argument("--idle-timeout", type=float, default=IDLE_TIMEOUT)  # seconds
    p.add_argument("--launcher", default="",
                   help="prefix for driver processes, e.g. 'srun -n1' inside a Slurm job "
                        "(each driver is its own 1-rank MPI job step; only one runs at a time)")
    a = p.parse_args(argv)
    queue = Path(a.queue)
    for d in ("requests", "done", "drivers"):
        (queue / d).mkdir(parents=True, exist_ok=True)
    drivers = {lib: Driver(lib, Path(a.bin) / f"sma_{lib}", Path(a.system), queue, a.launcher.split()) for lib in LIBS}
    last_activity = time.time()
    state = "idle"
    node_env = gpu_env()

    def heartbeat():
        write_json(queue / "heartbeat.json", {
            "host": socket.gethostname(), "job_id": os.environ.get("SLURM_JOB_ID"), "pid": os.getpid(),
            "time": time.time(), "state": state, "idle_timeout": a.idle_timeout,
            "drivers_alive": [l for l, d in drivers.items() if d.alive()]})

    print(f"worker up on {socket.gethostname()}, queue {queue}", flush=True)
    try:
        while True:
            heartbeat()
            if (queue / "STOP").exists():
                print("STOP file found", flush=True)
                break
            reqs = sorted((queue / "requests").glob("*.req"), key=lambda q: q.stat().st_mtime)
            if not reqs:
                if time.time() - last_activity > a.idle_timeout:
                    print(f"idle for {a.idle_timeout} s: exiting", flush=True)
                    break
                time.sleep(1.0)
                continue
            req = reqs[0]
            try:
                kv = read_kv(req)
            except FileNotFoundError:  # withdrawn by the campaign (abandoned on Ctrl-C) before pickup
                continue
            lib, out = kv.get("lib"), Path(kv["out"])
            state = f"running {req.stem} ({lib})"
            heartbeat()
            t0 = time.time()
            try:
                if lib not in drivers:
                    raise RuntimeError(f"unknown lib {lib!r}")
                d = drivers[lib]
                load_info = None
                if not d.alive():
                    for other in drivers.values():  # one driver on the GPU at a time
                        if other is not d and other.alive():
                            other.stop()
                    try:
                        d.start()
                    except Exception as e:  # not caused by the config: not charged to the budget
                        raise InfraError(str(e)) from e
                    load_info = json.loads((queue / "drivers" / f"{lib}.json").read_text())
                done = d.request(req, float(kv.get("timeout", 900)), out.parent / "lib.log")
                if out.exists():
                    res = json.loads(out.read_text())
                    res.update(node_env)
                    if load_info is not None:
                        res["driver_load"] = load_info
                    write_json(out, res)
                res = json.loads(out.read_text()) if done is not None and out.exists() else {}
                if res.get("driver_restart") or res.get("error"):
                    # library-global state changed, or the library raised (PETSc error, device OOM, ...): its
                    # state (error handlers, leaked device memory, CUDA context) can break the next requests
                    # (seen: a hang, OOM on a config that fits, 'invalid device ordinal'), so restart fresh.
                    d.stop()
                if done is None:
                    tail = "\n".join(d.stderr_tail)
                    d.stop()  # timed out or crashed: restart on next request
                    raise RuntimeError(f"{lib} driver crashed or timed out after {time.time() - t0:.0f} s; "
                                       f"stderr tail:\n{tail}")
            except Exception as e:
                write_json(out, {"id": kv.get("id", req.stem), "lib": lib, "converged": False,
                                 "error": str(e), "infra_error": isinstance(e, InfraError)})
            try:
                os.replace(req, queue / "done" / req.name)
            except FileNotFoundError:  # withdrawn while it ran (the campaign abandoned it): nothing to move
                pass
            last_activity = time.time()
            state = "idle"
    finally:
        for d in drivers.values():
            d.stop()
        state = "exited"
        heartbeat()


if __name__ == "__main__":
    sys.exit(main())
