"""Campaign directory: parameters, budget, journal, request submission and result scoring.

  <campaign>/campaign.json   parameters (fixed at init)
  <campaign>/journal.jsonl   one line per benchmarked configuration (the ONLY record of attempts)
  <campaign>/reasoning.md    free-form reasoning kept by the agent
  <campaign>/runs/<id>/      deck.yaml + native inputs + result.json + lib.log
  <campaign>/queue/          worker queue (see sma/worker/dispatcher.py)
  <campaign>/note.md         the user's note to the agent (sma campaign --note)
  <campaign>/decks/, work/   the agent's files (writable by `sma shell`)
"""
from __future__ import annotations

import fcntl
import json
import os
import shutil
import time
import uuid
from pathlib import Path

from . import deck as deckmod


DEFAULTS = {"budget": 100, "tol": 1e-8, "solves_per_setup": 0, "lib": None,
            "krylov": ",".join(deckmod.KRYLOV_FAMILIES), "amg": ",".join(deckmod.AMG_FAMILIES),
            "mem_limit_gb": None, "setup_repeats": None, "solve_repeats": 10, "warmup": 5,
            "mem_sample_us": 1000}


def add_campaign_args(p) -> None:
    """The campaign parameters (fixed at creation, except the budget), for `sma campaign`. Every default is
    None here, so that a resume knows which options were given (DEFAULTS fills the rest at creation)."""
    p.add_argument("--system", help="system directory (A.csr, b.vec, analysis.json); required for a new campaign")
    D = DEFAULTS
    p.add_argument("--budget", type=int,
                   help=f"max number of configurations; on a resume, the new budget (default: {D['budget']})")
    p.add_argument("--tol", type=float, help=f"target TRUE relative residual (default: {D['tol']:g})")
    p.add_argument("--solves-per-setup", type=int,
                   help=f"k: cost = (t_setup + k t_solve) / k; 0 = solve time only (default: {D['solves_per_setup']})")
    p.add_argument("--lib", help=f"the one library of this campaign ({', '.join(deckmod.LIBS)}); "
                                 "required for a new campaign")
    p.add_argument("--krylov", help=f"allowed Krylov families; cg = methods for symmetric matrices (default: {D['krylov']})")
    p.add_argument("--amg", help=f"allowed AMG families; classical = C/F splitting (default: {D['amg']})")
    p.add_argument("--mem-limit-gb", type=float, help="GPU memory limit (default: the GPU capacity)")
    p.add_argument("--setup-repeats", type=int, help="timed setups per configuration (default: 1 if k = 0, else 5)")
    p.add_argument("--solve-repeats", type=int, help=f"timed solves on the last setup (default: {D['solve_repeats']})")
    p.add_argument("--warmup", type=int, help=f"untimed setup + solve cycles before timing (default: {D['warmup']})")
    p.add_argument("--mem-sample-us", type=int,
                   help=f"GPU memory sampler period in microseconds, 0 = off (default: {D['mem_sample_us']})")


CAMPAIGN_ARGS = ("system", *DEFAULTS)


def given(a) -> list[str]:
    """Campaign options given on the command line (not None), as option names."""
    return [f"--{k.replace('_', '-')}" for k in CAMPAIGN_ARGS if getattr(a, k, None) is not None]


class Campaign:
    def __init__(self, path: str | Path):
        self.dir = Path(path).resolve()
        self.params = json.loads((self.dir / "campaign.json").read_text())
        if "lib" not in self.params and len(self.params.get("libs", [])) == 1:  # campaigns before --lib
            self.params["lib"] = self.params["libs"][0]

    def libs(self) -> list[str]:
        """Libraries a deck may use: the campaign's one library (old multi-library campaigns: their list)."""
        return [self.params["lib"]] if self.params.get("lib") else self.params["libs"]

    # ------------------------------------------------------------ creation
    @staticmethod
    def init(path: str | Path, a) -> "Campaign":
        """New campaign from the parsed add_campaign_args options."""
        d = Path(path).resolve()
        if (d / "campaign.json").exists():
            raise SystemExit(f"{d} already holds a campaign")
        if not a.system:
            raise SystemExit("a new campaign needs --system")
        sysdir = Path(a.system).resolve()
        if not (sysdir / "A.csr").exists():
            raise SystemExit(f"{sysdir} is not a system directory (sma prepare MATRIX --out DIR)")
        if not (sysdir / "analysis.json").exists():
            raise SystemExit(f"{sysdir}/analysis.json missing (sma prepare analyses the matrix)")
        v = {k: getattr(a, k, None) if getattr(a, k, None) is not None else DEFAULTS[k] for k in DEFAULTS}
        if not v["lib"]:
            raise SystemExit(f"a new campaign needs --lib (one of {', '.join(deckmod.LIBS)})")
        lib, krylov, amg = v["lib"], v["krylov"].split(","), v["amg"].split(",")
        for name, got, ok in (("--lib", [lib], deckmod.LIBS), ("--krylov", krylov, deckmod.KRYLOV_FAMILIES),
                              ("--amg", amg, deckmod.AMG_FAMILIES)):
            if set(got) - set(ok):
                raise SystemExit(f"{name}: unknown {sorted(set(got) - set(ok))} (choose from {', '.join(ok)})")
        budget, tol, solves_per_setup, mem_limit_gb = v["budget"], v["tol"], v["solves_per_setup"], v["mem_limit_gb"]
        setup_repeats, solve_repeats, warmup = v["setup_repeats"], v["solve_repeats"], v["warmup"]
        mem_sample_us = v["mem_sample_us"]
        d.mkdir(parents=True, exist_ok=True)
        (d / "runs").mkdir(exist_ok=True)
        (d / "queue").mkdir(exist_ok=True)
        params = {
            "system": str(sysdir), "budget": budget, "tol": tol, "solves_per_setup": solves_per_setup,
            "lib": lib, "krylov": krylov, "amg": amg,
            "mem_limit_bytes": int(mem_limit_gb * 2**30) if mem_limit_gb else None,
            # measurement: warmup x (setup + solve) untimed, then setup_repeats timed setups, then
            # solve_repeats timed solves on the last setup. Setup is only repeated when it is in the cost.
            "setup_repeats": setup_repeats if setup_repeats is not None else (1 if solves_per_setup == 0 else 5),
            "solve_repeats": solve_repeats, "warmup": warmup, "mem_sample_us": mem_sample_us,
            "created": time.time(),
        }
        (d / "campaign.json").write_text(json.dumps(params, indent=2) + "\n")
        (d / "journal.jsonl").touch()
        if not (d / "reasoning.md").exists():
            (d / "reasoning.md").write_text("# Reasoning log\n\n")
        return Campaign(d)

    # ------------------------------------------------------------ journal / budget
    def journal(self) -> list[dict]:
        p = self.dir / "journal.jsonl"
        return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]

    def used(self) -> int:
        """Budget used: configurations that actually ran. Infrastructure failures (driver could not
        start, worker down / no answer) are journaled with charged=false and cost nothing."""
        return sum(1 for e in self.journal() if e.get("charged", True))

    def remaining(self) -> int:
        return self.params["budget"] - self.used()

    def cost(self, res: dict) -> float | None:
        """Objective (seconds per solve). k = solves per setup; k = 0 -> solve time only. The setup is the
        effective one (t_setup_eff: setup + what the library deferred to the first solve, timing contract in
        docs/design.md); results from drivers before it have t_setup_median only."""
        ts, tv = res.get("t_setup_eff", res.get("t_setup_median")), res.get("t_solve_median")
        if ts is None or tv is None:
            return None
        k = self.params["solves_per_setup"]
        return tv if k == 0 else (ts + k * tv) / k

    def nrows(self) -> int | None:
        f = Path(self.params["system"]) / "system.json"
        return json.loads(f.read_text())["nrows"] if f.exists() else None

    def best(self) -> dict | None:
        ok = [e for e in self.journal() if e.get("valid")]
        return min(ok, key=lambda e: e["cost"]) if ok else None

    # ------------------------------------------------------------ one benchmark
    def check_deck(self, d: dict) -> None:
        p = self.params
        if d["lib"] not in self.libs():
            raise deckmod.DeckError(f"lib {d['lib']} not allowed in this campaign (its library: "
                                    f"{', '.join(self.libs())})")
        fam = deckmod.krylov_family(d)
        if fam is None:
            raise deckmod.DeckError(f"solver {d['solver']!r} is not in a {d['lib']} Krylov family "
                                    "(docs/decks.md lists them)")
        if fam not in p["krylov"]:
            raise deckmod.DeckError(f"Krylov family {fam} not allowed (allowed: {p['krylov']})")
        af = deckmod.amg_family(d)
        if af not in p["amg"]:
            raise deckmod.DeckError(f"AMG family {af} not allowed (allowed: {p['amg']})")
        from .gpu import refused
        bad = refused(d, setup_measured=p["solves_per_setup"] > 0)
        if bad:
            raise deckmod.DeckError("refused (not charged): host-only, do-not-try or invalid values:\n" + "\n".join(
                f"  {f['key']} = {f['value']}  [{f['status']}] {f['note']}"
                + (f"\n    evidence: {f['source']}" if f["source"] else "") for f in bad))

    def submit_and_wait(self, deck_path: str, why: str, timeout: float = 900,
                        poll: float = 2.0) -> dict:
        # One benchmark at a time per campaign: makes the budget check race-free and matches the
        # worker, which never runs two timings concurrently.
        with open(self.dir / ".lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            rid = self.submit(deck_path, why, timeout)
            return self.record(rid, self.wait(rid, timeout, poll))

    def submit(self, deck_path: str, why: str, timeout: float = 900) -> str:
        """Checks the deck, writes runs/<id>/ and the worker request. runs/<id>/pending.json holds the partial
        journal entry until `record`: whoever finds it (this process, the orchestrator on Ctrl-C, a resume)
        can complete the run."""
        if not why or len(why.strip()) < 10:
            raise SystemExit("--why is too short: state the hypothesis this configuration tests (one sentence)")
        if (self.dir / "queue" / "CLOSED").exists():
            raise SystemExit("the campaign is stopping: no new runs (no budget used)")
        d = deckmod.load(deck_path, self.nrows())
        self.check_deck(d)
        if self.remaining() <= 0:
            raise SystemExit(f"budget exhausted ({self.params['budget']} configurations used)")
        rid = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
        rdir = self.dir / "runs" / rid
        rdir.mkdir(parents=True)
        try:
            fields = deckmod.translate(d, self.params["tol"], rdir)
        except deckmod.DeckError:
            shutil.rmtree(rdir)
            raise
        (rdir / "deck.yaml").write_text(Path(deck_path).read_text())
        entry = {"id": rid, "submitted": time.time(), "why": why.strip(), "deck_file": Path(deck_path).name, "deck": d}
        (rdir / "pending.json").write_text(json.dumps({"entry": entry, "timeout": timeout}) + "\n")
        q = self.dir / "queue"
        (q / "requests").mkdir(parents=True, exist_ok=True)
        lines = {"id": rid, "out": str(rdir / "result.json"), "tol": self.params["tol"],
                 "setup_repeats": self.params["setup_repeats"], "solve_repeats": self.params["solve_repeats"],
                 "warmup": self.params["warmup"], "mem_sample_us": self.params.get("mem_sample_us", 1000),
                 "timeout": int(timeout), **fields}
        tmp = q / "requests" / f".{rid}.tmp"
        tmp.write_text("".join(f"{k} {v}\n" for k, v in lines.items()))
        os.replace(tmp, q / "requests" / f"{rid}.req")
        return rid

    def wait(self, rid: str, timeout: float = 900, poll: float = 2.0, stop=None) -> dict | None:
        """Result of run `rid` (an infra_error result if the worker is down or does not answer). `stop`: a
        callable polled each time; when it returns True, gives up and returns None."""
        q = self.dir / "queue"
        hb = q / "heartbeat.json"
        req = q / "requests" / f"{rid}.req"
        result_path = self.dir / "runs" / rid / "result.json"
        # Under `sma campaign` (queue/ORCHESTRATED exists) the orchestrator starts a worker when a
        # request is pending: wait for it (Slurm queue time included); the timeout counts from pickup.
        orchestrated = (q / "ORCHESTRATED").exists()
        t_end = time.time() + timeout + 120
        while not result_path.exists():
            if stop is not None and stop():
                return None
            if orchestrated and req.exists():
                t_end = time.time() + timeout + 120
                if not (q / "ORCHESTRATED").exists():
                    orchestrated = False
            elif time.time() > t_end:
                return {"id": rid, "converged": False, "infra_error": True,
                        "error": "no result: worker down or request timed out"}
            if (not orchestrated and hb.exists() and json.loads(hb.read_text()).get("state") == "exited"):
                return {"id": rid, "converged": False, "infra_error": True,
                        "error": "worker exited (start it with sma worker start)"}
            time.sleep(poll)
        return json.loads(result_path.read_text())

    def record(self, rid: str, res: dict) -> dict:
        """Journals run `rid` with result `res` (once: a run already journaled is returned as is)."""
        for e in self.journal():
            if e["id"] == rid:
                return e
        pfile = self.dir / "runs" / rid / "pending.json"
        entry = json.loads(pfile.read_text())["entry"]
        # Budget: a configuration that ran counts even if it fails (diverges, crashes, times out);
        # infrastructure failures (infra_error) do not.
        entry["result"] = res
        entry["charged"] = not res.get("infra_error", False)
        entry["cost"] = self.cost(res)
        mem_ok = True
        lim = self.params["mem_limit_bytes"]
        if lim and res.get("gpu_mem_peak_bytes") is not None:
            mem_ok = res["gpu_mem_peak_bytes"] <= lim
        entry["mem_ok"] = mem_ok
        entry["valid"] = bool(res.get("converged")) and mem_ok and entry["cost"] is not None
        wj = self.dir / "queue" / "worker.json"  # node of the worker that ran it (exclusive or shared)
        try:
            entry["node"] = {True: "exclusive", False: "shared"}[json.loads(wj.read_text())["exclusive"]]
        except Exception:
            entry["node"] = "unknown"
        entry["sma_commit"] = _git_commit()
        from .build import lib_stack, read_stack
        entry["stack"] = lib_stack(read_stack(), entry["deck"]["lib"])  # versions + spack hashes of what it links
        with open(self.dir / "journal.jsonl", "a") as f:
            f.write(json.dumps(entry) + "\n")
        pfile.unlink(missing_ok=True)
        return entry

    # ------------------------------------------------------------ interrupted runs
    def pending_runs(self) -> list[str]:
        """Submitted runs not journaled yet (their `sma run` was killed, or is still waiting)."""
        done = {e["id"] for e in self.journal()}
        runs = self.dir / "runs"
        return sorted(p.parent.name for p in runs.glob("*/pending.json") if p.parent.name not in done) \
            if runs.exists() else []

    def pending_timeout(self, rid: str) -> float:
        return json.loads((self.dir / "runs" / rid / "pending.json").read_text()).get("timeout", 900)

    def inflight(self, rid: str) -> str:
        """queued (request not picked up yet) | running | done (result written)."""
        if (self.dir / "runs" / rid / "result.json").exists():
            return "done"
        return "queued" if (self.dir / "queue" / "requests" / f"{rid}.req").exists() else "running"

    def abandon(self, rid: str, reason: str) -> dict:
        """Withdraws run `rid` (its request, if not picked up yet) and journals it as not charged. A result
        already written is journaled instead."""
        (self.dir / "queue" / "requests" / f"{rid}.req").unlink(missing_ok=True)
        rp = self.dir / "runs" / rid / "result.json"
        if rp.exists():
            return self.record(rid, json.loads(rp.read_text()))
        return self.record(rid, {"id": rid, "converged": False, "infra_error": True, "error": reason})


def _git_commit() -> str:
    import subprocess
    from . import REPO_DIR
    try:
        out = subprocess.run(["git", "-C", str(REPO_DIR), "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO_DIR), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, timeout=10).stdout.strip()
        return out + ("-dirty" if dirty else "")
    except Exception:
        return ""


def history_lines(h: list[float], per_line: int = 10) -> list[str]:
    """A residual history, `per_line` values per line."""
    return [f"  it {i:>3}: " + " ".join(f"{v:.1e}" for v in h[i:i + per_line]) for i in range(0, len(h), per_line)]


def history_summary(h: list | None, norm: str | None = None) -> str | None:
    """One line about a residual history (relative norms, entry k = iteration k): length, final value,
    the largest growth above the initial residual and non-monotone steps (e.g. CG on an inconsistent system)."""
    if not h:
        return None
    s = f"{len(h) - 1} its, final {h[-1]:.1e}"
    k = max(range(len(h)), key=lambda i: h[i])
    if h[k] > 1.0:
        s += f", grows to {h[k]:.1e} x r0 at it {k}"
    ups = sum(1 for a, b in zip(h, h[1:]) if b > a)
    if ups:
        s += f", {ups} non-decreasing step(s)"
    return s + (f" [{norm}]" if norm else "") + " (warm-up solve; full list: sma show)"


def short(entry: dict, campaign: Campaign) -> dict:
    """Compact view printed to the agent after each run."""
    r = entry["result"]
    keys = ("converged", "lib_converged", "iterations", "true_relres", "t_setup_median", "t_solve_median",
            "t_setup_min", "t_setup_max", "t_solve_min", "t_solve_max",
            "gpu_mem_peak_bytes", "operator_complexity", "grid_complexity", "levels", "half_precision", "error",
            "unused_options", "converged_reason", "driver_load")
    out = {"id": entry["id"], "valid": entry["valid"], "charged": entry.get("charged", True),
           "cost_s": entry["cost"], "mem_ok": entry["mem_ok"]}
    out.update({k: r[k] for k in keys if k in r and r[k] not in ("", None)})
    if r.get("gpu_mem_peak_bytes"):  # readable next to the bytes (reasoning.md tables quote it)
        out["gpu_mem_peak_GiB"] = round(r["gpu_mem_peak_bytes"] / 2**30, 2)
    rows, nnz = r.get("level_rows") or [], r.get("level_nnz") or []
    if rows and len(rows) == len(nnz):  # finest first
        out["hierarchy"] = [f"L{i}: {int(n):,} rows, {int(z):,} nnz, {z / n:.1f}/row" if n else f"L{i}: 0 rows"
                            for i, (n, z) in enumerate(zip(rows, nnz))]
    if r.get("blocks"):  # split: one sub-preconditioner per block
        if out.get("levels", 0) < 0:
            del out["levels"]
        out["blocks"] = [{"name": b["name"], "rows": b["rows"], "precond": b.get("precond"),
                          **({"levels": b["levels"], "operator_complexity": b.get("operator_complexity"),
                              "hierarchy": [f"L{i}: {int(n):,} rows, {int(z):,} nnz" for i, (n, z) in
                                            enumerate(zip(b.get("level_rows") or [], b.get("level_nnz") or []))]}
                             if b.get("levels", -1) > 0 else {"levels": "not reported by the library"})}
                         for b in r["blocks"]]
    hs = history_summary(r.get("residual_history"), r.get("residual_history_norm"))
    if hs:
        out["residual_history"] = hs
    out["lib_log"] = (f"runs/{entry['id']}/lib.log (library output; raise the library's verbosity in the deck "
                      "for more; digest: sma log)")
    err = out.get("error")
    if err and len(err) > 1200:  # e.g. MueLu dumps all valid parameters; full text stays in result.json
        out["error"] = err[:500] + "\n[... truncated, see runs/<id>/result.json ...]\n" + err[-600:]
    best = campaign.best()
    out["best_so_far"] = {"id": best["id"], "cost_s": best["cost"]} if best else None
    out["budget_remaining"] = campaign.remaining()
    return out
