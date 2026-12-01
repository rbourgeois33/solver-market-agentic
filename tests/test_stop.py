"""Staged Ctrl-C of `sma campaign`: runs left behind are journaled, the agent gets a summary session, a second
Ctrl-C abandons the current run (not charged), a resume recovers what a hard kill left. No GPU: a fake worker
thread answers the requests."""
import json
import os
import shlex
import signal
import threading
import time
from pathlib import Path

import pytest

from sma import campaign as campaign_mod
from sma.campaign_state import Campaign
from test_campaign import system  # noqa: F401  (fixture)

DECK = Path(__file__).resolve().parents[1] / "decks" / "examples" / "hypre" / "pcg_default.yaml"
WHY = "baseline: library defaults on this system"


def result(rid):
    return {"id": rid, "converged": True, "lib_converged": True, "iterations": 3, "true_relres": 1e-9,
            "t_setup_median": 0.01, "t_solve_median": 0.002}


@pytest.fixture
def camp(tmp_path, system, monkeypatch):  # noqa: F811
    monkeypatch.setenv("SMA_WORK", str(tmp_path / "work"))
    campaign_mod.main([str(tmp_path / "c"), "--system", str(system), "--libs", "hypre", "--no-agent"])
    return Campaign(tmp_path / "c")


class FakeWorker(threading.Thread):
    """Picks up requests like the dispatcher; answers after `delay` seconds."""

    def __init__(self, cdir: Path, delay: float):
        super().__init__(daemon=True)
        self.q, self.delay, self.stop_evt, self.picked = cdir / "queue", delay, threading.Event(), []

    def run(self):
        (self.q / "done").mkdir(parents=True, exist_ok=True)
        while not self.stop_evt.wait(0.1):
            for req in sorted((self.q / "requests").glob("*.req")):
                kv = dict(l.split(" ", 1) for l in req.read_text().splitlines())
                self.picked.append(kv["id"])
                t_end = time.time() + self.delay
                while time.time() < t_end and not self.stop_evt.is_set():
                    time.sleep(0.05)
                if self.stop_evt.is_set():
                    return
                Path(kv["out"]).write_text(json.dumps(result(kv["id"])))
                os.replace(req, self.q / "done" / req.name)


# ------------------------------------------------------------------ Campaign: submit / record / abandon
def test_submit_leaves_pending_until_recorded(camp):
    rid = camp.submit(str(DECK), WHY)
    assert camp.pending_runs() == [rid] and camp.inflight(rid) == "queued"
    e = camp.record(rid, result(rid))
    assert e["valid"] and e["charged"] and camp.pending_runs() == []
    assert camp.record(rid, result(rid)) == e  # idempotent
    assert len(camp.journal()) == 1


def test_abandon_queued_is_not_charged(camp):
    rid = camp.submit(str(DECK), WHY)
    e = camp.abandon(rid, "abandoned by user (Ctrl-C)")
    assert not (camp.dir / "queue" / "requests" / f"{rid}.req").exists()
    assert e["charged"] is False and camp.used() == 0 and camp.pending_runs() == []


def test_abandon_keeps_a_written_result(camp):
    rid = camp.submit(str(DECK), WHY)
    (camp.dir / "runs" / rid / "result.json").write_text(json.dumps(result(rid)))
    assert camp.inflight(rid) == "done"
    assert camp.abandon(rid, "x")["valid"] and camp.used() == 1


def test_closed_campaign_refuses_runs(camp):
    (camp.dir / "queue").mkdir(exist_ok=True)
    (camp.dir / "queue" / "CLOSED").touch()
    with pytest.raises(SystemExit, match="stopping"):
        camp.submit(str(DECK), WHY)
    assert camp.used() == 0 and not list((camp.dir / "runs").glob("*"))


def test_recover_at_resume(camp):
    r1, r2 = camp.submit(str(DECK), WHY), camp.submit(str(DECK), WHY)
    (camp.dir / "runs" / r1 / "result.json").write_text(json.dumps(result(r1)))
    (camp.dir / "queue" / "CLOSED").touch()
    campaign_mod.recover(camp, lambda m: None)
    by_id = {e["id"]: e for e in camp.journal()}
    assert by_id[r1]["charged"] and not by_id[r2]["charged"]
    assert camp.pending_runs() == [] and not (camp.dir / "queue" / "CLOSED").exists()


# ------------------------------------------------------------------ Stopper
def test_stopper_levels(tmp_path, monkeypatch):
    s = campaign_mod.Stopper(tmp_path)
    (tmp_path / "queue").mkdir()
    (tmp_path / "queue" / "ORCHESTRATED").touch()
    s.handle(signal.SIGINT, None)
    s.handle(signal.SIGINT, None)  # never raises
    assert s.level == 2 and s.evt.is_set()
    exited = []
    monkeypatch.setattr(campaign_mod.os, "_exit", lambda code: exited.append(code))
    s.handle(signal.SIGINT, None)
    assert exited == [130] and not (tmp_path / "queue" / "ORCHESTRATED").exists()


# ------------------------------------------------------------------ the whole orchestrator
@pytest.fixture
def orchestrate(camp, monkeypatch):
    """Runs `sma campaign` with a cmd: agent that does one `sma run` then sleeps, and a fake worker. Sends
    SIGINT `n_sigint` times, once the worker has picked the request up (+ `gap` s between them)."""
    monkeypatch.setattr(campaign_mod.control, "start", lambda *a, **k: {"mode": "local", "pid": 0})
    monkeypatch.setattr(campaign_mod.control, "stop", lambda *a, **k: {"stopped": "fake"})
    monkeypatch.setattr(campaign_mod.WorkerKeeper, "run", lambda self: None)
    saved = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}

    def go(n_sigint, delay, gap=0.5, summary_timeout=30):
        w = FakeWorker(camp.dir, delay)
        w.start()
        marker = camp.dir / "summary_session_ran"

        def interrupt():
            while not w.picked:
                time.sleep(0.05)
            for _ in range(n_sigint):
                time.sleep(gap)
                os.kill(os.getpid(), signal.SIGINT)
        threading.Thread(target=interrupt, daemon=True).start()
        # summary session: the prompt says "interrupted"; it then tries a run (must be refused) and exits
        agent = ("cmd:if grep -q 'interrupted the campaign' {prompt_file}; then touch %s; "
                 "sma run %s --why %s > %s 2>&1; exit 0; fi; sma run %s --why %s; sleep 60"
                 % (marker, DECK, shlex.quote(WHY), camp.dir / "refused.txt", DECK, shlex.quote(WHY)))
        try:
            campaign_mod.main([str(camp.dir), "--mode", "local", "--agent", agent, "--max-sessions", "1",
                               "--summary-timeout", str(summary_timeout)])
        finally:
            w.stop_evt.set()
            for s, h in saved.items():
                signal.signal(s, h)
        return marker.exists()
    return go


def test_first_ctrl_c_finishes_the_run_and_summarizes(camp, orchestrate):
    summarized = orchestrate(n_sigint=1, delay=3)
    j = camp.journal()
    assert len(j) == 1 and j[0]["valid"] and j[0]["charged"]
    assert summarized and "stopping" in (camp.dir / "refused.txt").read_text()
    assert camp.pending_runs() == []
    q = camp.dir / "queue"
    assert not (q / "ORCHESTRATED").exists() and not (q / "CLOSED").exists()
    assert "interrupted by user" in (camp.dir / "index.md").read_text()


def test_second_ctrl_c_abandons_the_run(camp, orchestrate):
    summarized = orchestrate(n_sigint=2, delay=30)
    j = camp.journal()
    assert len(j) == 1 and j[0]["charged"] is False and "abandoned" in j[0]["result"]["error"]
    assert not summarized and camp.used() == 0 and camp.pending_runs() == []
    assert not list((camp.dir / "queue" / "requests").glob("*.req"))
    assert (camp.dir / "index.md").exists()
