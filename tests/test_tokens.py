"""Token-saving features: session cap and visible relaunch, usage-limit wait, several decks per `sma run`,
compact text outputs, `sma brief` / `sma doc`, the trimmed agent command. No GPU: fake worker."""
import json
import shlex
import signal

from sma import campaign as campaign_mod
from sma.campaign_state import run_text, status_text
from test_campaign import system  # noqa: F401  (fixture)
from test_stop import DECK, WHY, FakeWorker, camp, result  # noqa: F401  (fixtures)


def _journal(c, n, session):
    with open(c.dir / "journal.jsonl", "a") as f:
        for i in range(n):
            f.write(json.dumps({"id": f"r{session}-{i}", "session": session, "charged": True, "valid": True,
                                "cost": 0.002, "deck_file": "a.yaml", "deck": {"lib": "hypre"},
                                "result": result(f"r{i}")}) + "\n")


def test_session_cap(camp, monkeypatch):  # noqa: F811
    monkeypatch.setenv("SMA_SESSION", "3")
    monkeypatch.setenv("SMA_SESSION_CAP", "2")
    _journal(camp, 1, 3)
    _journal(camp, 5, 2)  # other sessions do not count
    camp.check_session_cap(1)
    import pytest
    with pytest.raises(SystemExit, match="1 left"):
        camp.check_session_cap(2)
    _journal(camp, 1, 3)
    with pytest.raises(SystemExit, match="you will be relaunched"):
        camp.check_session_cap(1)
    monkeypatch.delenv("SMA_SESSION_CAP")  # by hand: no cap
    camp.check_session_cap(100)


def test_several_decks_per_call(camp, monkeypatch, tmp_path):  # noqa: F811
    w = FakeWorker(camp.dir, 0.1)
    w.start()
    bad = tmp_path / "bad.yaml"
    bad.write_text("lib: hypre\nsolver: nope\n")
    try:
        res = camp.submit_and_wait_many([str(DECK), str(bad), str(DECK)], WHY, timeout=30, poll=0.1)
    finally:
        w.stop_evt.set()
    assert [isinstance(e, dict) for _, e in res] == [True, False, True]
    assert "rejected" in res[1][1] and camp.used() == 2
    txt = run_text(res[0][1])
    assert txt.startswith("run ") and "VALID" in txt and "\n" not in txt.strip() or txt.count("\n") <= 4
    assert "budget left 98/100" in status_text(camp)


def test_usage_limit_reset(tmp_path):
    t = tmp_path / "s.jsonl"
    t.write_text(json.dumps({"type": "assistant", "api_error": "usage_limit_reached",
                             "api_error_params": {"rate_limit_info": {"resetsAt": 1796522400}}}) + "\n"
                 + json.dumps({"type": "result", "is_error": True, "api_error": "usage_limit_reached"}) + "\n")
    assert campaign_mod.usage_limit_reset(t) == 1796522400
    t.write_text(json.dumps({"type": "result", "is_error": False}) + "\n")
    assert campaign_mod.usage_limit_reset(t) is None


def test_agent_cmd_is_trimmed(tmp_path):
    pf = tmp_path / "p.md"
    pf.write_text("go")
    cmd = campaign_mod.agent_cmd("claude", None, pf, tmp_path / "s.json", tmp_path)
    assert "--disable-slash-commands" in cmd and "WebFetch" not in cmd[cmd.index("--tools") + 1]
    s = campaign_mod.settings(tmp_path, tmp_path, "slurm")
    assert s["autoMemoryEnabled"] is False and not any("WebFetch" in r for r in s["permissions"]["allow"])


def test_doc_keeps_own_library():
    from sma.docview import render
    import re
    h = render("hypre")
    rows = lambda lib: re.search(rf"(?m)^\| {lib} \|", h)
    assert rows("hypre") and not rows("petsc") and not rows("muelu")
    assert "lib: petsc" not in h and "PETSc driver: `log_view" not in h and "<!--" not in h
    assert "## Block preconditioners" in render("muelu", "block")
    assert render("petsc", "nosuchsection").startswith("no section")


def test_brief(tmp_path):
    import scipy.sparse as sp
    from sma.analyze import analyze, brief
    from sma.csr_io import write_csr
    n = 400
    A = sp.diags([-1, 2, -1], [-1, 0, 1], shape=(n, n), format="csr")
    A = sp.bmat([[A, None], [None, 5 * sp.identity(n, format="csr")]], format="csr")  # two fields
    write_csr(tmp_path / "A.csr", A)
    a = analyze(str(tmp_path / "A.csr"))
    b = brief(a)
    assert "hints:" in b and len(b) < len(json.dumps(a)) / 2
    if a["blocks"].get("candidate_splits"):
        assert "candidate 0 zoom" in brief(a, "0")
    assert "incomplete" in brief({})


def test_capped_session_is_relaunched_visibly(camp, monkeypatch, capsys):  # noqa: F811
    """Cap 1: session 1 runs once, its second `sma run` is refused; the orchestrator says so and relaunches."""
    monkeypatch.setattr(campaign_mod.control, "start", lambda *a, **k: {"mode": "local", "pid": 0})
    monkeypatch.setattr(campaign_mod.control, "stop", lambda *a, **k: {"stopped": "fake"})
    monkeypatch.setattr(campaign_mod.WorkerKeeper, "run", lambda self: None)
    saved = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    w = FakeWorker(camp.dir, 0.1)
    w.start()
    run = f"sma run {DECK} --why {shlex.quote(WHY)}"
    agent = f"cmd:{run}; {run} > {camp.dir}/refused_$SMA_SESSION.txt 2>&1; exit 0"
    try:
        campaign_mod.main([str(camp.dir), "--mode", "local", "--agent", agent, "--max-sessions", "2",
                           "--session-runs", "1"])
    finally:
        w.stop_evt.set()
        for s, h in saved.items():
            signal.signal(s, h)
    assert camp.used() == 2 and {e["session"] for e in camp.journal()} == {1, 2}
    assert "session cap: 1/1 runs" in (camp.dir / "refused_1.txt").read_text()
    log = (camp.dir / "orchestrator.log").read_text()
    assert "session 1 ended: session cap (1/1 runs); relaunching as session 2" in log
    sessions = [json.loads(l) for l in (camp.dir / "sessions.jsonl").read_text().splitlines()]
    assert [s["reason"] for s in sessions] == ["session cap (1 runs)"] * 2
    assert "ended by" in (camp.dir / "index.md").read_text()
