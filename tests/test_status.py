"""Live campaign status (sma/status.py), the sbatch account hint, job targets and --help defaults."""
import json
import subprocess

import pytest

from sma import slurm
from sma.status import Transcript, worker_phase


def tool_use(i, cmd, desc=""):
    return {"type": "assistant", "message": {"content": [
        {"type": "tool_use", "id": i, "name": "Bash", "input": {"command": cmd, "description": desc}}]}}


def tool_result(i):
    return {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": i, "content": "ok"}]}}


def test_transcript_states(tmp_path):
    tr = Transcript(tmp_path / "none.jsonl")
    assert tr.activity()[0] == "thinking"
    tr.event(tool_use("a", "cat x", "Read deck docs"), now=10)
    assert tr.activity(now=12)[:2] == ("tool", "Bash: Read deck docs")
    tr.event(tool_result("a"), now=13)
    tr.event(tool_use("b", "cd /c; sma run decks/d05.yaml --why 'h'"), now=20)
    assert tr.activity(now=30) == ("run", "d05.yaml", 20)
    tr.event(tool_result("b"), now=40)
    tr.event({"type": "system", "message": "a plain string"}, now=41)  # tolerated
    assert tr.activity(now=50) == ("thinking", "", 40) and tr.tool_calls == 2


def test_transcript_reads_appended_lines(tmp_path):
    f = tmp_path / "s.jsonl"
    f.write_text(json.dumps(tool_use("a", "sma run d.yaml --why x")) + "\n" + '{"type": "assist')
    tr = Transcript(f)
    tr.update()
    assert tr.activity()[0] == "run"
    with open(f, "a") as o:  # the half-written line is completed later
        o.write('ant"}\n' + json.dumps(tool_result("a")) + "\n")
    tr.update()
    assert tr.activity()[0] == "thinking"


def test_worker_phase(tmp_path):
    q = tmp_path / "queue"
    (q / "requests").mkdir(parents=True)
    (q / "requests" / "r.req").write_text("")
    (q / "worker.json").write_text(json.dumps({"mode": "slurm", "started": 100}))
    assert worker_phase(q) == "worker job queued"
    (q / "heartbeat.json").write_text(json.dumps({"state": "idle", "time": 200}))
    assert worker_phase(q) == "worker picking it up"
    (q / "heartbeat.json").write_text(json.dumps({"state": "running r (petsc)", "host": "n1", "time": 300}))
    assert worker_phase(q) == "running on the GPU (n1)"


def test_sbatch_account_hint(tmp_path, monkeypatch):
    monkeypatch.setenv("SMA_WORK", str(tmp_path))
    monkeypatch.setattr(slurm, "machine_script", lambda kind: tmp_path / f"{kind}.slurm")
    monkeypatch.setattr(slurm.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(
        cmd, 1, "", "sbatch: error: Invalid account or account/partition combination specified"))
    with pytest.raises(SystemExit, match="export SBATCH_ACCOUNT="):
        slurm.sbatch("cpu", ["true"], "x")


def test_job_target(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(slurm, "run_and_wait", lambda kind, cmd, name, options=(): seen.update(
        kind=kind, options=list(options)) or 0)
    from sma.cli import main
    main(["prepare", "poisson2d:4", "--out", str(tmp_path / "s"), "--on", "gpu", "--partition", "gpu_p6"])
    assert seen == {"kind": "gpu", "options": ["--partition=gpu_p6"]}
    with pytest.raises(SystemExit, match="--drivers` only"):
        main(["build", "--on", "gpu"])


def test_help_shows_defaults(capsys):
    from sma.campaign import main
    with pytest.raises(SystemExit):
        main(["--help"])
    out = " ".join(capsys.readouterr().out.split())
    assert "(default: hypre,muelu,petsc)" in out and "(default: 100)" in out and "(default: 02:00:00)" in out
