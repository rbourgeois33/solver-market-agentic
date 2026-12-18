"""Live campaign status (sma/status.py), the sbatch account hint, job targets and --help defaults."""
import json
import subprocess

import pytest

from sma import slurm
from sma.status import Transcript, finished_line, run_summary, worker_phase


def tool_use(i, cmd, desc=""):
    return {"type": "assistant", "message": {"content": [
        {"type": "tool_use", "id": i, "name": "Bash", "input": {"command": cmd, "description": desc}}]}}


def tool_result(i, text="ok"):
    return {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": i, "content": text}]}}


def test_transcript_states(tmp_path):
    tr = Transcript(tmp_path / "none.jsonl", now=0)
    assert tr.activity()[0] == "thinking"
    tr.event(tool_use("a", "cat x", "Read deck docs"), now=10)
    assert tr.activity(now=12)[:2] == ("tool", "Bash  cat x")
    tr.event(tool_result("a"), now=13)
    tr.event(tool_use("b", "cd /c; sma run decks/d05.yaml --why 'h'"), now=20)
    assert tr.activity(now=30) == ("run", "d05.yaml", 20)
    tr.event(tool_result("b", 'waiting\n{"id": 5, "valid": true, "cost_s": 0.01231, "iterations": 25}'), now=40)
    tr.event({"type": "system", "message": "a plain string"}, now=41)  # tolerated
    assert tr.activity(now=50) == ("thinking", "", 40) and tr.tool_calls == 2
    tr.event(tool_use("c", "ls"), now=40.5)  # thinking under 1 s: no line
    tr.event(tool_result("c"), now=41)
    tr.finish(now=45)
    assert [d["kind"] for d in tr.done] == ["thinking", "tool", "thinking", "run", "tool", "thinking"]
    lines = [finished_line(d) for d in tr.done]
    assert lines[1].endswith("   3s  Bash  cat x")
    assert lines[3].endswith("run   cd /c; sma run decks/d05.yaml --why 'h'")
    entry = {"deck_file": "d05.yaml", "valid": True, "cost": 0.01231, "result": {"iterations": 25, "true_relres": 8.2e-9}}
    assert finished_line(tr.done[3], runs=[entry]).splitlines()[1].strip() == \
        "-> d05.yaml: valid, 12.31 ms, 25 iterations, relres 8.2e-09"


def test_finished_line_keeps_full_multiline_command():
    cmd = "sma shell 'cd /very/long/path/" + "x" * 200 + "\npython3 work/an.py'"
    line = finished_line({"kind": "tool", "name": "Bash", "input": {"command": cmd}, "start": 0, "end": 2})
    first, second = line.splitlines()
    assert "x" * 200 in first and second.strip() == "python3 work/an.py'"


def test_run_summary():
    e = {"deck_file": "x.yaml", "valid": False, "cost": None, "result": {"error": "diverged\n at it 3"}}
    assert run_summary(e) == "x.yaml: invalid, diverged at it 3"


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
    assert "(hypre, muelu, petsc); required for a new campaign" in out and "(default: 100)" in out and "(default: 02:00:00)" in out


def codex_cmd(kind, i, cmd, out=""):
    item = {"id": i, "type": "command_execution", "command": cmd, "aggregated_output": out, "exit_code": None,
            "status": "in_progress" if kind == "item.started" else "completed"}
    return {"type": kind, "item": item}


def test_codex_transcript(tmp_path):
    tr = Transcript(tmp_path / "none.jsonl", now=0, agent="codex")
    tr.event({"type": "thread.started", "thread_id": "t"}, now=1)
    tr.event({"type": "item.completed", "item": {"id": "r", "type": "reasoning", "text": "hmm"}}, now=4)
    tr.event(codex_cmd("item.started", "item_0", "/bin/bash -lc 'cat decks/a.yaml'"), now=5)
    assert tr.activity(now=6)[:2] == ("tool", "Bash  cat decks/a.yaml")
    tr.event(codex_cmd("item.completed", "item_0", "/bin/bash -lc 'cat decks/a.yaml'", "x: 1\n"), now=7)
    tr.event(codex_cmd("item.started", "item_1", "bash -lc \"sma run decks/d05.yaml --why 'h'\""), now=10)
    assert tr.activity(now=11) == ("run", "d05.yaml", 10)
    tr.event(codex_cmd("item.completed", "item_1", "bash -lc \"sma run decks/d05.yaml --why 'h'\"", "ok"), now=30)
    tr.event({"type": "item.completed", "item": {"id": "f", "type": "file_change", "status": "completed",
                                                  "changes": [{"path": "reasoning.md", "kind": "update"}]}}, now=40)
    tr.event(codex_cmd("item.completed", "item_9", "ls"), now=40.5)  # completed without a start: still listed
    tr.event({"type": "turn.completed", "usage": {"input_tokens": 1}}, now=42)
    tr.finish(now=50)
    assert [d["kind"] for d in tr.done] == ["thinking", "tool", "thinking", "run", "thinking", "tool", "tool",
                                            "thinking"]
    assert tr.tool_calls == 4 and tr.done[1]["result"] == "x: 1\n"
    assert finished_line(tr.done[3]).endswith("run   sma run decks/d05.yaml --why 'h'")
    assert finished_line(tr.done[5]).endswith("Edit  reasoning.md")


def test_unwrap_shell():
    from sma.status import unwrap_shell
    assert unwrap_shell("/bin/bash -lc 'ls -l'") == "ls -l"
    assert unwrap_shell("ls -l") == "ls -l" and unwrap_shell("bash -lc 'unbalanced") == "bash -lc 'unbalanced"
