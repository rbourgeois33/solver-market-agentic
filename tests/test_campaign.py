"""Campaign creation and resume (sma campaign), agent permissions, Slurm state."""
import argparse
import json

import numpy as np
import pytest
import scipy.sparse as sp

from sma.campaign_state import Campaign, add_campaign_args
from sma.csr_io import write_csr, write_vec


def args(*a):
    p = argparse.ArgumentParser()
    add_campaign_args(p)
    return p.parse_args(list(a))


@pytest.fixture
def system(tmp_path):
    s = tmp_path / "sys"
    s.mkdir()
    write_csr(s / "A.csr", sp.identity(4, format="csr"))
    write_vec(s / "b.vec", np.ones(4))
    (s / "analysis.json").write_text("{}")
    (s / "system.json").write_text(json.dumps({"nrows": 4}))
    return s


def test_init_defaults(tmp_path, system):
    c = Campaign.init(tmp_path / "c", args("--system", str(system), "--lib", "petsc"))
    assert c.params["lib"] == "petsc" and c.libs() == ["petsc"] and c.params["setup_repeats"] == 1


def test_init_needs_one_lib(tmp_path, system):
    with pytest.raises(SystemExit, match="needs --lib"):
        Campaign.init(tmp_path / "c", args("--system", str(system)))


def test_old_single_lib_campaign_resumes(tmp_path, system):
    c = Campaign.init(tmp_path / "c", args("--system", str(system), "--lib", "muelu"))
    p = json.loads((c.dir / "campaign.json").read_text())
    p["libs"] = [p.pop("lib")]
    (c.dir / "campaign.json").write_text(json.dumps(p))
    assert Campaign(c.dir).libs() == ["muelu"]


def test_lib_stack():
    from sma.build import lib_stack
    v = lambda *deps: {"version": "1", "spack_hash": "h", "deps": list(deps)}
    stack = {"cuda": v(), "kokkos": v("cuda"), "kokkos-kernels": v("cuda", "kokkos"), "hypre": v("cuda"),
             "petsc": v("cuda", "hypre", "kokkos", "kokkos-kernels"), "trilinos": v("cuda", "kokkos", "kokkos-kernels")}
    assert sorted(lib_stack(stack, "petsc")) == ["cuda", "hypre", "kokkos", "kokkos-kernels", "petsc"]
    assert sorted(lib_stack(stack, "muelu")) == ["cuda", "kokkos", "kokkos-kernels", "trilinos"]
    assert lib_stack(stack, "hypre") == {"cuda": {"version": "1", "spack_hash": "h"},
                                         "hypre": {"version": "1", "spack_hash": "h"}}
    old = {k: {"version": "1", "spack_hash": "h"} for k in stack}  # stack.json before deps were recorded
    assert lib_stack(old, "hypre") == old


@pytest.mark.parametrize("opt", [["--krylov", "minres"], ["--amg", "notay"], ["--lib", "amgx"]])
def test_init_refuses_unknown_families(tmp_path, system, opt):
    with pytest.raises(SystemExit, match="unknown"):
        Campaign.init(tmp_path / "c", args("--system", str(system), "--lib", "hypre", *opt))
    assert not (tmp_path / "c").exists()


def test_init_needs_analysis(tmp_path, system):
    (system / "analysis.json").unlink()
    with pytest.raises(SystemExit, match="analysis.json"):
        Campaign.init(tmp_path / "c", args("--system", str(system), "--lib", "hypre"))


@pytest.mark.parametrize("new", [100, 60])
def test_resume_changes_budget_even_to_the_default(tmp_path, system, new):
    from sma.campaign import main
    c = tmp_path / "c"
    main([str(c), "--system", str(system), "--lib", "hypre", "--budget", "40", "--no-agent"])
    main([str(c), "--budget", str(new), "--no-agent"])
    assert Campaign(c).params["budget"] == new


def test_resume_reports_fixed_options(tmp_path, system, capsys):
    from sma.campaign import main
    c = tmp_path / "c"
    main([str(c), "--system", str(system), "--lib", "hypre", "--no-agent"])
    main([str(c), "--tol", "1e-8", "--no-agent"])  # even the default value: campaign.json decides
    assert "--tol ignored" in capsys.readouterr().out and Campaign(c).params["budget"] == 100


def test_agent_cannot_write_through_command_arguments(tmp_path, system, monkeypatch):
    from sma.campaign import settings
    monkeypatch.setenv("SMA_WORK", str(tmp_path / "work"))
    s = settings(tmp_path / "c", system, "slurm")["permissions"]
    allowed = " ".join(s["allow"])
    assert "Bash(sort:" not in allowed and "Bash(uniq:" not in allowed  # sort -o FILE, uniq IN OUT
    assert {"Bash(sma campaign:*)", "Bash(sma build:*)", "Bash(sma worker start:*)"} <= set(s["deny"])


def test_slurm_state_without_accounting(tmp_path, monkeypatch):
    import subprocess
    from sma import slurm
    monkeypatch.setenv("SMA_WORK", str(tmp_path))

    def fake_run(cmd, **kw):
        if cmd[0] == "sacct":
            raise FileNotFoundError("sacct")
        return subprocess.CompletedProcess(cmd, 0, "", "")  # squeue: not in the queue
    monkeypatch.setattr(slurm.subprocess, "run", fake_run)
    monkeypatch.setattr(slurm, "_young", lambda job: False)
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "sma-build-11.out").write_text(f"hostname\n{slurm.EXIT_MARK}0\n")
    (tmp_path / "logs" / "sma-build-12.out").write_text(f"error\n{slurm.EXIT_MARK}2\n")
    assert [slurm.state(j) for j in ("11", "12", "13")] == ["COMPLETED", "FAILED", "ENDED"]
    assert slurm.wait(["11"], poll=0) == {"11": "COMPLETED"}


def test_nvidia_smi_header():
    from sma.worker.dispatcher import parse_nvidia_smi
    h = "| NVIDIA-SMI 570.86.15     Driver Version: 570.86.15     CUDA Version: 12.8     |"
    assert parse_nvidia_smi(h) == "570.86.15"
    assert parse_nvidia_smi("") is None


def test_single_command(capsys):
    from sma.cli import main
    with pytest.raises(SystemExit):
        main(["--help"])
    out = capsys.readouterr().out
    assert "campaign DIR" in out and "run DECK" in out


def test_builtin_poisson_system(tmp_path):
    from sma.analyze import prepare
    r = prepare("poisson3d:10", "ones", str(tmp_path / "s"))
    assert r["system"]["nrows"] == 1000 and r["system"]["nnz"] == 1000 * 7 - 6 * 100
    assert r["analysis"]["symmetry"]["numerically_symmetric"]
    assert prepare("poisson3d:10", "ones", str(tmp_path / "s"))["system"].get("skipped")  # same source: reused


def test_session_error(tmp_path):
    from sma.campaign import AUTH_ERROR, session_error
    f = tmp_path / "s.jsonl"
    f.write_text('{"type":"system"}\n{"type":"result","is_error":true,"api_error":"no_credential",'
                 '"result":"Not logged in \u00b7 Please run /login"}\n')
    assert session_error(f) == "Not logged in \u00b7 Please run /login" and AUTH_ERROR.search(session_error(f))
    f.write_text('{"type":"result","is_error":false,"result":"done"}\n')
    assert session_error(f) is None
    assert session_error(tmp_path / "missing.jsonl") is None


def test_check_claude(monkeypatch):
    import subprocess
    from sma import campaign
    monkeypatch.setattr(campaign.shutil, "which", lambda c: "/bin/claude")
    out = {"stdout": '{"loggedIn": false}'}
    monkeypatch.setattr(campaign.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, out["stdout"], ""))
    with pytest.raises(SystemExit, match="not logged in"):
        campaign.check_claude()
    out["stdout"] = '{"loggedIn": true}'
    campaign.check_claude()
    monkeypatch.setattr(campaign.shutil, "which", lambda c: None)
    with pytest.raises(SystemExit, match="not found"):
        campaign.check_claude()


def test_agent_cmd_effort(tmp_path):
    from sma.campaign import agent_cmd
    pf = tmp_path / "p.md"
    pf.write_text("go")
    cmd = agent_cmd("claude", "claude-opus-5-5", pf, tmp_path / "s.json", tmp_path, effort="medium")
    assert cmd[-4:] == ["--model", "claude-opus-5-5", "--effort", "medium"]
    assert "--effort" not in agent_cmd("claude", None, pf, tmp_path / "s.json", tmp_path)
    assert agent_cmd("cmd:x {effort}", None, pf, tmp_path, tmp_path, effort="low")[-1] == "x low"
