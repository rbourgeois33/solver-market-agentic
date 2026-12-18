"""sma dataset add-study / push (sma/publish.py): rows, run files, leak guard, push plan."""
import json
from pathlib import Path

import pytest
import yaml

from sma import deck as D
from sma import publish as P

REPO = "owner/ds"
EXAMPLES = Path(__file__).resolve().parents[1] / "decks" / "examples" / "hypre"
PETSC_DECK = "lib: petsc\nsolver: cg\nprecond_params: {pc_type: gamg}\nbackend_params: {mat_type: aijcusparse}\n"


@pytest.fixture(autouse=True)
def no_env_paths(monkeypatch):
    for v in ("HOME", "WORK", "SMA_WORK", "SCRATCH", "USER"):
        monkeypatch.delenv(v, raising=False)


def test_gpu_dir():
    assert P.gpu_dir("NVIDIA H100 80GB HBM3") == "h100"
    assert P.gpu_dir("AMD Instinct MI250X") == "mi250x"
    assert P.gpu_dir("AMD Instinct MI300A") == "mi300a"
    assert P.gpu_dir("NVIDIA GeForce RTX 4090") == "4090"


def test_hypre_mgr_calls_follow_the_driver():
    d = D.load(EXAMPLES / "fgmres_mgr_amg.yaml")
    sig = {("mgr", "LevelFRelaxType"): "HYPRE_MGRSetLevelFRelaxType(HYPRE_Solver solver, HYPRE_Int *relax_type)"}
    calls = P.hypre_calls(D.to_hypre(d, 1e-8), d, sig)
    assert "HYPRE_MGRCreate(&mgr);" in calls
    assert "HYPRE_MGRSetCpointsByContiguousBlock(mgr, 2, 1, block_starts, num_cpts, cpt_index);" in calls
    assert "HYPRE_MGRSetLevelFRelaxType(mgr, (HYPRE_Int[]){2});" in calls
    assert "HYPRE_MGRSetFSolverAtLevel(mgr, amg_b0, 0);" in calls
    assert any(c.startswith("HYPRE_MGRSetCoarseSolver(mgr, HYPRE_BoomerAMGSolve") and "amg_b1" in c for c in calls)
    assert calls[-1] == "HYPRE_ParCSRFlexGMRESSetPrecond(solver, HYPRE_MGRSolve, HYPRE_MGRSetup, mgr);"
    assert not any("BoomerAMGSetLevelFRelaxType" in c for c in calls)


def test_hypre_fsai_and_boomeramg_calls():
    d = D.load(EXAMPLES / "pcg_fsai.yaml")
    calls = P.hypre_calls(D.to_hypre(d, 1e-8), d, {})
    assert "HYPRE_FSAICreate(&fsai);" in calls
    assert "HYPRE_FSAISetAlgoType(fsai, 3);" in calls
    assert calls[-1] == "HYPRE_ParCSRPCGSetPrecond(solver, HYPRE_FSAISolve, HYPRE_FSAISetup, fsai);"
    assert not any("BoomerAMG" in c for c in calls)
    d = {"lib": "hypre", "solver": "pcg", "solver_params": {}, "precond_params": {"StrongThreshold": 0.25},
         "backend_params": {}}
    calls = P.hypre_calls(D.to_hypre(d, 1e-8), d, {})
    assert "HYPRE_BoomerAMGSetStrongThreshold(amg, 0.25);" in calls
    assert calls[-1].startswith("HYPRE_ParCSRPCGSetPrecond(solver, HYPRE_BoomerAMGSolve")


def test_muelu_half_precision_names_the_entry_point_that_reads_it(tmp_path):
    (tmp_path / "belos.xml").write_text("<ParameterList/>")
    (tmp_path / "muelu.xml").write_text("<ParameterList/>")
    base = {"lib": "muelu", "solver": "Pseudoblock CG", "solver_params": {}, "backend_params": {}}
    half = P.native(tmp_path, {**base, "precond_params": {"half precision": True}})[0]
    assert "Stratimikos" in half and "does not read it" in half
    plain = P.native(tmp_path, {**base, "precond_params": {}})[0]
    assert "(MueLu::CreateTpetraPreconditioner)" in plain and "half" not in plain


def test_failure_reason():
    assert P.failure_reason({"valid": True}) is None
    e = {"valid": False, "result": {"error": "driver crashed or timed out after 930 s"}}
    assert P.failure_reason(e) == "timed out after 930 s"
    e = {"valid": False, "result": {"error": "", "lib_converged": True, "true_relres": 1.4e-6}}
    assert P.failure_reason(e).startswith("library stopped on its own criterion but true relres 1.4e-06")
    e = {"valid": False, "result": {"error": "boom in /some/path/file.cpp"}}
    assert "/some" not in P.failure_reason(e)


# ------------------------------------------------------------------ add-study on a fake campaign
def make(tmp_path, deck_txt=PETSC_DECK):
    ds, sysd, c = tmp_path / "ds", tmp_path / "sys", tmp_path / "camp"
    (ds / "matrices" / "m1").mkdir(parents=True)
    sha = {"A.csr": "a" * 64, "b.vec": "b" * 64}
    (ds / "matrices.jsonl").write_text(json.dumps({"name": "m1", "nrows": 10, "nnz": 28, "csr_bytes": 400,
                                                   "origin": "app", "expert_decks": {"nvidia": "?", "amd": "?"}}) + "\n")
    (ds / "matrices" / "m1" / "info.json").write_text(json.dumps({"system_sha256": sha}))
    sysd.mkdir()
    (sysd / "system.json").write_text(json.dumps({"sha256": sha}))
    (c / "runs").mkdir(parents=True)
    (c / "campaign.json").write_text(json.dumps({"system": str(sysd), "budget": 5, "tol": 1e-8,
                                                 "solves_per_setup": 0, "solve_repeats": 10}))
    (c / "orchestrator.log").write_text("[x] campaign c: agent claude model m-1 effort medium mode slurm budget 5\n")
    (c / "reasoning.md").write_text("notes\n")
    stack = {"petsc": {"version": "3.26.1", "spack_hash": "x", "deps": ["cuda"]},
             "cuda": {"version": "12.8.0", "spack_hash": "y", "deps": []},
             "trilinos": {"version": "17.3.0", "spack_hash": "z", "deps": []}}
    runs = []
    for i, (valid, t) in enumerate([(True, 0.02), (False, None)]):
        rid = f"20261210-00000{i}-abc"
        (c / "runs" / rid).mkdir()
        (c / "runs" / rid / "deck.yaml").write_text(deck_txt)
        (c / "runs" / rid / "petsc.opts").write_text("-ksp_type cg -pc_type gamg")
        runs.append({"id": rid, "submitted": 1796390784.0, "deck": yaml.safe_load(deck_txt), "charged": True,
                     "valid": valid, "mem_ok": True, "sma_commit": "abc", "stack": stack,
                     "result": {"gpu": "NVIDIA H100 80GB HBM3", "t_solve_median": t, "t_setup_median": 0.5,
                                "iterations": 20, "true_relres": 8.83e-9 if valid else 3e-3,
                                "gpu_mem_peak_bytes": 2**30, "error": "", "lib_converged": False}})
    (c / "journal.jsonl").write_text("".join(json.dumps(e) + "\n" for e in runs))
    return ds, c


def test_add_study_rows_files(tmp_path):
    ds, c = make(tmp_path)
    P.add_study([str(c)], None, None, None, ds, REPO, offline=True)
    rows = P.read_jsonl(ds / "results.jsonl")
    assert len(rows) == 2 and list(rows[0]) == list(P.ROW_KEYS)
    ok, bad = rows
    assert ok["true_relres"] == "8.8e-09" and ok["solve_ms"] == 20.0 and ok["valid"]
    assert bad["failure_reason"] == "not converged: true relres 3.0e-03"
    assert ok["deck_file"] == f"https://huggingface.co/datasets/{REPO}/blob/main/matrices/m1/results/h100/petsc/runs/{ok['run']}.yaml"
    assert ok["reasoning"].endswith("matrices/m1/results/h100/petsc/reasoning.md")
    assert ok["versions"] == {"petsc": "3.26.1", "cuda": "12.8.0"}
    assert (ok["agent"], ok["agent_model"], ok["agent_effort"], ok["budget"]) == ("claude", "m-1", "medium", 5)
    f = ds / P.rel(REPO, ok["deck_file"])
    assert D.load(f)["lib"] == "petsc" and f.read_text().endswith(PETSC_DECK)
    assert "-ksp_type cg -pc_type gamg" in f.read_text()
    # again: the study's rows are replaced, not added
    P.add_study([str(c)], None, None, None, ds, REPO, offline=True)
    assert len(P.read_jsonl(ds / "results.jsonl")) == 2


def test_expert_and_speedup(tmp_path):
    ds, c = make(tmp_path)
    rid = json.loads((c / "journal.jsonl").read_text().splitlines()[0])["id"]
    with pytest.raises(SystemExit, match="expert-label"):
        P.add_study([], f"{c}:{rid}", None, None, ds, REPO, offline=True)
    P.add_study([str(c)], f"{c}:{rid}", "App 1.0", None, ds, REPO, offline=True)
    rows = P.read_jsonl(ds / "results.jsonl")
    ex = [r for r in rows if r["kind"] == "expert"]
    assert len(ex) == 1 and ex[0]["expert_label"] == "App 1.0" and "/petsc/expert/" in ex[0]["deck_file"]
    assert {r["speedup_vs_expert"] for r in rows if r["valid"]} == {1.0}


def test_refuses_matrix_not_in_dataset(tmp_path):
    ds, c = make(tmp_path)
    (ds / "matrices" / "m1" / "info.json").write_text(json.dumps({"system_sha256": {"A.csr": "c" * 64}}))
    with pytest.raises(SystemExit, match="not a matrix of the dataset"):
        P.add_study([str(c)], None, None, None, ds, REPO, offline=True)


def test_leak_guard(tmp_path, monkeypatch):
    monkeypatch.setenv("USER", "someuser")
    ds, c = make(tmp_path, PETSC_DECK + "comment: tuned by someuser\n")
    with pytest.raises(SystemExit, match=r"contains \$USER"):
        P.add_study([str(c)], None, None, None, ds, REPO, offline=True)
    assert P.read_jsonl(ds / "results.jsonl") == []  # nothing written


def test_push_plan(tmp_path):
    ds, c = make(tmp_path)
    P.add_study([str(c)], None, None, None, ds, REPO, offline=True)
    run = sorted((ds / "matrices/m1/results/h100/petsc/runs").iterdir())[0]
    remote = {p.relative_to(ds).as_posix(): {"size": p.stat().st_size, "oid": P.git_blob_sha1(p), "lfs_sha256": None}
              for p in ds.rglob("*") if p.is_file()}
    remote["matrices/m1/results/h100/petsc/runs/old-run.yaml"] = {"size": 1, "oid": "x", "lfs_sha256": None}
    remote["matrices/m1/expert_amd.yaml"] = {"size": 1, "oid": "x", "lfs_sha256": None}  # not a study dir: kept
    remote["matrices/m1/A.csr"] = {"size": 4, "oid": "x", "lfs_sha256": "0" * 64}      # remote only: kept
    run.write_text(run.read_text() + "# changed\n")
    up, dele = P.plan_push(ds, remote, [])
    assert up == [run.relative_to(ds).as_posix()]
    assert dele == ["matrices/m1/results/h100/petsc/runs/old-run.yaml"]
    up, dele = P.plan_push(ds, remote, ["matrices/m1/expert_amd.yaml"])
    assert "matrices/m1/expert_amd.yaml" in dele


def test_agent_column(tmp_path):
    ds, c = make(tmp_path)
    (c / "orchestrator.log").write_text("[x] campaign /w/agent c: agent codex model None effort high mode slurm budget 5\n")
    assert P.agent_of(c) == ("codex", None, "high")
    (c / "orchestrator.log").write_text("[x] campaign c: agent cmd:my cli {prompt_file} model None effort None mode local\n")
    assert P.agent_of(c) == ("cmd", None, None)
    (c / "orchestrator.log").write_text("[x] campaign c: agent codex model a effort None mode slurm budget 5\n"
                                        "[y] campaign c: agent claude model a effort None mode slurm budget 5\n")
    with pytest.raises(SystemExit, match="several agent settings"):
        P.agent_of(c)
    # rows published before the column: agent studies get "claude" when results.jsonl is rewritten
    old = {k: None for k in P.ROW_KEYS if k != "agent"}
    P.write_jsonl(ds / "results.jsonl", [dict(old, matrix="mx", gpu="g", lib="hypre", kind="agent", run="o1"),
                                          dict(old, matrix="mx", gpu="g", lib="hypre", kind="expert", run="o2")])
    (c / "orchestrator.log").write_text("[x] campaign c: agent codex model m effort low mode slurm budget 5\n")
    P.add_study([str(c)], None, None, None, ds, REPO, offline=True)
    rows = {r["run"]: r for r in P.read_jsonl(ds / "results.jsonl")}
    assert rows["o1"]["agent"] == "claude" and rows["o2"]["agent"] is None
    assert {r["agent"] for r in rows.values() if r["matrix"] == "m1"} == {"codex"}
