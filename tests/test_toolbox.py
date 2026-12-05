"""Agent toolbox: sma derive (deck variants), runs / show (journal views), log (lib.log digests)."""
import json
from pathlib import Path

import pytest
import yaml

from sma import deck as D
from sma import derive as V, logdigest as L, runview as R

BASE = """lib: petsc
solver: cg
solver_params: {ksp_max_it: 500, ksp_norm_type: unpreconditioned}
precond_params:
  pc_type: gamg
  pc_gamg_threshold: 0.0
  mg_levels_ksp_max_it: 1
backend_params: {mat_type: aijkokkos, vec_type: kokkos}
"""


@pytest.fixture
def decks(tmp_path):
    d = tmp_path / "decks"
    d.mkdir()
    (d / "p01.yaml").write_text(BASE)
    return d


def load(p):
    return yaml.safe_load(Path(p).read_text())


def test_parse_value():
    assert V.parse_value("1e-5") == 1e-5 and V.parse_value("2") == 2 and V.parse_value("true") is True
    assert V.parse_value("") is None and V.parse_value("0,0.25,0,1.05") == "0,0.25,0,1.05"
    assert V.parse_value("[1, 2]") == [1, 2]


def test_derive_replace_insert_unset(decks):
    rep = V.derive(str(decks / "p01.yaml"), "p02.yaml",
                   ["mg_levels_ksp_max_it=2", "mg_coarse_pc_type=svd", "ksp_rtol=9.5e-5", "log_view="],
                   ["pc_gamg_threshold"], [], None, decks)
    d = load(decks / "p02.yaml")
    assert d["precond_params"]["mg_levels_ksp_max_it"] == 2
    assert d["precond_params"]["mg_coarse_pc_type"] == "svd"
    assert d["solver_params"]["ksp_rtol"] == 9.5e-5
    assert "log_view" in d["precond_params"] and d["precond_params"]["log_view"] is None
    assert "pc_gamg_threshold" not in d["precond_params"]
    assert list(d["precond_params"])[:2] == ["pc_type", "mg_levels_ksp_max_it"]  # order kept
    assert "~ precond_params.mg_levels_ksp_max_it: 1 -> 2" in rep
    D.load(decks / "p02.yaml")


def test_derive_section_path_top_level_and_backend(decks):
    V.derive(str(decks / "p01.yaml"), "m01.yaml", ["solver=minres", "nullspace=constant",
             "mat_type=aijcusparse", "solver_params.pc_side=right"], [], [], "x", decks)
    d = load(decks / "m01.yaml")
    assert d["solver"] == "minres" and d["nullspace"] == "constant" and d["comment"] == "x"
    assert d["backend_params"]["mat_type"] == "aijcusparse" and d["solver_params"]["pc_side"] == "right"


def test_derive_sweep(decks):
    V.derive(str(decks / "p01.yaml"), None, [], [], [["mg_levels_ksp_max_it", "1", "2", "3"]], None, decks)
    names = sorted(p.name for p in decks.glob("p01_*.yaml"))
    assert names == [f"p01_mg_levels_ksp_max_it{i}.yaml" for i in (1, 2, 3)]
    V.derive(str(decks / "p01.yaml"), "s_{v0}_{v1}.yaml", [], [],
             [["pc_gamg_threshold", "0", "0.01"], ["mat_type", "aijkokkos", "aijcusparse"]], None, decks)
    assert len(list(decks.glob("s_*.yaml"))) == 4


def test_derive_refusals(decks, tmp_path):
    base = str(decks / "p01.yaml")
    with pytest.raises(D.DeckError, match="decks are written in"):
        V.derive(base, str(tmp_path / "out.yaml"), ["ksp_rtol=1e-5"], [], [], None, decks)
    V.derive(base, "p02.yaml", ["ksp_rtol=1e-5"], [], [], None, decks)
    with pytest.raises(D.DeckError, match="exists"):
        V.derive(base, "p02.yaml", ["ksp_rtol=1e-6"], [], [], None, decks)
    V.derive(base, "p02.yaml", ["ksp_rtol=1e-6"], [], [], None, decks, force=True)
    with pytest.raises(D.DeckError, match="not in the deck"):
        V.derive(base, "p03.yaml", [], ["nope"], [], None, decks)
    with pytest.raises(D.DeckError, match="ksp_type"):  # the result is validated
        V.derive(base, "p04.yaml", ["ksp_type=gmres"], [], [], None, decks)
    assert not (decks / "p04.yaml").exists()


def test_derive_hypre_existing_and_explicit(decks):
    (decks / "h01.yaml").write_text("lib: hypre\nsolver: pcg\nsolver_params: {MaxIter: 500, TwoNorm: 1}\n"
                                    "precond_params: {StrongThreshold: 0.25, RelaxType: 18}\n")
    V.derive(str(decks / "h01.yaml"), "h02.yaml", ["StrongThreshold=0.5", "precond_params.AggNumLevels=1"],
             [], [], None, decks)
    d = load(decks / "h02.yaml")
    assert d["precond_params"] == {"StrongThreshold": 0.5, "RelaxType": 18, "AggNumLevels": 1}


def test_ambiguous_key(decks):
    d = {"lib": "hypre", "solver": "pcg", "solver_params": {"PrintLevel": 1}, "precond_params": {"PrintLevel": 1}}
    with pytest.raises(D.DeckError, match="several places"):
        V.resolve(d, "PrintLevel")


# ------------------------------------------------------------------ runs / show
def entry(rid, deck_file, cost, its, valid=True, **r):
    res = {"iterations": its, "true_relres": 5e-5, "t_solve_median": cost, "t_solve_min": cost * 0.99,
           "t_solve_max": cost * 1.01, "t_solve": [cost] * 3, "iterations_all": [its] * 3,
           "converged_reason": "CONVERGED_RTOL", "operator_complexity": 1.5, **r}
    return {"id": rid, "deck_file": deck_file, "why": f"why {deck_file}", "valid": valid, "cost": cost,
            "deck": {"lib": "petsc", "solver": "cg", "precond_params": {"mg_levels_ksp_max_it": its // 9}},
            "result": res}


@pytest.fixture
def journal():
    return [entry("20261201-090000-aaaaaa", "p01.yaml", 0.040, 9),
            entry("20261201-090100-bbbbbb", "p02.yaml", 0.030, 18, residual_history=[1, 2.0, 0.5, 1e-5]),
            entry("20261201-090200-cccccc", "p01.yaml", 0.035, 9, valid=False)]


def test_find_run(journal):
    assert R.find_run(journal, "p01")["id"].endswith("cccccc")  # latest run of the deck
    assert R.find_run(journal, "bbbbbb")["deck_file"] == "p02.yaml"
    assert R.find_run(journal, "best")["deck_file"] == "p02.yaml"
    with pytest.raises(SystemExit, match="several"):
        R.find_run(journal, "20261201")


def test_runs_table(journal):
    t = R.runs_table(journal, sort="cost")
    lines = t.splitlines()
    assert "bbbbbb" in lines[1] and "cccccc" in lines[3]
    assert len(R.runs_table(journal, valid_only=True).splitlines()) == 4


def test_show_and_compare(journal, tmp_path):
    s = R.show_run(tmp_path, journal[1])
    assert "per solve: 30.00 30.00 30.00" in s and "grows to 2.0e+00 x r0 at it 1" in s
    c = R.compare_runs(tmp_path, journal[0], journal[1])
    assert "~ precond_params.mg_levels_ksp_max_it: 1 -> 2" in c and "do not overlap" in c


# ------------------------------------------------------------------ log digests
MONITOR = "".join(f"  {i} KSP Residual norm {v:e}\n" for _ in range(2) for i, v in enumerate([1.0, 3.0, 0.1, 1e-5]))

HYPRE = """
Iters       ||r||_2     conv.rate  ||r||_2/||b||_2
-----    ------------   ---------  ------------
    1    1.000000e-01    0.100000    1.000000e-01
    2    1.000000e-03    0.010000    1.000000e-03

    28            1             28                0
"""

LOG_VIEW = """------------------------------------------------------------------ PETSc Performance Summary: ---
Event                Count      Time (sec)     Flop
--- Event Stage 0: Main Stage

MatMult             1169 1.0 2.0000e-01 1.0 5.96e+10 1.0 0.0e+00 0.0e+00 0.0e+00  0 28  0  0  0   0 57  0  0  0 300000    300000       0 0.00e+00    0 0.00e+00 100
KSPSolve              11 1.0 5.6971e-01 1.0 9.55e+10 1.0 0.0e+00 0.0e+00 0.0e+00  0 46  0  0  0   1 91  0  0  0 167592    n/a       4 4.48e-04   10 1.40e+02 100
MatSolve             121 1.0 1.0000e-03 1.0 1.00e+05 1.0 0.0e+00 0.0e+00 0.0e+00  0  0  0  0  0   0  0  0  0  0  100    n/a       0 0.00e+00    0 0.00e+00 0
---------------------------------------------------------------------------------------------------------------------------------------------------------------
"""


def test_log_digests(tmp_path):
    p = tmp_path / "lib.log"
    p.write_text(MONITOR)
    out = L.log_digest(p)
    assert "2 solves monitored" in out and "grows to 3.0e+00 x r0 at it 1" in out
    p.write_text(HYPRE)
    out = L.log_digest(p)
    assert "1.0e-01 1.0e-03" in out and "2.8e+01" not in out
    p.write_text(LOG_VIEW)
    out = L.log_digest(p)
    assert out.index("KSPSolve") < out.index("MatMult") and "HOST (GPU %F < 100): MatSolve" in out
    p.write_text("")
    assert "empty" in L.log_digest(p)


MUELU = """lib: muelu
solver: Pseudoblock CG
solver_params: {Maximum Iterations: 1000}
precond_params:
  multigrid algorithm: sa
  'smoother: type': CHEBYSHEV
  'smoother: params': {'chebyshev: degree': 2}
  'coarse: type': KLU2
"""
MUELU_CAT = {"muelu": [{"name": "smoother: type"}, {"name": "smoother: params"}, {"name": "coarse: type"},
                       {"name": "multigrid algorithm"}],
             "ifpack2": [{"name": "chebyshev: degree"}, {"name": "chebyshev: ratio eigenvalue"},
                         {"name": "relaxation: type"}],
             "belos": {"Pseudoblock CG": [{"name": "Maximum Iterations"}]}}


def test_derive_muelu_nested_paths(decks, monkeypatch):
    monkeypatch.setattr(V, "_catalog", lambda lib: MUELU_CAT)
    d = yaml.safe_load(MUELU)
    # PARENT.KEY follows PARENT where it is in the deck (the --sweep that failed in a campaign)
    assert V.resolve(d, "smoother: params.chebyshev: degree") == \
        ("precond_params", "smoother: params", "chebyshev: degree")
    assert V.resolve(d, "chebyshev: degree") == ("precond_params", "smoother: params", "chebyshev: degree")
    # a new Ifpack2-only key goes under "smoother: params"; a MueLu key to precond_params
    assert V.resolve(d, "chebyshev: ratio eigenvalue") == \
        ("precond_params", "smoother: params", "chebyshev: ratio eigenvalue")
    assert V.resolve(d, "coarse: type") == ("precond_params", "coarse: type")
    # no "smoother: params" yet: created
    d2 = yaml.safe_load(MUELU)
    del d2["precond_params"]["smoother: params"]
    assert V.resolve(d2, "relaxation: type") == ("precond_params", "smoother: params", "relaxation: type")
    assert V.resolve(d2, "smoother: params.chebyshev: degree") == \
        ("precond_params", "smoother: params", "chebyshev: degree")
    with pytest.raises(D.DeckError, match="not in the deck"):
        V.resolve(d2, "smoother: params.chebyshev: degree", for_set=False)
    # split deck: an Ifpack2-only key needs its full path
    d3 = dict(yaml.safe_load(MUELU), split={"blocks": []})
    del d3["precond_params"]["smoother: params"]
    with pytest.raises(D.DeckError, match="full path"):
        V.new_place(d3, "relaxation: type")


def test_derive_muelu_nested_sweep(decks, monkeypatch):
    monkeypatch.setattr(V, "_catalog", lambda lib: MUELU_CAT)
    (decks / "m01.yaml").write_text(MUELU)
    V.derive(str(decks / "m01.yaml"), "m_cheb{v}.yaml", [], [],
             [["smoother: params.chebyshev: degree", "1", "3"]], None, decks)
    assert load(decks / "m_cheb3.yaml")["precond_params"]["smoother: params"] == {"chebyshev: degree": 3}
    V.derive(str(decks / "m01.yaml"), "m02.yaml", ["chebyshev: ratio eigenvalue=20"], [], [], None, decks)
    assert load(decks / "m02.yaml")["precond_params"]["smoother: params"] == \
        {"chebyshev: degree": 2, "chebyshev: ratio eigenvalue": 20}


def test_derive_precond_precision_top_level(decks):
    (decks / "h01.yaml").write_text("lib: hypre\nsolver: pcg\nprecond_params: {CoarsenType: 8}\n")
    V.derive(str(decks / "h01.yaml"), "h02.yaml", ["precond_precision=single"], [], [], None, decks)
    d = load(decks / "h02.yaml")
    assert d["precond_precision"] == "single" and "precond_precision" not in d["precond_params"]
    D.load(decks / "h02.yaml")
