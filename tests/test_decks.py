"""Deck validation, translation and the GPU check: the effective options are what the driver gets."""
from pathlib import Path

import pytest

from sma import deck as D
from sma import gpu

EXAMPLES = sorted((Path(__file__).resolve().parents[1] / "decks" / "examples").glob("*/*.yaml"))


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_examples_pass_the_gpu_check(path):
    d = D.load(path)
    assert gpu.refused(d) == [], gpu.refused(d)
    assert D.krylov_family(d) is not None


def petsc(**sections):
    return D.validate({"lib": "petsc", "solver": "cg", **sections})


def test_petsc_key_in_two_sections_is_refused():
    with pytest.raises(D.DeckError, match="both"):
        petsc(precond_params={"pc_type": "gamg", "mat_type": "aij"}, backend_params={"mat_type": "aijkokkos"})


@pytest.mark.parametrize("sec", ["solver_params", "precond_params", "backend_params"])
def test_petsc_dash_keys_are_refused(sec):
    with pytest.raises(D.DeckError, match="without the dash"):
        petsc(**{sec: {"-mat_type": "aij"}})


def test_petsc_ksp_type_comes_from_solver():
    with pytest.raises(D.DeckError, match="solver"):
        petsc(solver_params={"ksp_type": "gmres"})


def test_gpu_check_sees_what_the_driver_gets(tmp_path):
    d = petsc(backend_params={"mat_type": "aij"}, precond_params={"pc_type": "gamg", "mg_levels_pc_type": "sor"})
    opts = (tmp_path / "x").mkdir() or D.translate(d, 1e-6, tmp_path / "x")
    text = Path(opts["config"]).read_text()
    assert "-mat_type aij " in text + " " and "-ksp_rtol 1e-06" in text
    bad = {f["key"] for f in gpu.refused(d)}
    assert bad == {"mat_type", "mg_levels_pc_type"}


def test_tools_defaults_are_checked():
    f = {x["key"]: x["status"] for x in gpu.classify(petsc())}
    assert f["mat_type"] == "gpu" and f["pc_type"] == "gpu"   # aijkokkos, gamg: set by the tools


def test_petsc_families_are_gpu_ksp_types():
    gpu_ksp = set(gpu.rules()["petsc"]["rules"]["ksp_type"]["gpu"])
    for fam, per_lib in D.KRYLOV_FAMILIES.items():
        assert per_lib["petsc"] <= gpu_ksp, (fam, per_lib["petsc"] - gpu_ksp)
        assert per_lib["hypre"] <= set(D.HYPRE_SOLVERS)


@pytest.mark.parametrize("solver,fam,side", [("Pseudoblock CG", "cg", "left"), ("pseudoblock cg", "cg", "left"),
                                             ("BiCGStab", "bicgstab", "right"), ("Pseudoblock GMRES", "gmres", "right"),
                                             ("TFQMR", "bicgstab", "right"), ("MINRES", "cg", "left")])
def test_muelu_family_and_side(solver, fam, side):
    d = D.validate({"lib": "muelu", "solver": solver})
    assert D.krylov_family(d) == fam and D.muelu_prec_side(d) == side


def test_muelu_request_has_prec_side(tmp_path):
    r = D.translate(D.validate({"lib": "muelu", "solver": "BiCGStab"}), 1e-8, tmp_path)
    assert r["prec_side"] == "right"


def test_hypre_value_with_space_is_a_deck_error():
    d = D.validate({"lib": "hypre", "solver": "pcg", "precond_params": {"RelaxType": "a b"}})
    with pytest.raises(D.DeckError):
        D.to_hypre(d, 1e-8)


def test_muelu_default_smoother_is_host_only():
    bad = gpu.refused(D.validate({"lib": "muelu", "solver": "Pseudoblock CG"}))
    assert [(f["key"], f["status"]) for f in bad] == [("smoother: type (default) / relaxation: type (default)", "host_only")]


def test_do_not_try_inside_coarse_and_levels():
    d = D.validate({"lib": "muelu", "solver": "Pseudoblock CG", "precond_params": {
        "smoother: type": "CHEBYSHEV", "level 1": {"smoother: type": "RELAXATION",
                                                  "smoother: params": {"relaxation: type": "MT Gauss-Seidel"}}}})
    bad = {f["key"]: f["status"] for f in gpu.refused(d)}
    assert bad == {"level 1 / smoother: params / relaxation: type": "do_not_try"}


def test_setup_default_refused_only_when_measured():
    d = D.validate({"lib": "muelu", "solver": "Pseudoblock CG", "precond_params": {"smoother: type": "CHEBYSHEV"}})
    assert gpu.refused(d) == []
    assert [f["key"] for f in gpu.refused(d, setup_measured=True)] == ["aggregation: coloring algorithm (default)"]


def test_nullspace_key_petsc_only(tmp_path):
    d = petsc(precond_params={"pc_type": "gamg"}, nullspace="constant")
    req = D.translate(d, 1e-6, tmp_path)
    assert req["nullspace"] == "constant"
    assert "nullspace" not in (tmp_path / "petsc.opts").read_text()
    with pytest.raises(D.DeckError, match="only value"):
        petsc(nullspace="rigid")
    with pytest.raises(D.DeckError, match="PETSc deck key"):
        D.validate({"lib": "hypre", "solver": "pcg", "nullspace": "constant"})


def hypre(**kw):
    return D.validate({"lib": "hypre", "solver": "pcg", **kw})


def test_precond_precision_single(tmp_path):
    req = D.translate(hypre(precond_precision="single", precond_params={"CoarsenType": 8}), 1e-8, tmp_path)
    assert req["precond_precision"] == "single"
    assert "precision" not in (tmp_path / "hypre.cfg").read_text()


def test_precond_precision_double_is_the_default_request(tmp_path):
    a = D.translate(hypre(precond_precision="double"), 1e-8, tmp_path / "a")
    b = D.translate(hypre(), 1e-8, tmp_path / "b")
    assert "precond_precision" not in a
    assert {k: v for k, v in a.items() if k != "config"} == {k: v for k, v in b.items() if k != "config"}


@pytest.mark.parametrize("solver", ["gmres", "fgmres", "bicgstab"])
def test_precond_precision_single_solvers(solver):
    hypre(solver=solver, precond_precision="single")


@pytest.mark.parametrize("deck, match", [
    ({"solver": "lgmres", "precond_precision": "single"}, "needs solver one of"),
    ({"solver": "cogmres", "precond_precision": "single"}, "needs solver one of"),
    ({"precond_precision": "half"}, "expected one of"),
    ({"precond_precision": "single", "split": {"u": [0, 5], "p": [5, 8]},
      "blocks": {"u": {}, "p": {}}}, "not available with a split"),
])
def test_precond_precision_refused(deck, match):
    with pytest.raises(D.DeckError, match=match):
        hypre(**deck)


@pytest.mark.parametrize("lib", ["petsc", "muelu"])
def test_precond_precision_hypre_only(lib):
    with pytest.raises(D.DeckError, match="hypre deck key"):
        D.validate({"lib": lib, "solver": "cg", "precond_precision": "single"})
