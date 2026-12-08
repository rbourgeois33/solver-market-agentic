"""Deck `split:` / `blocks:` validation, translation and GPU rules."""
import copy

import pytest

from sma import deck as D
from sma import gpu
from sma.deck import amg_family

PETSC = {"lib": "petsc", "solver": "cg", "split": {"P0": [0, 10], "P1": [10, 15]},
         "precond_params": {"pc_type": "fieldsplit", "pc_fieldsplit_type": "additive",
                            "fieldsplit_P0_ksp_type": "preonly", "fieldsplit_P0_pc_type": "hypre",
                            "fieldsplit_P1_ksp_type": "preonly", "fieldsplit_P1_pc_type": "gamg",
                            "fieldsplit_P1_mg_levels_pc_type": "sor",
                            "fieldsplit_P1_mg_coarse_pc_type": "lu"}}
HYPRE = {"lib": "hypre", "solver": "pcg", "split": {"a": [0, 10], "b": [10, 15]},
         "blocks": {"a": {"precond_params": {"CoarsenType": 8, "RelaxType": 18}},
                    "b": {"precond_params": {"CoarsenType": 6, "AggInterpType": 6}}}}


def v(d, n=15):
    return D.validate(copy.deepcopy(d), n)


def test_valid_decks():
    v(PETSC)
    v(HYPRE)


@pytest.mark.parametrize("split,msg", [
    ({"a": [0, 10]}, "at least 2"),
    ({"a": [0, 10], "b": [11, 15]}, "must start at 10"),
    ({"a": [0, 10], "b": [10, 14]}, "has 15 rows"),
    ({"a_x": [0, 10], "b": [10, 15]}, "letters and digits"),
    ({"a": [0, 10], "b": [10, 10]}, "non-empty"),
])
def test_bad_split(split, msg):
    d = copy.deepcopy(PETSC); d["split"] = split
    with pytest.raises(D.DeckError, match=msg):
        v(d)


def test_hypre_blocks_must_match():
    d = copy.deepcopy(HYPRE); del d["blocks"]["b"]
    with pytest.raises(D.DeckError, match="exactly the split names"):
        v(d)
    d = copy.deepcopy(HYPRE); d["precond_params"] = {"CoarsenType": 8}
    with pytest.raises(D.DeckError, match="blocks:"):
        v(d)


def test_blocks_only_for_hypre_and_petsc_needs_fieldsplit():
    d = copy.deepcopy(PETSC); d["blocks"] = {"P0": {}, "P1": {}}
    with pytest.raises(D.DeckError, match="hypre only"):
        v(d)
    d = copy.deepcopy(PETSC); d["precond_params"]["pc_type"] = "gamg"
    with pytest.raises(D.DeckError, match="fieldsplit"):
        v(d)


def test_translate(tmp_path):
    f = D.translate(v(PETSC), 1e-6, tmp_path / "p")
    assert (tmp_path / "p" / "split.txt").read_text() == "split P0 0 10\nsplit P1 10 15\n"
    assert f["split"].endswith("split.txt")
    assert "-fieldsplit_P0_pc_type hypre" in (tmp_path / "p" / "petsc.opts").read_text()
    D.translate(v(HYPRE), 1e-6, tmp_path / "h")
    cfg = (tmp_path / "h" / "hypre.cfg").read_text()
    assert "block_param a CoarsenType 8" in cfg and "block_param b AggInterpType 6" in cfg
    assert "precond_param" not in cfg


def test_gpu_rules_see_through_fieldsplit():
    d = v(PETSC)
    f = {x["key"]: x for x in gpu.classify(d)}
    assert f["fieldsplit_P1_mg_levels_pc_type"]["status"] == "host_only"       # sor under a split
    assert f["fieldsplit_P1_mg_coarse_pc_type"]["status"] == "exempt"
    assert f["pc_type"]["status"] == "host_setup"                              # k = 0: allowed
    assert not any(x["key"] == "pc_type" for x in gpu.refused(d))
    assert any(x["key"] == "pc_type" for x in gpu.refused(d, setup_measured=True))  # k > 0: refused


def test_gpu_rules_hypre_blocks():
    keys = {(x["key"], x["status"]) for x in gpu.refused(v(HYPRE))}
    assert ("blocks / b / CoarsenType", "host_only") in keys
    assert ("blocks / b / AggInterpType", "do_not_try") in keys
    assert not any(k.startswith("blocks / a") for k, _ in keys)


def test_amg_family_blocks():
    assert amg_family(v(PETSC)) == "classical"   # a hypre sub-preconditioner
    d = copy.deepcopy(PETSC); d["precond_params"]["fieldsplit_P0_pc_type"] = "gamg"
    assert amg_family(v(d)) == "aggregation"
    assert amg_family(v(HYPRE)) == "classical"


MUELU = {"lib": "muelu", "solver": "Pseudoblock CG", "split": {"a": [0, 10], "b": [10, 15]},
         "precond_params": {"Inverse Type": "BJ", "Inverse Factory Library": {
             "BJ": {"Type": "Block Jacobi", "Inverse Type 1": "ML1", "Inverse Type 2": "ML2"},
             "ML1": {"Type": "MueLu", "smoother: type": "CHEBYSHEV", "aggregation: coloring algorithm": "mis2 aggregation",
                     "aggregation: symmetrize graph after dropping": "strong wins"},
             "ML2": {"Type": "MueLu", "smoother: type": "RELAXATION",
                     "smoother: params": {"relaxation: type": "Symmetric Gauss-Seidel"}}}}}


def test_gpu_rules_muelu_teko():
    d = v(MUELU)
    bad = {x["key"]: x["status"] for x in gpu.refused(d)}
    assert bad == {"Inverse Factory Library / ML2 / smoother: params / relaxation: type": "host_only"}
    hs = {x["key"] for x in gpu.refused(d, setup_measured=True)}
    assert "Inverse Factory Library / ML2 / aggregation: coloring algorithm (default)" in hs
    assert not any("ML1" in k and "coloring" in k for k in hs)


def test_translate_muelu_split(tmp_path):
    f = D.translate(v(MUELU), 1e-6, tmp_path)
    assert f["split"].endswith("split.txt")
    assert 'name="Inverse Factory Library"' in (tmp_path / "muelu.xml").read_text()


def test_pchypre_rules():
    d = v({"lib": "petsc", "solver": "cg", "split": {"P0": [0, 10], "P1": [10, 15]},
           "precond_params": {"pc_type": "fieldsplit",
                              "fieldsplit_P0_pc_type": "hypre", "fieldsplit_P0_pc_hypre_type": "boomeramg",
                              "fieldsplit_P0_pc_hypre_boomeramg_coarsen_type": "PMIS",
                              "fieldsplit_P0_pc_hypre_boomeramg_relax_type_all": "l1scaled-Jacobi",
                              "fieldsplit_P0_pc_hypre_boomeramg_interp_type": "ext+i",
                              "fieldsplit_P1_pc_type": "hypre",
                              "fieldsplit_P1_pc_hypre_boomeramg_coarsen_type": "Falgout",
                              "fieldsplit_P1_pc_hypre_boomeramg_relax_type_coarse": "Gaussian-elimination"}})
    f = {x["key"]: x["status"] for x in gpu.classify(d)}
    assert f["fieldsplit_P0_pc_hypre_boomeramg_coarsen_type"] == "gpu"
    assert f["fieldsplit_P0_pc_hypre_boomeramg_relax_type_all"] == "gpu"
    assert f["fieldsplit_P0_pc_hypre_boomeramg_interp_type"] == "gpu"
    assert f["fieldsplit_P1_pc_hypre_boomeramg_coarsen_type"] == "host_only"
    assert f["fieldsplit_P1_pc_hypre_boomeramg_relax_type_coarse"] == "exempt"
    assert f["fieldsplit_P0_pc_type"] == "host_setup"
    assert any(x["key"] == "fieldsplit_P0_pc_type" for x in gpu.refused(d, setup_measured=True))


def refused(d):
    return gpu.refused(D.validate(copy.deepcopy(d)))


def test_muelu_mis2_needs_symmetrized_graph():
    base = {"lib": "muelu", "solver": "Pseudoblock CG",
            "precond_params": {"smoother: type": "CHEBYSHEV", "aggregation: coloring algorithm": "mis2 aggregation"}}
    assert [f["status"] for f in refused(base)] == ["invalid"]
    ok = dict(base, precond_params={**base["precond_params"],
                                    "aggregation: symmetrize graph after dropping": "strong wins"})
    assert refused(ok) == []
    weak = dict(base, precond_params={**base["precond_params"],
                                      "aggregation: symmetrize graph after dropping": "weak wins",
                                      "aggregation: dropping may create Dirichlet": False})
    assert [f["status"] for f in refused(weak)] == ["invalid"]
    teko = {"lib": "muelu", "solver": "Pseudoblock CG", "split": {"a": [0, 5], "b": [5, 10]},
            "precond_params": {"Inverse Type": "BJ", "Inverse Factory Library": {
                "BJ": {"Type": "Block Jacobi", "Inverse Type 1": "M", "Inverse Type 2": "M"},
                "M": {"Type": "MueLu", **base["precond_params"]}}}}
    assert [f["status"] for f in refused(teko)] == ["invalid"]


def test_petsc_prolongator_filter_needs_cusparse():
    d = {"lib": "petsc", "solver": "cg", "precond_params": {"pc_type": "gamg", "pc_gamg_prolongator_filter": 0.05}}
    assert [f["status"] for f in refused(d)] == ["invalid"]  # tools' default mat_type aijkokkos
    assert refused(dict(d, backend_params={"mat_type": "aijcusparse", "vec_type": "cuda"})) == []
    assert refused(dict(d, precond_params={"pc_type": "gamg", "pc_gamg_prolongator_filter": 0})) == []


# ---------------------------------------------------------------- hypre MGR / FSAI
MGR = {"lib": "hypre", "solver": "fgmres", "precond": "mgr", "split": {"a": [0, 10], "b": [10, 12], "c": [12, 15]},
       "mgr_levels": [["b", "c"], ["c"]],
       "precond_params": {"LevelFRelaxType": [2, 2], "LevelRestrictType": [0, 0]},
       "blocks": {"a": {"precond_params": {"RelaxType": 18}}, "c": {"precond_params": {"CoarsenType": 8}}}}


def test_mgr_roles_and_translation():
    d = v(MGR)
    assert D.mgr_roles(d) == {"a": ("F", 0), "b": ("F", 1), "c": ("coarse", 2)}
    cfg = D.to_hypre(d, 1e-8).splitlines()
    assert cfg[:4] == ["solver fgmres", "precond mgr", "mgr_level 0 b,c", "mgr_level 1 c"]
    assert "precond_param LevelFRelaxType 2,2" in cfg and "block_param a RelaxType 18" in cfg


@pytest.mark.parametrize("change,msg", [
    ({"mgr_levels": [["a", "b", "c"]]}, "eliminate at least one block"),
    ({"mgr_levels": [["c"], ["b"]]}, "kept at the previous level"),
    ({"precond_params": {"LevelFRelaxType": [2]}}, "per-level list"),
    ({"mgr_levels": [["c"]]}, "neither"),  # a and b eliminated together: a's BoomerAMG has no role
    ({"split": None}, "needs a split"),
])
def test_mgr_invalid(change, msg):
    d = copy.deepcopy(MGR)
    for k, x in change.items():
        if x is None:
            d.pop(k)
            d.pop("blocks")
        else:
            d[k] = x
    with pytest.raises(D.DeckError, match=msg):
        v(d)


def test_mgr_keys_only_for_hypre_and_mgr():
    with pytest.raises(D.DeckError, match="hypre deck keys"):
        v({**PETSC, "precond": "mgr"})
    with pytest.raises(D.DeckError, match="mgr_levels: is required"):
        v({**HYPRE, "mgr_levels": [["b"]]})
    with pytest.raises(D.DeckError, match="takes no split"):
        v({**HYPRE, "precond": "fsai", "blocks": None})


def test_mgr_fsai_gpu_rules():
    d = v({**MGR, "precond_params": {"LevelRestrictType": [0, 13]}})
    st = {f["key"]: f["status"] for f in gpu.classify(d)}
    assert st["mgr / LevelRestrictType"] == "invalid"
    assert st["blocks / a / RelaxType"] == "gpu"  # block BoomerAMG: BoomerAMG rules
    f = v({"lib": "hypre", "solver": "pcg", "precond": "fsai", "precond_params": {"AlgoType": 1}})
    assert gpu.refused(f, setup_measured=True) and not gpu.refused(f, setup_measured=False)
    assert not gpu.refused(v({"lib": "hypre", "solver": "pcg", "precond": "fsai"}), setup_measured=True)
