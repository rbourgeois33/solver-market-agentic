"""RHS compatibility (sma.analyze.rhs_compat) and the prepare-time projection (project_rhs / prepare)."""
import json

import numpy as np
import scipy.sparse as sp

from sma.analyze import prepare, rhs_compat
from sma.csr_io import read_vec, write_vec
import scipy.io


def neumann2d(m):
    """5-point Laplacian with pure Neumann boundaries: every row and column sums to 0."""
    T = sp.diags([-np.ones(m - 1), 2 * np.ones(m), -np.ones(m - 1)], [-1, 0, 1]).tolil()
    T[0, 0] = T[m - 1, m - 1] = 1
    T = T.tocsr()
    I = sp.identity(m)
    return (sp.kron(I, T) + sp.kron(T, I)).tocsr()


def _system(tmp_path, A, b, name="sys"):
    mtx, rhs = tmp_path / f"{name}.mtx", tmp_path / f"{name}_b.vec"
    scipy.io.mmwrite(mtx, A)
    write_vec(rhs, b)
    return str(mtx), str(rhs), str(tmp_path / name)


def test_compat_floor_constant():
    A = neumann2d(10)
    rng = np.random.default_rng(0)
    b = rng.standard_normal(100)
    b -= b.mean()
    b += 1e-3  # constant component
    r = rhs_compat(A, b)
    assert r["left_nullspace"] == "constant"
    assert np.isclose(r["relres_floor"], abs(b.sum()) / (10 * np.linalg.norm(b)))


def test_compat_regular_matrix():
    A = neumann2d(10) + sp.identity(100)
    assert rhs_compat(A, np.ones(100))["left_nullspace"] is None


def test_compat_nonsymmetric_unknown():
    A = neumann2d(6).tolil()
    A[0, 1] -= 0.5  # row 0 sums to -0.5: fix it on the diagonal so rows still sum to 0
    A[0, 0] += 0.5
    r = rhs_compat(A.tocsr(), np.ones(36))
    assert r["zero_row_sums_all"] and r["left_nullspace"] == "unknown"


def test_prepare_projects_incompatible_b(tmp_path, capsys):
    A = neumann2d(12)
    rng = np.random.default_rng(1)
    b = rng.standard_normal(144)
    b -= b.mean()
    b += 0.05
    out = prepare(*_system(tmp_path, A, b))
    assert "WARNING" in capsys.readouterr().out
    d = tmp_path / "sys"
    bp, bo = read_vec(d / "b.vec"), read_vec(d / "b.orig.vec")
    assert np.allclose(bo, b) and abs(bp.sum()) < 1e-12 and np.allclose(bp, b - b.mean())
    meta = json.loads((d / "system.json").read_text())
    assert meta["rhs_projection"]["floor_before"] > 1e-3
    assert out["analysis"]["rhs"]["projected"]["method"] == "constant"
    assert out["analysis"]["rhs"]["relres_floor"] < 1e-12
    assert any("projected onto range(A)" in h for h in out["analysis"]["hints"])
    # idempotent: a second prepare reuses everything and keeps the projection
    out2 = prepare(*_system(tmp_path, A, b))
    assert "WARNING" not in capsys.readouterr().out
    assert np.allclose(read_vec(d / "b.vec"), bp) and out2["system"]["rhs_projection"]


def test_prepare_no_project(tmp_path, capsys):
    A = neumann2d(8)
    b = np.linspace(1, 2, 64)
    out = prepare(*_system(tmp_path, A, b), project=False)
    d = tmp_path / "sys"
    assert not (d / "b.orig.vec").exists() and np.allclose(read_vec(d / "b.vec"), b)
    assert out["analysis"]["rhs"]["relres_floor"] > 0.1
    assert any("INCOMPATIBLE" in h for h in out["analysis"]["hints"])


def test_prepare_constant_b_not_projected(tmp_path, capsys):
    out = prepare(*_system(tmp_path, neumann2d(8), np.ones(64)))
    assert "NOT projected" in capsys.readouterr().out
    assert not (tmp_path / "sys" / "b.orig.vec").exists()
    assert out["system"].get("rhs_projection") is None


def test_prepare_compatible_b_untouched(tmp_path, capsys):
    b = np.linspace(-1, 1, 64)  # sum 0
    prepare(*_system(tmp_path, neumann2d(8), b))
    assert "WARNING" not in capsys.readouterr().out
    assert not (tmp_path / "sys" / "b.orig.vec").exists()
