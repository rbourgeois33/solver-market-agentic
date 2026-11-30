"""Contiguous block detection (sma.analyze.blocks) on small synthetic matrices."""
import numpy as np
import scipy.sparse as sp

from sma.analyze import block_stats, blocks, cross_profile, segment


def lap1d(n, scale=1.0):
    return sp.diags([-np.ones(n - 1), 2 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1]).tocsr() * scale


def lap2d(m, scale=1.0):
    T = lap1d(m); I = sp.identity(m)
    return (sp.kron(I, T) + sp.kron(T, I)).tocsr() * scale


def two_fields(coupled=10):
    """b0: 2D 5-point Laplacian (900 rows), b1: denser 1D 'wide' stencil (400 rows), weak coupling."""
    A0 = lap2d(30)
    n1 = 400
    offs = [-3, -2, -1, 0, 1, 2, 3]
    A1 = sp.diags([-np.ones(n1 - abs(o)) if o else 12 * np.ones(n1) for o in offs], offs).tocsr() * 1e3
    n0 = A0.shape[0]
    C = sp.lil_matrix((n0, n1))
    rng = np.random.default_rng(0)
    for k in range(coupled):
        C[rng.integers(n0), rng.integers(n1)] = -1e-2
    A = sp.bmat([[A0, C.tocsr()], [C.T.tocsr(), A1]]).tocsr()
    A.sort_indices()
    return A, n0


def test_segment_finds_mean_change():
    f = np.r_[np.full(500, 5.0), np.full(300, 13.0)]
    s = segment(f, min_rows=5)
    assert [x["row"] for x in s] == [500]
    assert s[0]["variance_removed"] > 0.99


def test_segment_ignores_noise():
    f = np.full(1000, 5.0); f[::31] = 4.0
    assert segment(f, min_rows=5) == []


def test_cross_profile_matches_bruteforce():
    A, _ = two_fields()
    c = cross_profile(A)
    C = A.tocoo()
    for s in (0, 1, 450, 900, 1299, 1300):
        brute = int(((C.row < s) != (C.col < s)).sum())
        assert c[s] == brute


def test_two_fields_detected_by_both():
    A, n0 = two_fields()
    r = blocks(A)
    assert abs(r["detectors"]["nnz_per_row"]["splits"][0] - n0) <= 5
    d = r["detectors"]["multi_feature"]
    assert len(d["splits"]) == 1 and abs(d["splits"][0] - n0) <= 32   # approximate by design
    assert [b["name"] for b in d["blocks"]] == ["b0", "b1"]
    c = r["candidate_splits"][0]
    assert any(z[0] == n0 for z in c["zoom"]) and len(c["zoom"][0]) == 5
    st = block_stats(A, [n0])                                          # exact split: exact stats
    assert st["cross_nnz"] == 20
    b0, b1 = st["blocks"]
    assert b0["diag_block_symmetric"] and b1["diag_block_symmetric"]
    assert b0["nnz_per_row_full"]["max"] <= 6 and b1["nnz_per_row_diag_block"]["median"] == 7


def test_single_field_no_split():
    r = blocks(lap2d(80))
    assert r["detectors"]["nnz_per_row"]["splits"] == []
    assert r["detectors"]["multi_feature"]["splits"] == []


def test_block_stats_coupling_strength():
    A, n0 = two_fields()
    st = block_stats(A, [n0])
    cp = {(c["from"], c["to"]): c for c in st["coupling"]}
    assert cp[("b0", "b1")]["nnz"] == 10 and cp[("b1", "b0")]["nnz"] == 10
    assert cp[("b0", "b1")]["rel_fro"] < 1e-4
