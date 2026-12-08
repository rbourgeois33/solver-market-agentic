"""Matrix analysis: properties that drive the choice of Krylov method, AMG flavour and parameters.

Everything is computed on the CPU from the binary CSR. Cheap checks always run;
eigenvalue estimates (Lanczos) only with eigs=True.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .csr_io import read_csr, read_vec, write_vec


def _stats(x: np.ndarray) -> dict:
    if x.size == 0:
        return {}
    return {"min": float(x.min()), "max": float(x.max()), "mean": float(x.mean()),
            "median": float(np.median(x))}


def symmetry(A: sp.csr_matrix) -> dict:
    At = A.T.tocsr()
    P = sp.csr_matrix((np.ones(A.nnz, np.int8), A.indices, A.indptr), shape=A.shape)  # the pattern (stored zeros too)
    pattern_diff = P - P.T.tocsr()
    pattern_diff.eliminate_zeros()
    D = (A - At)
    nA = spla.norm(A)
    rel = float(spla.norm(D) / nA) if nA > 0 else 0.0
    return {
        "structurally_symmetric": pattern_diff.nnz == 0,
        "pattern_mismatch_entries": int(pattern_diff.nnz),
        "rel_asymmetry_fro": rel,          # ||A - A^T||_F / ||A||_F
        "numerically_symmetric": rel < 1e-12,
    }


def diagonal(A: sp.csr_matrix) -> dict:
    d = A.diagonal()
    absrow = np.asarray(abs(A).sum(axis=1)).ravel()
    off = absrow - np.abs(d)
    with np.errstate(divide="ignore", invalid="ignore"):
        dom = np.where(off > 0, np.abs(d) / off, np.inf)
    finite = dom[np.isfinite(dom)]
    nz_d = np.abs(d[d != 0])
    return {
        "zero_diagonal": int((d == 0).sum()),
        "positive_diagonal": int((d > 0).sum()),
        "negative_diagonal": int((d < 0).sum()),
        "abs_diag": _stats(np.abs(d)),
        "diag_ratio_max_min": float(nz_d.max() / nz_d.min()) if nz_d.size else None,
        "diag_dominance": {
            "rows_dominant(>=1)": int((dom >= 1).sum()),
            "rows_strictly_dominant(>1)": int((dom > 1).sum()),
            "ratio_stats_finite": _stats(finite),
        },
        "rows_with_only_diagonal": int((off == 0).sum()),  # e.g. Dirichlet rows
    }


def offdiag_signs(A: sp.csr_matrix) -> dict:
    C = A.tocoo()
    off = C.row != C.col
    v = C.data[off]
    return {"offdiag_positive": int((v > 0).sum()), "offdiag_negative": int((v < 0).sum()),
            "offdiag_zero_stored": int((v == 0).sum())}


def _rel_row_sum(A: sp.csr_matrix) -> np.ndarray:
    """|sum_j a_ij| / sum_j |a_ij| per row (0 for an empty row)."""
    rs = A @ np.ones(A.shape[1])
    absrow = np.asarray(abs(A).sum(axis=1)).ravel()
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(absrow > 0, np.abs(rs) / absrow, 0.0)


def row_sums(A: sp.csr_matrix) -> dict:
    rel = _rel_row_sum(A)
    return {
        "rel_row_sum": _stats(rel),        # |sum_j a_ij| / sum_j |a_ij|
        "rows_zero_sum(rel<1e-12)": int((rel < 1e-12).sum()),
        "note": "many zero row sums => constant vector close to the null space (Laplacian-like); "
                "all rows => singular (pure Neumann)",
    }


# A row or column whose |sum| / sum|a| is below this counts as summing to zero (for the null-space decision).
ZERO_SUM_REL = 1e-10
# b is projected when its component in the (constant) left null space is above this fraction of ||b||.
PROJECT_MIN_FLOOR = 1e-12


def col_sums_zero(A: sp.csr_matrix) -> tuple[bool, float]:
    """(all column sums ~0, max relative column sum): 1^T A = 0, i.e. constants span the LEFT null space."""
    rel = _rel_row_sum(A.T.tocsr())
    return bool(rel.size and rel.max() < ZERO_SUM_REL), float(rel.max()) if rel.size else 0.0


def rhs_compat(A: sp.csr_matrix, b: np.ndarray) -> dict:
    """Compatibility of b with a singular A whose null space is the constant vector.

    For A with all row sums 0 (A 1 = 0) the right null space contains the constants; the attainable
    ||b - A x|| / ||b|| is bounded below by the component of b in the LEFT null space. That is the
    constant vector when the column sums are 0 too (e.g. A symmetric): floor = |sum b| / (sqrt(n) ||b||).
    """
    n = b.size
    nb = float(np.linalg.norm(b))
    rel_row = _rel_row_sum(A)
    rows_zero = bool(rel_row.size and rel_row.max() < ZERO_SUM_REL)
    r = {"norm": nb, "sum": float(np.sum(b)), "zero_row_sums_all": rows_zero,
         "max_rel_row_sum": float(rel_row.max()) if rel_row.size else 0.0}
    if not rows_zero:
        r["left_nullspace"] = None
        return r
    cols_zero, max_col = col_sums_zero(A)
    r.update(zero_col_sums_all=cols_zero, max_rel_col_sum=max_col)
    if cols_zero:
        floor = abs(float(np.sum(b))) / (np.sqrt(n) * nb) if nb > 0 else 0.0
        r.update(left_nullspace="constant", constant_component=floor, relres_floor=floor,
                 note="relres_floor: no x reaches ||b - A x|| / ||b|| below it (b's component in the "
                      "left null space of A)")
    else:
        r.update(left_nullspace="unknown",
                 note="all row sums are 0 (A is singular) but the column sums are not: the left null space is "
                      "not the constant vector, so b may be incompatible and the attainable relres is unknown")
    return r


def structure(A: sp.csr_matrix) -> dict:
    nnz_row = np.diff(A.indptr)
    C = A.tocoo()
    band = np.abs(C.row.astype(np.int64) - C.col.astype(np.int64))
    return {
        "nrows": int(A.shape[0]), "ncols": int(A.shape[1]), "nnz": int(A.nnz),
        "nnz_per_row": _stats(nnz_row.astype(float)),
        "empty_rows": int((nnz_row == 0).sum()),
        "bandwidth": int(band.max()) if band.size else 0,
        "mean_abs_offset": float(band.mean()) if band.size else 0.0,
        "abs_value": _stats(np.abs(A.data)),
    }


def block_size(A: sp.csr_matrix, candidates=range(2, 9)) -> dict:
    """Detect a constant point-block structure (dof interleaving): for block size b, all
    rows in each group of b consecutive rows share the same block-column pattern."""
    n = A.shape[0]
    found = []
    rows = np.repeat(np.arange(n), np.diff(A.indptr))
    for b in candidates:
        if n % b:
            continue
        bc = A.indices // b
        # signature of the set of block columns of each row: (count of distinct, hash sum)
        key = rows.astype(np.int64) * (A.shape[1] // b + 1) + bc
        uniq = np.unique(key)
        urow = uniq // (A.shape[1] // b + 1)
        ubc = uniq % (A.shape[1] // b + 1)
        cnt = np.bincount(urow, minlength=n)
        h = np.bincount(urow, weights=(ubc * 2654435761 % 4294967291).astype(np.float64), minlength=n)
        cnt = cnt.reshape(-1, b); h = h.reshape(-1, b)
        same = np.all(cnt == cnt[:, :1], axis=1) & np.all(h == h[:, :1], axis=1)
        frac = float(same.mean())
        if frac > 0.99:
            found.append({"block_size": b, "fraction_consistent_blocks": frac})
    return {"candidates_consistent": found,
            "note": "a consistent b>1 suggests a system of PDEs with interleaved dofs: "
                    "try block/nodal AMG (hypre NumFunctions/Nodal, MueLu 'number of equations', "
                    "PETSc MatSetBlockSize)"}


# ---------------------------------------------------------------------------------------------
# Contiguous row blocks (e.g. two fields numbered one after the other). Application-agnostic:
# blocks get generic names b0, b1, ...; a deck names its own split (`split:`), see docs/decks.md.

ANALYSIS_VERSION = 4   # 3: detectors renamed nnz_per_row / multi_feature; 4: rhs section (b compatibility)
_BLOCK_MIN_FRAC = 0.02      # a block has at least 2% of the rows (grid-edge rows are not a field)
_SEG_MIN_GAIN = 0.2         # a change point must remove at least 20% of the feature's total variance
_SEG_MAX_BLOCKS = 4
_MERGE_FRAC = 0.002         # change points of different features closer than this (fraction of rows, >= 32) merge
_ZOOM = 32                  # rows shown on each side of a candidate


def _best_split(f: np.ndarray, c1: np.ndarray, c2: np.ndarray, lo: int, hi: int, min_rows: int):
    """Best single change point s in f[lo:hi] (lo+min_rows <= s <= hi-min_rows) minimizing the
    within-segment sum of squares (prefix sums c1, c2 of f and f^2). Returns (s, gain) or None."""
    n = hi - lo
    if n < 2 * min_rows:
        return None
    s = np.arange(lo + min_rows, hi - min_rows + 1)
    nl = (s - lo).astype(np.float64); nr = (hi - s).astype(np.float64)
    sl = c1[s] - c1[lo]; sr = c1[hi] - c1[s]
    ql = c2[s] - c2[lo]; qr = c2[hi] - c2[s]
    sse = (ql - sl * sl / nl) + (qr - sr * sr / nr)
    seg = (c2[hi] - c2[lo]) - (c1[hi] - c1[lo]) ** 2 / n
    N = len(c1) - 1
    tot = c2[N] - c1[N] ** 2 / N          # variance removed is measured against the whole feature
    if seg <= 1e-12 * max(1.0, abs(c2[hi] - c2[lo])) or tot <= 0:
        return None
    k = int(np.argmin(sse))
    return int(s[k]), float((seg - sse[k]) / tot)


def segment(f: np.ndarray, min_rows: int, min_gain: float = _SEG_MIN_GAIN,
            max_blocks: int = _SEG_MAX_BLOCKS) -> list[dict]:
    """Binary segmentation of a per-row feature into contiguous pieces of distinct mean."""
    f = np.asarray(f, dtype=np.float64)
    c1 = np.concatenate([[0.0], np.cumsum(f)])
    c2 = np.concatenate([[0.0], np.cumsum(f * f)])
    segs = [(0, len(f))]
    splits = []
    while len(segs) < max_blocks:
        best = None
        for (lo, hi) in segs:
            r = _best_split(f, c1, c2, lo, hi, min_rows)
            if r and r[1] >= min_gain and (best is None or r[1] > best[1]):
                best = (r[0], r[1], lo, hi)
        if best is None:
            break
        s, g, lo, hi = best
        segs.remove((lo, hi)); segs += [(lo, s), (s, hi)]
        splits.append({"row": s, "variance_removed": g})
    return sorted(splits, key=lambda d: d["row"])


def cross_profile(A: sp.csr_matrix) -> np.ndarray:
    """cross[s] = number of stored off-diagonal entries (i, j) with min(i,j) < s <= max(i,j),
    i.e. coupling the rows [0, s) and [s, n), for every s in 0..n."""
    n = A.shape[0]
    rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(A.indptr))
    cols = A.indices.astype(np.int64)
    off = rows != cols
    lo = np.minimum(rows[off], cols[off]); hi = np.maximum(rows[off], cols[off])
    d = np.bincount(lo + 1, minlength=n + 2)[: n + 2] - np.bincount(hi + 1, minlength=n + 2)[: n + 2]
    return np.cumsum(d)[: n + 1]


def _fro2(M: sp.csr_matrix) -> float:
    return float(np.dot(M.data, M.data))


def block_stats(A: sp.csr_matrix, splits: list[int], names: list[str] | None = None) -> dict:
    """Per-block statistics of the contiguous split given by the interior split rows (names default b0, b1...)."""
    n = A.shape[0]
    edges = [0] + sorted(splits) + [n]
    nb = len(edges) - 1
    names = names or [f"b{i}" for i in range(nb)]
    rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(A.indptr))
    br = np.searchsorted(edges, rows, side="right") - 1
    bc = np.searchsorted(edges, A.indices.astype(np.int64), side="right") - 1
    cnt = np.bincount(br * nb + bc, minlength=nb * nb).reshape(nb, nb)
    fro = np.bincount(br * nb + bc, weights=A.data * A.data, minlength=nb * nb).reshape(nb, nb)
    d = A.diagonal()
    nnz_row = np.diff(A.indptr)
    blocks = []
    for i in range(nb):
        a, b = edges[i], edges[i + 1]
        Aii = A[a:b, a:b].tocsr()
        sym = symmetry(Aii)
        rel = _rel_row_sum(Aii)
        offv = Aii.tocoo(); offv = offv.data[offv.row != offv.col]
        blocks.append({
            "name": names[i], "rows": [int(a), int(b)], "nrows": int(b - a),
            "nnz_diag_block": int(cnt[i, i]),
            "nnz_per_row_full": _stats(nnz_row[a:b].astype(float)),
            "nnz_per_row_diag_block": _stats(np.diff(Aii.indptr).astype(float)),
            "abs_diag": _stats(np.abs(d[a:b])),
            "diag_positive": int((d[a:b] > 0).sum()),
            "diag_block_symmetric": sym["numerically_symmetric"],
            "diag_block_offdiag_positive": int((offv > 0).sum()),
            "diag_block_offdiag_negative": int((offv < 0).sum()),
            "diag_block_rows_zero_sum(rel<1e-12)": int((rel < 1e-12).sum()),
        })
    coupling = []
    for i in range(nb):
        for j in range(nb):
            if i != j and cnt[i, j]:
                coupling.append({
                    "from": names[i], "to": names[j], "nnz": int(cnt[i, j]),
                    # ||A_ij||_F / sqrt(||A_ii||_F ||A_jj||_F): relative strength of the coupling block
                    "rel_fro": float(np.sqrt(fro[i, j]) / np.sqrt(np.sqrt(fro[i, i] * fro[j, j])))
                    if fro[i, i] > 0 and fro[j, j] > 0 else None,
                })
    offdiag_total = int(A.nnz - (d != 0).sum())
    cross = int(cnt.sum() - np.trace(cnt))
    return {"splits": [int(s) for s in sorted(splits)], "blocks": blocks, "coupling": coupling,
            "cross_nnz": cross, "cross_fraction_of_offdiag": cross / max(1, offdiag_total)}


def row_features(A: sp.csr_matrix) -> dict[str, np.ndarray]:
    """Per-row features whose mean changes between fields numbered one after the other."""
    n = A.shape[0]
    ip = A.indptr
    nnz_row = np.diff(ip).astype(np.float64)
    d = np.abs(A.diagonal())
    with np.errstate(divide="ignore"):
        logd = np.log10(d)
    fin = np.isfinite(logd)
    logd = np.where(fin, logd, logd[fin].min() if fin.any() else 0.0)
    relrs = _rel_row_sum(A)
    i = np.arange(n)
    nonempty = nnz_row > 0
    mincol = np.where(nonempty, np.minimum.reduceat(A.indices, np.minimum(ip[:-1], max(A.nnz - 1, 0))), i)
    maxcol = np.where(nonempty, np.maximum.reduceat(A.indices, np.minimum(ip[:-1], max(A.nnz - 1, 0))), i)
    return {"nnz_per_row": nnz_row, "log10_abs_diag": logd, "rel_row_sum": relrs,
            "_mincol": mincol, "_maxcol": maxcol}   # zoom only


def zoom(A: sp.csr_matrix, f: dict, s: int, w: int = _ZOOM) -> list[list]:
    """Rows [s-w, s+w): [row, nnz, log10|diag|, min col, max col] to locate the exact boundary."""
    a, b = max(0, s - w), min(A.shape[0], s + w)
    return [[int(r), int(f["nnz_per_row"][r]), round(float(f["log10_abs_diag"][r]), 2),
             int(f["_mincol"][r]), int(f["_maxcol"][r])] for r in range(a, b)]


def blocks(A: sp.csr_matrix) -> dict:
    """Fields numbered one after the other (contiguous row blocks). Both detectors are reported; their
    change points are APPROXIMATE (rows at a field edge can look like the other field): the zoom around
    each candidate and `sma split-stats` let the agent pin and check the exact split.
    - nnz_per_row: change points of nnz/row (fields with different stencils);
    - multi_feature: change points of nnz/row, log10|diag| and relative row sum, merged.
    Coupling between the blocks (cross entries, relative Frobenius norm) is information, not a filter:
    strongly coupled fields (e.g. two discretisations of the same unknown) are still fields."""
    n = A.shape[0]
    min_rows = max(1, int(_BLOCK_MIN_FRAC * n))
    f = row_features(A)
    seg = {k: segment(v, min_rows) for k, v in f.items() if not k.startswith("_")}
    cross = cross_profile(A)
    offdiag_total = max(1, int(A.nnz - (A.diagonal() != 0).sum()))

    pts = sorted((x["row"], k, x["variance_removed"]) for k, v in seg.items() for x in v)
    w = max(32, int(_MERGE_FRAC * n))
    groups: list[list] = []
    for p in pts:
        if groups and p[0] - groups[-1][-1][0] <= w:
            groups[-1].append(p)
        else:
            groups.append([p])
    cands = []
    for g in groups:
        row = int(np.median([p[0] for p in g]))
        cands.append({"row": row, "found_by": {k: {"row": r, "variance_removed": round(v, 4)} for r, k, v in g},
                      "cross_nnz": int(cross[row]),
                      "cross_fraction_of_offdiag": float(cross[row] / offdiag_total),
                      "zoom_columns": ["row", "nnz", "log10|diag|", "min col", "max col"],
                      "zoom": zoom(A, f, row)})

    out = {"note": "fields numbered one after the other = contiguous row blocks [start, end), generic names "
                   "b0, b1, ...; change points are approximate: read the zoom around each candidate to find "
                   "the exact first row of the next field, check a split with `sma split-stats`, then "
                   "use it in a deck: `split: {name: [start, end], ...}` (names are yours), see docs/decks.md",
           "candidate_splits": cands, "detectors": {}}
    pat = [x["row"] for x in seg["nnz_per_row"]]
    out["detectors"]["nnz_per_row"] = block_stats(A, pat) if pat else {"splits": []}
    cs = [c["row"] for c in cands]
    out["detectors"]["multi_feature"] = block_stats(A, cs) if cs else {"splits": []}
    return out

def eig_estimates(A: sp.csr_matrix, sym: bool) -> dict:
    """Lanczos/Arnoldi estimates on the Jacobi-scaled operator D^-1/2 A D^-1/2 (sym) or D^-1 A."""
    t0 = time.perf_counter()
    d = A.diagonal()
    if np.any(d == 0):
        return {"skipped": "zero diagonal"}
    out = {}
    try:
        if sym and np.all(d > 0):
            s = 1.0 / np.sqrt(d)
            S = sp.diags(s) @ A @ sp.diags(s)
            lmax = spla.eigsh(S, k=1, which="LA", tol=1e-3, maxiter=2000, return_eigenvectors=False)
            out["lambda_max_scaled"] = float(lmax[0])
            try:
                lmin = spla.eigsh(S, k=1, which="SA", tol=1e-2, maxiter=3000, return_eigenvectors=False)
                out["lambda_min_scaled"] = float(lmin[0])
                out["cond_estimate_scaled"] = float(lmax[0] / lmin[0]) if lmin[0] > 0 else None
                out["spd_estimate"] = bool(lmin[0] > 0)
            except spla.ArpackNoConvergence as e:
                out["lambda_min_scaled"] = "not converged (small eigenvalues clustered near 0: "\
                                           "typical of a large elliptic problem)"
                if len(e.eigenvalues):
                    out["lambda_min_scaled_partial"] = float(np.min(e.eigenvalues))
        else:
            S = sp.diags(1.0 / d) @ A
            lm = spla.eigs(S, k=1, which="LM", tol=1e-3, maxiter=2000, return_eigenvectors=False)
            out["spectral_radius_jacobi_scaled"] = float(abs(lm[0]))
    except spla.ArpackNoConvergence:
        out["error"] = "ARPACK did not converge"
    out["time_s"] = time.perf_counter() - t0
    return out


def hints(r: dict) -> list[str]:
    h = []
    sym = r["symmetry"]
    dg = r["diagonal"]
    n = r["structure"]["nrows"]
    if sym["numerically_symmetric"] and dg["negative_diagonal"] == 0 and dg["zero_diagonal"] == 0:
        h.append("symmetric with positive diagonal: likely SPD -> CG is the natural Krylov method "
                 "(needs a symmetric preconditioner: symmetric smoothers, same pre/post sweeps)")
    elif sym["numerically_symmetric"]:
        h.append("symmetric but diagonal not all positive: indefinite? -> MINRES-like or GMRES")
    else:
        h.append(f"nonsymmetric (rel asymmetry {sym['rel_asymmetry_fro']:.2e}) -> GMRES/BiCGStab; "
                 "AMG with nonsymmetric-aware coarsening/interpolation")
    if dg["zero_diagonal"]:
        h.append(f"{dg['zero_diagonal']} zero diagonal entries: Jacobi/GS smoothers break -> "
                 "saddle point? needs special treatment")
    off = r["offdiag_signs"]
    if off["offdiag_positive"] < 0.01 * max(1, off["offdiag_negative"]) and dg["negative_diagonal"] == 0:
        h.append("almost no positive off-diagonals: M-matrix-like (e.g. diffusion/pressure Poisson) "
                 "-> classical AMG (hypre BoomerAMG) and smoothed aggregation both well suited")
    zs = r["row_sums"]["rows_zero_sum(rel<1e-12)"]
    if zs > 0.5 * n:
        h.append(f"{zs}/{n} rows have zero row sum: constant vector is (near) null space; "
                 "default AMG near-null-space (constant) is appropriate")
        if zs == n:
            h.append("ALL rows sum to zero: matrix is singular (pure Neumann). The coarsest AMG level is singular "
                     "too: solve it with a pseudo-inverse or a few smoother sweeps rather than a plain LU "
                     "(see docs/decks.md, 'Singular systems')")
    rh = r.get("rhs") or {}
    pj = rh.get("projected")
    if pj:
        h.append(f"b was projected onto range(A) at prepare time (its constant component was "
                 f"{pj['floor_before']:.2e}*||b||, an attainable-relres floor): b.vec is the projected rhs and "
                 f"validity is measured against it; the original is b.orig.vec")
    elif rh.get("left_nullspace") == "constant" and rh.get("relres_floor", 0) > PROJECT_MIN_FLOOR:
        h.append(f"b is INCOMPATIBLE: its constant component is {rh['relres_floor']:.2e}*||b||, so no solver "
                 f"reaches a true relres below that (re-prepare without --no-project-rhs to project b)")
    elif rh.get("left_nullspace") == "unknown":
        h.append("singular A (zero row sums) with nonzero column sums: b may be incompatible and the left "
                 "null space is unknown; an invalid run with a converged library residual may mean an "
                 "attainable-relres floor above tol")
    if dg["rows_with_only_diagonal"]:
        h.append(f"{dg['rows_with_only_diagonal']} rows with only a diagonal entry (Dirichlet-like)")
    if r["block_size"]["candidates_consistent"]:
        bs = r["block_size"]["candidates_consistent"][0]["block_size"]
        h.append(f"consistent {bs}x{bs} block structure: consider nodal/block AMG")
    bl = r.get("blocks", {}).get("detectors", {})
    for det in ("nnz_per_row", "multi_feature"):
        dd = bl.get(det, {})
        if dd.get("splits"):
            desc = ", ".join(f"{b['name']} rows {b['rows'][0]}-{b['rows'][1]} "
                             f"(nnz/row {b['nnz_per_row_full']['mean']:.1f})" for b in dd["blocks"])
            h.append(f"{det} detector finds {len(dd['blocks'])} contiguous blocks: {desc}; "
                     f"{dd['cross_fraction_of_offdiag']:.1%} of the off-diagonal entries couple blocks "
                     "-> block preconditioning (split: + PETSc fieldsplit / hypre blocks: / MueLu Teko) "
                     "is an option, as is monolithic AMG; the boundary is approximate (see blocks.candidate_splits"
                     " zoom, sma split-stats)")
    ratio = dg.get("diag_ratio_max_min")
    if ratio and ratio > 1e6:
        h.append(f"diagonal varies by {ratio:.1e}: strong coefficient jumps/anisotropy -> strength "
                 "threshold and smoother choice matter")
    return h


def analyze(csr_path: str, eigs: bool = False, b_path: str | None = None) -> dict:
    t0 = time.perf_counter()
    A = read_csr(csr_path, mmap=False)
    t_read = time.perf_counter() - t0
    r = {"analysis_version": ANALYSIS_VERSION, "file": str(Path(csr_path).resolve()), "read_time_s": t_read}
    r["structure"] = structure(A)
    r["symmetry"] = symmetry(A)
    r["diagonal"] = diagonal(A)
    r["offdiag_signs"] = offdiag_signs(A)
    r["row_sums"] = row_sums(A)
    r["block_size"] = block_size(A)
    r["blocks"] = blocks(A)
    if b_path and Path(b_path).exists():
        r["rhs"] = rhs_compat(A, read_vec(b_path))
        sysj = Path(b_path).with_name("system.json")
        meta = json.loads(sysj.read_text()) if sysj.exists() else {}
        if meta.get("rhs_projection"):
            r["rhs"]["projected"] = meta["rhs_projection"]
    if eigs:
        r["eigen_estimates"] = eig_estimates(A, r["symmetry"]["numerically_symmetric"])
    r["hints"] = hints(r)
    r["total_time_s"] = time.perf_counter() - t0
    return r


def summary(r: dict) -> str:
    s = r["structure"]
    lines = [
        f"n={s['nrows']} nnz={s['nnz']} nnz/row={s['nnz_per_row']['mean']:.2f} "
        f"(min {s['nnz_per_row']['min']:.0f}, max {s['nnz_per_row']['max']:.0f}) bandwidth={s['bandwidth']}",
        f"symmetric: structural={r['symmetry']['structurally_symmetric']} "
        f"numerical={r['symmetry']['numerically_symmetric']} "
        f"(rel asym {r['symmetry']['rel_asymmetry_fro']:.2e})",
        f"diagonal: +{r['diagonal']['positive_diagonal']} -{r['diagonal']['negative_diagonal']} "
        f"0:{r['diagonal']['zero_diagonal']}, dominant rows "
        f"{r['diagonal']['diag_dominance']['rows_dominant(>=1)']}",
        f"offdiag: +{r['offdiag_signs']['offdiag_positive']} -{r['offdiag_signs']['offdiag_negative']}",
    ]
    for det, dd in r.get("blocks", {}).get("detectors", {}).items():
        if dd.get("splits"):
            lines.append(f"blocks ({det}): " + ", ".join(f"{b['name']}=[{b['rows'][0]},{b['rows'][1]})"
                                                          for b in dd["blocks"])
                         + f", cross {dd['cross_fraction_of_offdiag']:.1%}")
    if "eigen_estimates" in r:
        lines.append(f"eigs: {json.dumps(r['eigen_estimates'])}")
    rh = r.get("rhs") or {}
    if rh.get("left_nullspace"):
        lines.append(f"rhs: left null space {rh['left_nullspace']}"
                     + (f", relres floor {rh['relres_floor']:.2e}" if "relres_floor" in rh else "")
                     + (" (b projected at prepare)" if rh.get("projected") else ""))
    lines.append("hints:")
    lines += [f"  - {h}" for h in r["hints"]]
    return "\n".join(lines)


def brief(r: dict, zoom: str | None = None) -> str:
    """`sma brief`: summary() plus the block candidates in one line each; with zoom (a candidate index or
    'all'), the rows around it (the analysis' zoom table), to pin the exact first row of the next field."""
    if "structure" not in r:
        return "the analysis is empty or incomplete: the system must be prepared again (sma prepare)"
    # older analyses name the tools `sma-tools`; two detectors finding the same blocks give the same hint twice
    seen, lines = {}, []
    for ln in summary(r).replace("sma-tools ", "sma ").splitlines():
        m = re.match(r"(\s*- )(\w+) (detector finds .*)", ln)
        if m and m.group(3) in seen:
            lines[seen[m.group(3)]] = lines[seen[m.group(3)]].replace(" detector finds", f" (and {m.group(2)}) detector finds", 1)
            continue
        if m:
            seen[m.group(3)] = len(lines)
        lines.append(ln)
    cands = (r.get("blocks") or {}).get("candidate_splits") or []
    for i, c in enumerate(cands):
        found = ", ".join(f"{k} at {v['row']}" for k, v in c["found_by"].items())
        lines.append(f"block candidate {i}: row {c['row']} ({found}), cross nnz {c['cross_nnz']:,} "
                     f"({c['cross_fraction_of_offdiag']:.1%} of off-diag)")
    if cands and zoom is None:
        lines.append("approximate change points: `sma brief --zoom N` shows the rows around candidate N; "
                     "check a split with `sma split-stats SYSTEM --at ROW`")
    if zoom is not None:
        pick = range(len(cands)) if zoom == "all" else [int(zoom)]
        for i in pick:
            c = cands[i]
            lines.append(f"candidate {i} zoom ({' | '.join(c['zoom_columns'])}):")
            lines += ["  " + " ".join(str(x) for x in row) for row in c["zoom"]]
    return "\n".join(lines)


def analyze_system(csr: Path, eigs: bool = False, force: bool = False) -> dict:
    """analysis.json next to A.csr: computed, or reused when it matches this A.csr and b.vec (sha256) and version."""
    from .convert import sha256
    out = csr.with_name("analysis.json")
    bvec = csr.with_name("b.vec")
    h = sha256(csr)
    hb = sha256(bvec) if bvec.exists() else None
    old = json.loads(out.read_text()) if out.exists() else None
    if (not force and old and old.get("csr_sha256") == h and old.get("b_sha256") == hb
            and old.get("analysis_version", 1) >= ANALYSIS_VERSION and ("eigen_estimates" in old or not eigs)):
        return old
    r = analyze(str(csr), eigs=eigs, b_path=str(bvec) if hb else None)
    r["csr_sha256"] = h
    r["b_sha256"] = hb
    out.write_text(json.dumps(r, indent=2) + "\n")
    return r


def project_rhs(out_dir: Path) -> dict | None:
    """Project b onto range(A) when A is singular with the constant vector as left AND right null space
    (all row and column sums ~0) and b has a constant component above PROJECT_MIN_FLOOR.

    b.vec becomes b - mean(b); the original is kept as b.orig.vec; system.json records rhs_projection
    (and the checksums of both files). Idempotent: does nothing when system.json already records it.
    Returns a dict describing what happened (warning text included) or None if nothing applies.
    """
    from .convert import sha256
    sysj = out_dir / "system.json"
    meta = json.loads(sysj.read_text())
    if meta.get("rhs_projection"):
        return {"projected": True, "already": True, **meta["rhs_projection"]}
    A = read_csr(out_dir / "A.csr", mmap=False)
    b = read_vec(out_dir / "b.vec")
    c = rhs_compat(A, b)
    if c.get("left_nullspace") == "unknown":
        return {"projected": False, "warning": "A is singular (all row sums ~0) but its column sums are not: "
                "the left null space is unknown, b was NOT projected; b may be incompatible (an attainable "
                "relres floor above tol)."}
    floor = c.get("relres_floor")
    if c.get("left_nullspace") != "constant" or floor is None or floor <= PROJECT_MIN_FLOOR:
        return None
    bp = b - np.mean(b)
    nbp = float(np.linalg.norm(bp))
    if nbp <= 1e-12 * c["norm"]:
        return {"projected": False, "warning": "b is (almost) entirely in the null space of A (constant b on a "
                "singular A): its projection is zero, so b was NOT projected and no meaningful solve exists."}
    floor_after = abs(float(np.sum(bp))) / (np.sqrt(bp.size) * nbp)
    write_vec(out_dir / "b.orig.vec", b)
    write_vec(out_dir / "b.vec", bp)
    proj = {"method": "constant", "floor_before": floor, "floor_after": floor_after,
            "norm_before": c["norm"], "norm_after": nbp, "original": "b.orig.vec"}
    meta["rhs_projection"] = proj
    meta.setdefault("sha256", {})
    meta["sha256"]["b.vec"] = sha256(out_dir / "b.vec")
    meta["sha256"]["b.orig.vec"] = sha256(out_dir / "b.orig.vec")
    sysj.write_text(json.dumps(meta, indent=2) + "\n")
    return {"projected": True, **proj,
            "warning": f"b is incompatible with the singular A (constant component {floor:.2e}*||b||: no solver "
                       f"could reach a true relres below it). b.vec is now b - mean(b) (floor {floor_after:.1e}); "
                       f"the original is kept as b.orig.vec. Re-prepare with --no-project-rhs --force to undo."}


def _banner(text: str) -> str:
    bar = "!" * 100
    return f"{bar}\nWARNING: {text}\n{bar}"


def prepare(matrix: str, rhs: str, out: str, eigs: bool = False, force: bool = False,
            project: bool = True) -> dict:
    """A system directory from a matrix file: convert (A.csr, b.vec, system.json) + analyze (analysis.json).
    Both steps are skipped when already done from the same sources. With project (default), an incompatible
    b on a singular A with a constant null space is projected onto range(A) (see project_rhs), loudly."""
    from .convert import convert
    meta = convert(matrix, rhs, out, force)
    proj = project_rhs(Path(out)) if project else None
    if proj and proj.get("warning") and not proj.get("already"):
        print(_banner(proj["warning"]), flush=True)
    meta = json.loads((Path(out) / "system.json").read_text()) | ({"skipped": meta["skipped"]} if "skipped" in meta else {})
    return {"system": meta, "analysis": analyze_system(Path(out) / "A.csr", eigs, force), "rhs_projection": proj}
