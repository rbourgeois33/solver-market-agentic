"""Matrix analysis: properties that drive the choice of Krylov method, AMG flavour and parameters.

Everything is computed on the CPU from the binary CSR. Cheap checks always run;
eigenvalue estimates (Lanczos) only with eigs=True.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .csr_io import read_csr


def _stats(x: np.ndarray) -> dict:
    if x.size == 0:
        return {}
    return {"min": float(x.min()), "max": float(x.max()), "mean": float(x.mean()),
            "median": float(np.median(x))}


def symmetry(A: sp.csr_matrix) -> dict:
    At = A.T.tocsr()
    P = A.copy(); P.data[:] = 1.0
    Pt = At.copy(); Pt.data[:] = 1.0
    pattern_diff = (P - Pt)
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


def row_sums(A: sp.csr_matrix) -> dict:
    rs = A @ np.ones(A.shape[1])
    absrow = np.asarray(abs(A).sum(axis=1)).ravel()
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(absrow > 0, np.abs(rs) / absrow, 0.0)
    return {
        "rel_row_sum": _stats(rel),        # |sum_j a_ij| / sum_j |a_ij|
        "rows_zero_sum(rel<1e-12)": int((rel < 1e-12).sum()),
        "note": "many zero row sums => constant vector close to the null space (Laplacian-like); "
                "all rows => singular (pure Neumann)",
    }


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

ANALYSIS_VERSION = 2
_BLOCK_MIN_FRAC = 0.005     # a block has at least 0.5% of the rows
_SEG_MIN_GAIN = 0.5         # a split must remove at least half of the segment's feature variance
_SEG_MAX_BLOCKS = 4
_SNAP_FRAC = 0.001          # coupling detector: snap window (fraction of the rows, at least 16)
_CROSS_MAX = 0.05           # coupling detector: keep splits crossed by < 5% of the off-diagonal nnz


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
    tot = (c2[hi] - c2[lo]) - (c1[hi] - c1[lo]) ** 2 / n
    if tot <= 1e-12 * max(1.0, abs(c2[hi] - c2[lo])):
        return None
    k = int(np.argmin(sse))
    return int(s[k]), float(1.0 - sse[k] / tot)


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


def block_stats(A: sp.csr_matrix, splits: list[int]) -> dict:
    """Per-block statistics of the contiguous split given by the interior split rows."""
    n = A.shape[0]
    edges = [0] + sorted(splits) + [n]
    nb = len(edges) - 1
    names = [f"b{i}" for i in range(nb)]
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
        rs = Aii @ np.ones(b - a)
        absrow = np.asarray(abs(Aii).sum(axis=1)).ravel()
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = np.where(absrow > 0, np.abs(rs) / absrow, 0.0)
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


def blocks(A: sp.csr_matrix) -> dict:
    """Two detectors of contiguous row blocks; both are reported, the agent decides.
    - pattern: change points of nnz/row (fields with different stencils), approximate (a few rows);
    - coupling_stencil: change points of nnz/row, log10|diag| and relative row sum, kept only
      when few off-diagonal entries cross the split; plus the least-crossed interior row."""
    n = A.shape[0]
    min_rows = max(1, int(_BLOCK_MIN_FRAC * n))
    nnz_row = np.diff(A.indptr).astype(np.float64)
    d = np.abs(A.diagonal())
    logd = np.log10(np.where(d > 0, d, np.nan))
    logd = np.where(np.isfinite(logd), logd, np.nanmin(logd) if np.isfinite(logd).any() else 0.0)
    rs = A @ np.ones(n)
    absrow = np.asarray(abs(A).sum(axis=1)).ravel()
    with np.errstate(divide="ignore", invalid="ignore"):
        relrs = np.where(absrow > 0, np.abs(rs) / absrow, 0.0)
    features = {"nnz_per_row": nnz_row, "log10_abs_diag": logd, "rel_row_sum": relrs}
    seg = {k: segment(v, min_rows) for k, v in features.items()}

    cross = cross_profile(A)
    offdiag_total = max(1, int(A.nnz - (A.diagonal() != 0).sum()))
    # Feature change points are approximate (rows at a field edge have truncated stencils): snap each
    # one to the least-crossed row within a small window.
    w = max(16, int(_SNAP_FRAC * n))
    cand: dict[int, dict] = {}
    for k, sp_ in seg.items():
        for x in sp_:
            a, b = max(1, x["row"] - w), min(n - 1, x["row"] + w)
            r0 = int(a + np.argmin(cross[a:b + 1]))
            c = cand.setdefault(r0, {"row": r0, "found_by": {}, "feature_change_rows": {}})
            c["found_by"][k] = round(x["variance_removed"], 4)
            c["feature_change_rows"][k] = x["row"]
    if n >= 2 * min_rows:
        inner = np.arange(min_rows, n - min_rows + 1)
        s_min = int(inner[np.argmin(cross[inner])])
        cand.setdefault(s_min, {"row": s_min, "found_by": {}, "feature_change_rows": {}}
                        )["found_by"]["least_crossed"] = True
    for c in cand.values():
        c["cross_nnz"] = int(cross[c["row"]])
        c["cross_fraction_of_offdiag"] = float(cross[c["row"]] / offdiag_total)
    cands = sorted(cand.values(), key=lambda c: c["row"])

    out = {"note": "contiguous row blocks [start, end) with generic names b0, b1, ...; a deck uses a "
                   "split with `split: {name: [start, end], ...}` (names are yours), see docs/decks.md",
           "candidate_splits": cands, "detectors": {}}
    pat = [x["row"] for x in seg["nnz_per_row"]]
    out["detectors"]["pattern"] = block_stats(A, pat) if pat else {"splits": []}
    out["detectors"]["pattern"]["note"] = "raw nnz/row change points: may be off by a few rows"
    cs = [c["row"] for c in cands if c["cross_fraction_of_offdiag"] < _CROSS_MAX
          and any(k != "least_crossed" for k in c["found_by"])]
    out["detectors"]["coupling_stencil"] = block_stats(A, cs) if cs else {"splits": []}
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
            h.append("ALL rows sum to zero: matrix is singular (pure Neumann). The rhs must be "
                     "compatible; consider a null-space projection")
    if dg["rows_with_only_diagonal"]:
        h.append(f"{dg['rows_with_only_diagonal']} rows with only a diagonal entry (Dirichlet-like)")
    if r["block_size"]["candidates_consistent"]:
        bs = r["block_size"]["candidates_consistent"][0]["block_size"]
        h.append(f"consistent {bs}x{bs} block structure: consider nodal/block AMG")
    bl = r.get("blocks", {}).get("detectors", {})
    for det in ("pattern", "coupling_stencil"):
        dd = bl.get(det, {})
        if dd.get("splits"):
            desc = ", ".join(f"{b['name']} rows {b['rows'][0]}-{b['rows'][1]} "
                             f"(nnz/row {b['nnz_per_row_full']['mean']:.1f})" for b in dd["blocks"])
            h.append(f"{det} detector finds {len(dd['blocks'])} contiguous blocks: {desc}; "
                     f"{dd['cross_fraction_of_offdiag']:.1%} of the off-diagonal entries couple blocks "
                     "-> block preconditioning (split: + PETSc fieldsplit / hypre blocks: / MueLu Teko) "
                     "is an option, as is monolithic AMG")
    ratio = dg.get("diag_ratio_max_min")
    if ratio and ratio > 1e6:
        h.append(f"diagonal varies by {ratio:.1e}: strong coefficient jumps/anisotropy -> strength "
                 "threshold and smoother choice matter")
    return h


def analyze(csr_path: str, eigs: bool = False) -> dict:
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
    lines.append("hints:")
    lines += [f"  - {h}" for h in r["hints"]]
    return "\n".join(lines)
