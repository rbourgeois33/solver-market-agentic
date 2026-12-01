"""Convert a linear system (MatrixMarket or PETSc binary) to the SMA binary format.

A built-in test matrix is also accepted instead of a file, to try the tools without a matrix of your own:
`poisson2d:N` (5-point Laplacian on an N x N grid) or `poisson3d:N` (7-point, N x N x N), Dirichlet, SPD.

Output directory layout (a "system"):
  A.csr        matrix (sma.csr_io format)
  b.vec        right-hand side
  system.json  provenance: sources, sha256 of outputs, shape, nnz, conversion timings
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import scipy.io
import scipy.sparse as sp

from .csr_io import read_csr, read_vec, write_csr, write_vec

PETSC_MAT_ID = 1211216
PETSC_VEC_ID = 1211214


def sha256(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def _petsc_int_width(path: Path, nz: int, nrows: int) -> int:
    """PETSc binary ints are 32-bit unless PETSc was built with 64-bit indices: infer from size. The file
    may continue after the matrix with other PETSc objects (some applications append the right-hand side
    Vec): then the matrix must be followed by a Vec class id."""
    size = path.stat().st_size
    for w in (4, 8):
        end = 4 * w + nrows * w + nz * w + nz * 8
        if size == end:
            return w
        if size > end:
            with open(path, "rb") as f:
                f.seek(end)
                nxt = np.fromfile(f, ">i4" if w == 4 else ">i8", 1)
            if len(nxt) and int(nxt[0]) == PETSC_VEC_ID:
                return w
    raise ValueError(f"{path}: size does not match a PETSc AIJ binary with 32 or 64-bit ints")


def read_petsc_mat(path: Path) -> sp.csr_matrix:
    with open(path, "rb") as f:
        hdr = np.fromfile(f, ">i4", 4)
        if hdr[0] == PETSC_MAT_ID:  # 32-bit PetscInt header (could still be 64-bit data: checked by size)
            m, n, nz = int(hdr[1]), int(hdr[2]), int(hdr[3])
        else:  # PETSc built with 64-bit indices writes the header as int64
            f.seek(0)
            hdr = np.fromfile(f, ">i8", 4)
            if hdr[0] != PETSC_MAT_ID:
                raise ValueError(f"{path}: not a PETSc Mat binary (classid {hdr[0]})")
            m, n, nz = int(hdr[1]), int(hdr[2]), int(hdr[3])
        w = _petsc_int_width(path, nz, m)
        f.seek(4 * w)
        it = ">i4" if w == 4 else ">i8"
        rowlen = np.fromfile(f, it, m).astype(np.int64)
        cols = np.fromfile(f, it, nz)
        vals = np.fromfile(f, ">f8", nz).astype("<f8")
    rowptr = np.zeros(m + 1, np.int64)
    np.cumsum(rowlen, out=rowptr[1:])
    return sp.csr_matrix((vals, cols.astype(np.int64), rowptr), shape=(m, n))


def read_petsc_vec(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        hdr = np.fromfile(f, ">i4", 2)
        if hdr[0] != PETSC_VEC_ID:
            raise ValueError(f"{path}: not a PETSc Vec binary")
        n = int(hdr[1])
        if path.stat().st_size != 8 + 8 * n:  # 64-bit int header
            f.seek(0)
            n = int(np.fromfile(f, ">i8", 2)[1])
        return np.fromfile(f, ">f8", n).astype("<f8")


def _detect(path: Path) -> str:
    with open(path, "rb") as f:
        head = f.read(16)
    if head.startswith(b"%%MatrixMarket"):
        return "mtx"
    if head.startswith(b"SMACSR01") or head.startswith(b"SMAVEC01"):
        return "sma"
    cid = int.from_bytes(head[:4], "big")
    if cid in (PETSC_MAT_ID, PETSC_VEC_ID) or int.from_bytes(head[:8], "big") in (PETSC_MAT_ID, PETSC_VEC_ID):
        return "petsc"
    raise ValueError(f"{path}: unknown format")


SYNTHETIC = re.compile(r"^poisson([23])d:(\d+)$")


def synthetic(spec: str) -> sp.csr_matrix | None:
    """poisson2d:N / poisson3d:N (see the module docstring), or None if spec is not one."""
    m = SYNTHETIC.match(str(spec))
    if not m:
        return None
    dim, n = int(m.group(1)), int(m.group(2))
    t = sp.diags([-np.ones(n - 1), 2 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1], format="csr")
    eye = sp.identity(n, format="csr")
    if dim == 2:
        return sp.csr_matrix(sp.kron(t, eye) + sp.kron(eye, t))
    return sp.csr_matrix(sp.kron(sp.kron(t, eye), eye) + sp.kron(sp.kron(eye, t), eye) + sp.kron(sp.kron(eye, eye), t))


def load_matrix(path: Path) -> sp.csr_matrix:
    A = synthetic(str(path))
    if A is not None:
        return A
    fmt = _detect(path)
    if fmt == "mtx":
        A = scipy.io.mmread(path)  # multithreaded fast_matrix_market parser (scipy >= 1.12)
        return sp.csr_matrix(A)
    if fmt == "petsc":
        return read_petsc_mat(path)
    return read_csr(path, mmap=False)


def load_rhs(spec: str, n: int) -> np.ndarray:
    if spec == "ones":
        return np.ones(n)
    if spec == "zeros":
        return np.zeros(n)
    path = Path(spec)
    fmt = _detect(path)
    if fmt == "mtx":
        b = scipy.io.mmread(path)
        b = b.toarray() if sp.issparse(b) else np.asarray(b)
        return b.ravel().astype(np.float64)
    if fmt == "petsc":
        return read_petsc_vec(path)
    return read_vec(path)


def _source_ids(matrix: str, rhs: str) -> dict:
    if SYNTHETIC.match(matrix):  # built-in matrix: its name identifies it
        ids = {"source_matrix": matrix, "source_matrix_sha256": hashlib.sha256(matrix.encode()).hexdigest()}
    else:
        ids = {"source_matrix": str(Path(matrix).resolve()), "source_matrix_sha256": sha256(Path(matrix))}
    if rhs in ("ones", "zeros"):
        ids.update(source_rhs=rhs, source_rhs_sha256=None)
    else:
        ids.update(source_rhs=str(Path(rhs).resolve()), source_rhs_sha256=sha256(Path(rhs)))
    return ids


def up_to_date(out_dir: Path, ids: dict) -> bool:
    """True if out_dir already holds this conversion: same sources (by sha256), same rhs, and
    the binary files still match the checksums recorded at conversion."""
    try:
        meta = json.loads((out_dir / "system.json").read_text())
    except (OSError, ValueError):
        return False
    if any(meta.get(k) != v for k, v in ids.items() if k.endswith("sha256") or k == "source_rhs"):
        return False
    return all((out_dir / f).exists() and sha256(out_dir / f) == h for f, h in meta.get("sha256", {}).items())


def convert(matrix: str, rhs: str, out: str, force: bool = False) -> dict:
    out_dir = Path(out)
    ids = _source_ids(matrix, rhs)
    if not force and up_to_date(out_dir, ids):
        meta = json.loads((out_dir / "system.json").read_text())
        meta["skipped"] = "already converted from the same sources (use --force to redo)"
        return meta
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    A = load_matrix(Path(matrix))
    t_read_src = time.perf_counter() - t0
    if A.shape[0] != A.shape[1]:
        raise ValueError(f"matrix is not square: {A.shape}")
    b = load_rhs(rhs, A.shape[0])
    if b.size != A.shape[0]:
        raise ValueError(f"rhs size {b.size} != nrows {A.shape[0]}")
    t0 = time.perf_counter()
    write_csr(out_dir / "A.csr", A)
    write_vec(out_dir / "b.vec", b)
    (out_dir / "b.orig.vec").unlink(missing_ok=True)  # left by an earlier rhs projection (sma.analyze.project_rhs)
    t_write = time.perf_counter() - t0
    t0 = time.perf_counter()
    A2 = read_csr(out_dir / "A.csr", mmap=False)
    t_read_bin = time.perf_counter() - t0
    meta = {
        **ids,
        "nrows": int(A2.shape[0]),
        "nnz": int(A2.nnz),
        "sha256": {"A.csr": sha256(out_dir / "A.csr"), "b.vec": sha256(out_dir / "b.vec")},
        "timings_s": {"read_source": t_read_src, "write_binary": t_write, "read_binary": t_read_bin},
    }
    (out_dir / "system.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta
