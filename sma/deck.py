"""Input decks: one configuration in YAML, in each library's own parameter names.

The deck format (keys, native names, block preconditioners, the defaults the tools set) is documented
in docs/decks.md. This module validates a deck, classifies its Krylov / AMG family, and translates it
into the native inputs of the drivers (hypre setter lines, MueLu/Belos XML, PETSc options).
"""
from __future__ import annotations

import re
from pathlib import Path
from xml.sax.saxutils import quoteattr

import yaml

LIBS = ("hypre", "muelu", "petsc")
SECTIONS = ("solver_params", "precond_params", "backend_params")
# All run on the GPU: vector/matvec work through the ParKrylov function table (device ParVectors), only
# the small Hessenberg/Givens arrays on the host (hypre-3.2.1 src/krylov/{gmres,lgmres,cogmres}.c).
HYPRE_SOLVERS = ("pcg", "gmres", "fgmres", "lgmres", "cogmres", "bicgstab")
# hypre preconditioners (deck `precond:`, default boomeramg): BoomerAMG (with split: sma's additive block-Jacobi,
# one BoomerAMG per block), MGR (hypre's multigrid reduction on the split: blocks) and FSAI.
HYPRE_PRECONDS = ("boomeramg", "mgr", "fsai")
SPLIT_NAME = re.compile(r"^[A-Za-z0-9]+$")                 # becomes a PETSc option prefix
FIELDSPLIT_PREFIX = re.compile(r"^(?:fieldsplit_[A-Za-z0-9]+_)*")

# Outer Krylov methods by family (campaign --krylov). cg: methods for symmetric matrices; gmres: Arnoldi
# methods; bicgstab: short-recurrence methods for nonsymmetric matrices. MueLu (Belos) names are
# classified by substring in krylov_family (Belos names are case-insensitive and registered at run time).
KRYLOV_FAMILIES = {
    "cg": {"hypre": {"pcg"},
           "petsc": {"cg", "pipecg", "pipecgrr", "groppcg", "fcg", "pipefcg", "cr", "pipecr", "minres", "symmlq"}},
    "gmres": {"hypre": {"gmres", "fgmres", "lgmres", "cogmres"},
              "petsc": {"gmres", "fgmres", "lgmres", "dgmres", "pgmres", "pipefgmres", "gcr", "pipegcr"}},
    "bicgstab": {"hypre": {"bicgstab"},
                 "petsc": {"bcgs", "ibcgs", "fbcgs", "fbcgsr", "bcgsl", "pipebcgs", "tfqmr", "tcqmr", "cgs"}},
}
AMG_FAMILIES = ("classical", "aggregation")


class DeckError(ValueError):
    pass


def load(path: str | Path, nrows: int | None = None) -> dict:
    try:
        d = yaml.safe_load(Path(path).read_text())
    except yaml.YAMLError as e:
        raise DeckError(f"not valid YAML: {e}") from None
    return validate(d, nrows)


def validate(d: dict, nrows: int | None = None) -> dict:
    if not isinstance(d, dict):
        raise DeckError("deck must be a mapping")
    extra = set(d) - {"lib", "solver", *SECTIONS, "comment", "split", "blocks", "nullspace", "precond", "mgr_levels"}
    if extra:
        raise DeckError(f"unknown top-level keys: {sorted(extra)}")
    if d.get("lib") not in LIBS:
        raise DeckError(f"lib must be one of {LIBS}")
    if not isinstance(d.get("solver"), str):
        raise DeckError("solver (native Krylov name) is required")
    if d["lib"] == "hypre" and d["solver"] not in HYPRE_SOLVERS:
        raise DeckError(f"hypre solver must be one of {HYPRE_SOLVERS}")
    if ("precond" in d or "mgr_levels" in d) and d["lib"] != "hypre":
        raise DeckError("precond: and mgr_levels: are hypre deck keys (the other libraries choose the "
                        "preconditioner with their own parameters)")
    if d["lib"] == "hypre":
        d.setdefault("precond", "boomeramg")
        if d["precond"] not in HYPRE_PRECONDS:
            raise DeckError(f"hypre precond must be one of {HYPRE_PRECONDS}")
        if ("mgr_levels" in d) != (d["precond"] == "mgr"):
            raise DeckError("mgr_levels: is required with precond: mgr, and only there")
    for s in SECTIONS:
        if d.get(s) is None:
            d[s] = {}
        if not isinstance(d[s], dict):
            raise DeckError(f"{s} must be a mapping")
    if d["lib"] == "muelu" and d["backend_params"]:
        raise DeckError("muelu has no backend_params (Kokkos / vendor sparse library choices are build-time)")
    if "nullspace" in d:
        if d["lib"] != "petsc":
            raise DeckError("nullspace: is a PETSc deck key (hypre and MueLu have no null-space attachment)")
        if d["nullspace"] != "constant":
            raise DeckError("nullspace: the only value is `constant` (the constant vector is removed from b "
                            "and, as null space of A, from the iterates)")
    if d["lib"] == "petsc":
        _validate_petsc(d)
    _validate_split(d, nrows)
    return d


def _validate_petsc(d: dict) -> None:
    """The three sections are merged into one PETSc options database: a key must appear once, without
    its dash; the Krylov method is `solver`."""
    seen: dict[str, str] = {}
    for s in SECTIONS:
        for k in d[s]:
            if str(k).startswith("-"):
                raise DeckError(f"{s}: write PETSc options without the dash ({k!r} -> {str(k).lstrip('-')!r})")
            if k == "ksp_type":
                raise DeckError(f"{s}: ksp_type is set by `solver:`")
            if k in seen:
                raise DeckError(f"{k!r} is in both {seen[k]} and {s}: set it once")
            seen[k] = s


def _validate_split(d: dict, nrows: int | None) -> None:
    sp, bl = d.get("split"), d.get("blocks")
    if sp is None:
        if bl is not None:
            raise DeckError("blocks: needs a split: (the row ranges of the blocks)")
        if d["lib"] == "hypre" and d["precond"] == "mgr":
            raise DeckError("hypre precond: mgr needs a split: (its blocks are MGR's fields)")
        return
    if not isinstance(sp, dict) or len(sp) < 2:
        raise DeckError("split must map at least 2 block names to [start, end] row ranges")
    prev = 0
    for name, r in sp.items():
        if not SPLIT_NAME.match(str(name)):
            raise DeckError(f"split name {name!r}: letters and digits only (it becomes a PETSc prefix)")
        if not (isinstance(r, (list, tuple)) and len(r) == 2 and all(isinstance(x, int) for x in r)):
            raise DeckError(f"split {name}: expected [start, end] (integers, end excluded), got {r!r}")
        if r[0] != prev or r[1] <= r[0]:
            raise DeckError(f"split {name}: {r} must start at {prev} (blocks in row order, contiguous, "
                            "non-empty)")
        prev = r[1]
    if nrows is not None and prev != nrows:
        raise DeckError(f"split covers rows [0, {prev}) but the matrix has {nrows} rows")
    if d["lib"] == "hypre" and d["precond"] == "fsai":
        raise DeckError("hypre precond: fsai takes no split: (it is a whole-matrix preconditioner)")
    if d["lib"] == "hypre" and d["precond"] == "mgr":
        _validate_mgr(d)
    elif d["lib"] == "hypre":
        if not isinstance(bl, dict) or set(bl) != set(sp):
            raise DeckError(f"hypre with split: needs blocks: with exactly the split names {list(sp)}")
        if d["precond_params"]:
            raise DeckError("hypre with split: put BoomerAMG parameters in blocks: {name: {precond_params}}")
        for name, b in bl.items():
            b = b or {}
            if set(b) - {"precond_params"} or not isinstance(b.get("precond_params") or {}, dict):
                raise DeckError(f"blocks {name}: only precond_params (a mapping) is allowed")
    elif bl is not None:
        raise DeckError(f"blocks: is for hypre only ({d['lib']}: use native parameters, see docs/decks.md)")
    if d["lib"] == "petsc" and str(d["precond_params"].get("pc_type", "")) != "fieldsplit":
        raise DeckError("petsc with split: needs precond_params pc_type: fieldsplit")


def mgr_roles(d: dict) -> dict[str, tuple[str, int]]:
    """For an MGR deck: block name -> ("F", level) if that level eliminates exactly this block, or
    ("coarse", nlevels) if it is the only block left after the last level."""
    names = list(d["split"])
    kept_prev, roles = names, {}
    for lev, kept in enumerate(d["mgr_levels"]):
        elim = [n for n in kept_prev if n not in kept]
        if len(elim) == 1:
            roles[elim[0]] = ("F", lev)
        kept_prev = kept
    if len(kept_prev) == 1:
        roles[kept_prev[0]] = ("coarse", len(d["mgr_levels"]))
    return roles


def _validate_mgr(d: dict) -> None:
    """mgr_levels: one list per MGR level, the blocks kept as C-points there (each level keeps a non-empty
    strict subset of the previous one). blocks: optional; blocks.<name>.precond_params configures the
    BoomerAMG that solves block <name>: the F-solver of the level that eliminates exactly that block, or the
    coarse solver when it is the only block left."""
    sp, lv, bl = d["split"], d["mgr_levels"], d.get("blocks") or {}
    if not isinstance(lv, list) or not lv:
        raise DeckError("mgr_levels: a list of levels, each a list of the blocks kept as C-points, e.g. [[b1]]")
    prev = list(sp)
    for i, kept in enumerate(lv):
        if not isinstance(kept, list) or not kept or not all(isinstance(n, str) for n in kept):
            raise DeckError(f"mgr_levels[{i}]: a non-empty list of block names")
        if set(kept) - set(prev) or len(set(kept)) != len(kept):
            raise DeckError(f"mgr_levels[{i}] = {kept}: names must be distinct blocks kept at the previous "
                            f"level ({prev})")
        if len(kept) == len(prev):
            raise DeckError(f"mgr_levels[{i}] = {kept}: each level must eliminate at least one block")
        prev = kept
    if not isinstance(bl, dict):
        raise DeckError("blocks: a mapping {name: {precond_params: {...}}}")
    roles = mgr_roles(d)
    for name, b in bl.items():
        b = b or {}
        if name not in sp:
            raise DeckError(f"blocks {name}: not in the split")
        if set(b) - {"precond_params"} or not isinstance(b.get("precond_params") or {}, dict):
            raise DeckError(f"blocks {name}: only precond_params (a mapping) is allowed")
        if name not in roles:
            raise DeckError(f"blocks {name}: with MGR a block's BoomerAMG is the F-solver of the level that "
                            "eliminates exactly that block, or the coarse solver when it is the only block "
                            "left; block " + name + " is neither (give it no blocks: entry)")
    for k, v in d["precond_params"].items():
        if isinstance(v, (list, tuple)) and len(v) != len(lv):
            raise DeckError(f"precond_params {k}: per-level list of {len(v)} values, but mgr_levels has "
                            f"{len(lv)} level(s)")


# ---------------------------------------------------------------- families
def strip_fieldsplit(key: str) -> str:
    """PETSc option name without its fieldsplit_<name>_ prefixes (sub-solvers of a split, any depth)."""
    return key[FIELDSPLIT_PREFIX.match(key).end():]


def krylov_family(d: dict) -> str | None:
    s = d["solver"].lower()
    if d["lib"] == "muelu":
        if "bicgstab" in s or "tfqmr" in s:
            return "bicgstab"
        if "gmres" in s or "gcrodr" in s:
            return "gmres"
        if "cg" in s or "minres" in s:
            return "cg"
        return None
    return next((fam for fam, per_lib in KRYLOV_FAMILIES.items() if s in per_lib[d["lib"]]), None)


def amg_family(d: dict) -> str:
    """'classical' (C/F selection) or 'aggregation'. Block decks: 'classical' if any block uses classical AMG."""
    if d["lib"] != "petsc":
        return "classical" if d["lib"] == "hypre" else "aggregation"
    for k, v in d["precond_params"].items():
        base, v = strip_fieldsplit(k), str(v).lower()
        if (base == "pc_type" and v == "hypre") or (base == "pc_gamg_type" and v == "classical"):
            return "classical"
    return "aggregation"


# ---------------------------------------------------------------- per-library translation
def _scalar(v) -> str:
    """hypre value: bool -> 1/0, list -> comma-separated (array setters), else str."""
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, (list, tuple)):
        return ",".join(_scalar(x) for x in v)
    s = str(v)
    if any(c.isspace() for c in s):
        raise DeckError(f"hypre value {v!r} contains spaces")
    return s


def to_hypre(d: dict, tol: float) -> str:
    """'section key value' lines, parsed by the hypre driver's setter table; with a split, one
    'block_param <name> key value' line per BoomerAMG parameter of each block; 'precond <name>' and, for MGR,
    'mgr_level <i> <block,...>' lines."""
    sp = {"Tol": tol, **d["solver_params"]}
    lines = [f"solver {d['solver']}", f"precond {d.get('precond', 'boomeramg')}"]
    for i, kept in enumerate(d.get("mgr_levels") or []):  # MGR: blocks kept as C-points at each level
        lines.append(f"mgr_level {i} {','.join(kept)}")
    lines += [f"solver_param {k} {_scalar(v)}" for k, v in sp.items()]
    lines += [f"precond_param {k} {_scalar(v)}" for k, v in d["precond_params"].items()]
    for name, b in (d.get("blocks") or {}).items():
        lines += [f"block_param {name} {k} {_scalar(v)}" for k, v in ((b or {}).get("precond_params") or {}).items()]
    lines += [f"backend_param {k} {_scalar(v)}" for k, v in d["backend_params"].items()]
    return "\n".join(lines) + "\n"


def _xml(name: str, v, indent: str = "") -> str:
    if isinstance(v, dict):
        body = "".join(_xml(k, x, indent + "  ") for k, x in v.items())
        return f'{indent}<ParameterList name={quoteattr(name)}>\n{body}{indent}</ParameterList>\n'
    if isinstance(v, bool):
        t, s = "bool", "true" if v else "false"
    elif isinstance(v, int):
        t, s = "int", str(v)
    elif isinstance(v, float):
        t, s = "double", repr(v)
    else:
        t, s = "string", str(v)
    return f'{indent}<Parameter name={quoteattr(name)} type="{t}" value={quoteattr(s)}/>\n'


def muelu_prec_side(d: dict) -> str:
    """MueLu is a LEFT preconditioner for CG-family solvers (Belos CG needs it), RIGHT for the others, so
    that GMRES / BiCGStab monitor the unpreconditioned residual."""
    return "left" if krylov_family(d) == "cg" else "right"


def petsc_options(d: dict, tol: float | None = None) -> dict:
    """The PETSc options a deck sets, defaults of the tools included (pc_type gamg, mat_type aijkokkos,
    ksp_rtol = the campaign tolerance): exactly what the driver receives and what the GPU check sees."""
    opts = {"ksp_type": d["solver"], "pc_type": "gamg", "mat_type": "aijkokkos"}
    if tol is not None:
        opts["ksp_rtol"] = tol
    for s in SECTIONS:
        opts.update(d[s])
    return opts


def to_petsc(d: dict, tol: float) -> str:
    """PETSc options string for PetscOptionsInsertString."""
    parts = []
    for k, v in petsc_options(d, tol).items():
        if v is None or v is True:
            parts.append(f"-{k}")
        elif v is False:
            parts.append(f"-{k} 0")
        else:
            parts.append(f"-{k} {v}")
    return " ".join(parts)


def translate(d: dict, tol: float, out_dir: Path) -> dict:
    """Write the native inputs for the driver into out_dir; return the request fields."""
    out_dir.mkdir(parents=True, exist_ok=True)
    lib, req = d["lib"], {"lib": d["lib"]}
    if lib == "hypre":
        (out_dir / "hypre.cfg").write_text(to_hypre(d, tol))
        req["config"] = str(out_dir / "hypre.cfg")
    elif lib == "muelu":
        belos = {"Convergence Tolerance": float(tol), **d["solver_params"]}
        (out_dir / "belos.xml").write_text(_xml("Belos", belos))
        (out_dir / "muelu.xml").write_text(_xml("MueLu", d["precond_params"]))
        req.update(solver=d["solver"], prec_side=muelu_prec_side(d), belos_xml=str(out_dir / "belos.xml"),
                   muelu_xml=str(out_dir / "muelu.xml"))
    else:
        (out_dir / "petsc.opts").write_text(to_petsc(d, tol))  # no trailing newline (PETSc splits on spaces)
        req["config"] = str(out_dir / "petsc.opts")
        if d.get("nullspace"):
            req["nullspace"] = d["nullspace"]
    if d.get("split"):  # one 'split <name> <start> <end>' line per block, in row order
        (out_dir / "split.txt").write_text("".join(f"split {n} {a} {b}\n" for n, (a, b) in d["split"].items()))
        req["split"] = str(out_dir / "split.txt")
    return req
