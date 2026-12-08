"""sma derive: a deck from another one, key by key (YAML-aware: no sed), validated, optionally a sweep."""
from __future__ import annotations

import copy
import itertools
import json
import re
from pathlib import Path

import yaml

from . import deck as deckmod

TOP_SCALARS = ("lib", "solver", "comment", "nullspace")
PATH_ROOTS = (*deckmod.SECTIONS, "split", "blocks")


# ------------------------------------------------------------------ values and key paths
_NUM = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$")


def parse_value(v: str):
    """A --set value: YAML scalar/flow syntax (1, 0.25, true, "a b", [1, 2], {k: v}); an empty value is a
    PETSc flag (written `key:` / null). Numbers like 1e-5 that YAML 1.1 reads as strings become floats."""
    if v == "":
        return None
    x = yaml.safe_load(v)
    if isinstance(x, str) and _NUM.match(x):
        return float(x) if any(c in x for c in ".eE") else int(x)
    return x


def _occurrences(d, key: str, path=()) -> list[tuple]:
    """Paths (tuples of keys) of every occurrence of `key` in the nested deck mapping."""
    out = []
    if isinstance(d, dict):
        for k, v in d.items():
            if k == key:
                out.append((*path, k))
            if isinstance(v, dict):
                out += _occurrences(v, key, (*path, k))
    return out


def _catalog(lib: str) -> dict | None:
    try:
        from .catalog import params_dir
        p = params_dir() / f"{lib}.json"
        return json.loads(p.read_text()) if p.exists() else None
    except (Exception, SystemExit):  # no SMA_WORK / catalogue: the caller asks for SECTION.KEY
        return None


def infer_section(d: dict, key: str) -> str:
    """Section of a key that is not in the deck yet: PETSc by prefix, hypre / MueLu from the catalogue."""
    lib = d["lib"]
    if lib == "petsc":
        base = deckmod.strip_fieldsplit(key)
        if base.startswith("ksp_"):
            return "solver_params"
        if base in ("mat_type", "vec_type") or base.startswith(("mat_", "vec_")):
            return "backend_params"
        return "precond_params"
    cat = _catalog(lib)
    if cat is None:
        raise deckmod.DeckError(f"{key!r}: no {lib} catalogue to place a new key; write SECTION.{key}=VALUE")
    name = key.split(":")[0] if lib == "hypre" else key  # hypre indexed keys "Name:k"
    found = set()
    if lib == "hypre":
        for e in cat["params"]:
            if e["name"] == name:
                if e["solver"] == "amg" and d.get("precond", "boomeramg") == "boomeramg":
                    found.add("precond_params")
                elif e["solver"] in ("mgr", "fsai") and e["solver"] == d.get("precond"):
                    found.add("precond_params")
                elif e["solver"] == "backend":
                    found.add("backend_params")
                elif e["solver"] == d["solver"]:
                    found.add("solver_params")
    else:  # muelu: MueLu / Ifpack2 parameters go to precond_params, Belos ones to solver_params
        if any(e["name"] == key for part in ("muelu", "ifpack2") for e in cat[part]):
            found.add("precond_params")
        belos = cat.get("belos") or {}
        if any(e["name"] == key for v in belos.values() if isinstance(v, list) for e in v):
            found.add("solver_params")
    if len(found) == 1:
        return found.pop()
    if not found:
        raise deckmod.DeckError(f"{key!r} is not a {lib} parameter in the catalogue (sma params {lib} --grep); "
                                f"to force it, write SECTION.{key}=VALUE (a nested key: PARENT.KEY, e.g. "
                                f"\"smoother: params.chebyshev: degree\", or the full SECTION.PARENT.KEY)")
    raise deckmod.DeckError(f"{key!r} exists in {sorted(found)}: write SECTION.{key}=VALUE")


def _ifpack2_only(d: dict, key: str) -> bool:
    """MueLu deck: `key` is an Ifpack2 (smoother) parameter and not a MueLu one."""
    if d.get("lib") != "muelu":
        return False
    cat = _catalog("muelu")
    if cat is None:
        return False
    return (any(e["name"] == key for e in cat["ifpack2"]) and not any(e["name"] == key for e in cat["muelu"]))


def new_place(d: dict, key: str) -> tuple:
    """Where a key that is not in the deck yet goes: its section (infer_section); an Ifpack2-only key of a
    MueLu deck goes under precond_params."smoother: params" (the sublist MueLu passes to Ifpack2)."""
    sec = infer_section(d, key)
    if sec == "precond_params" and _ifpack2_only(d, key):
        if "split" in d:
            raise deckmod.DeckError(f"{key!r} is an Ifpack2 parameter: in a split deck give its full path "
                                    f"(precond_params.<...>.{key}=VALUE)")
        return (sec, "smoother: params")
    return (sec,)


def resolve(d: dict, key: str, for_set: bool = True) -> tuple:
    """Path of `key` in deck d. A dotted key is a path: `a.b.c` with a = a section, split or blocks: that
    path; otherwise `a` is found where it is in the deck (once) or, for --set, placed as a new key would be,
    and b.c follows it (e.g. "smoother: params.chebyshev: degree"). Catalogue keys never contain '.'.
    A top-level scalar (lib, solver, comment, nullspace): itself. Else the one place the key already is
    (anywhere in the deck), or, for a new key (--set), its place (new_place)."""
    if key in TOP_SCALARS:
        return (key,)
    parts = key.split(".")
    if len(parts) > 1:
        if parts[0] in PATH_ROOTS:
            return tuple(parts)
        occ = _occurrences({k: v for k, v in d.items() if k not in TOP_SCALARS}, parts[0])
        if len(occ) > 1:
            raise deckmod.DeckError(f"{parts[0]!r} is in several places: {['.'.join(p) for p in occ]}: "
                                    f"give the full path (e.g. {'.'.join(occ[0])}.{'.'.join(parts[1:])})")
        if occ:
            return (*occ[0], *parts[1:])
        if not for_set:
            raise deckmod.DeckError(f"{parts[0]!r} is not in the deck")
        return (*new_place(d, parts[0]), *parts)
    occ = _occurrences({k: v for k, v in d.items() if k not in TOP_SCALARS}, key)
    if len(occ) == 1:
        return occ[0]
    if len(occ) > 1:
        raise deckmod.DeckError(f"{key!r} is in several places: {['.'.join(p) for p in occ]}: give the path")
    if not for_set:
        raise deckmod.DeckError(f"{key!r} is not in the deck")
    return (*new_place(d, key), key)


def _set(d: dict, path: tuple, value) -> None:
    cur = d
    for k in path[:-1]:
        if cur.get(k) is None:
            cur[k] = {}
        if not isinstance(cur[k], dict):
            raise deckmod.DeckError(f"{'.'.join(path)}: {k!r} is not a mapping")
        cur = cur[k]
    cur[path[-1]] = value


def _unset(d: dict, path: tuple) -> None:
    cur = d
    for k in path[:-1]:
        cur = cur.get(k) if isinstance(cur, dict) else None
        if cur is None:
            raise deckmod.DeckError(f"{'.'.join(path)} is not in the deck")
    if path[-1] not in cur:
        raise deckmod.DeckError(f"{'.'.join(path)} is not in the deck")
    del cur[path[-1]]


def apply(base: dict, sets: list[tuple[str, object]], unsets: list[str]) -> dict:
    d = copy.deepcopy(base)
    for k in unsets:
        _unset(d, resolve(d, k, for_set=False))
    for k, v in sets:
        _set(d, resolve(d, k), v)
    for s in deckmod.SECTIONS:  # validate() fills empty sections: drop them again for a tidy file
        if s in d and not d[s] and s != "precond_params":
            del d[s]
    return d


def flatten(d: dict, prefix: str = "") -> dict:
    """{'precond_params.pc_type': 'gamg', ...}: one entry per leaf (lists and scalars are leaves)."""
    out = {}
    for k, v in d.items():
        p = f"{prefix}{k}"
        if isinstance(v, dict) and v:
            out.update(flatten(v, p + "."))
        elif not (isinstance(v, dict) and not v):
            out[p] = v
    return out


def deck_diff(a: dict, b: dict) -> list[str]:
    fa, fb = flatten(a), flatten(b)
    out = []
    for k in list(fa) + [k for k in fb if k not in fa]:
        if k not in fb:
            out.append(f"- {k}: {fa[k]!r}")
        elif k not in fa:
            out.append(f"+ {k}: {fb[k]!r}")
        elif fa[k] != fb[k]:
            out.append(f"~ {k}: {fa[k]!r} -> {fb[k]!r}")
    return out


def dump(d: dict) -> str:
    return yaml.safe_dump(d, sort_keys=False, default_flow_style=False, width=120, allow_unicode=True)


# ------------------------------------------------------------------ derive
def _safe(v) -> str:
    return re.sub(r"[^A-Za-z0-9._+-]+", "-", str(v)).strip("-") or "x"


def derive(base: str, out: str | None, sets: list[str], unsets: list[str], sweeps: list[list[str]],
           comment: str | None, decks_dir: Path | None, force: bool = False) -> str:
    """Write one deck (or one per sweep combination) derived from `base`. decks_dir: when given (a campaign),
    every output must be inside it. Returns the report printed to the user."""
    raw = yaml.safe_load(Path(base).read_text())
    deckmod.validate(copy.deepcopy(raw))  # the base must be a valid deck
    pairs = []
    for s in sets:
        if "=" not in s:
            raise deckmod.DeckError(f"--set {s!r}: expected KEY=VALUE")
        k, v = s.split("=", 1)
        pairs.append((k.strip(), parse_value(v.strip())))
    if comment is not None:
        pairs.append(("comment", comment))
    combos = [[]]
    if sweeps:
        axes = [[(sw[0], parse_value(v)) for v in sw[1:]] for sw in sweeps]
        if any(len(sw) < 2 for sw in sweeps):
            raise deckmod.DeckError("--sweep KEY VALUE [VALUE ...]")
        combos = [list(c) for c in itertools.product(*axes)]
    elif not out:
        raise deckmod.DeckError("give the output deck (or --sweep)")
    stem = Path(base).stem
    pattern = out or "{stem}_" + "_".join("{k%d}{v%d}" % (i, i) for i in range(len(sweeps))) + ".yaml"
    report = []
    written = []
    for i, combo in enumerate(combos):
        fmt = {"stem": stem, "i": i, **{f"k{j}": _safe(k.split(".")[-1]) for j, (k, _) in enumerate(combo)},
               **{f"v{j}": _safe(v) for j, (_, v) in enumerate(combo)}}
        if combo:
            fmt.update(k=fmt["k0"], v=fmt["v0"])
        name = pattern.format(**fmt)
        if len(combos) > 1 and name == pattern:
            raise deckmod.DeckError("with --sweep the output name must contain {v} (or {v0}, {v1}, ...)")
        path = Path(name) if Path(name).is_absolute() or "/" in name else Path(base).parent / name
        if path.suffix not in (".yaml", ".yml"):
            path = path.with_suffix(path.suffix + ".yaml")
        if decks_dir is not None:
            try:
                path.resolve().relative_to(decks_dir.resolve())
            except ValueError:
                raise deckmod.DeckError(f"{path}: decks are written in {decks_dir} only") from None
        if path.exists() and not force and path.resolve() not in written:
            raise deckmod.DeckError(f"{path} exists (--force to overwrite)")
        d = apply(raw, pairs + combo, unsets)
        deckmod.validate(copy.deepcopy(d))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(dump(d))
        written.append(path.resolve())
        report.append(f"{path}: " + ("; ".join(deck_diff(raw, d)) or "(same as the base)"))
        report += _gpu_notes(d)
    return "\n".join(report)


def _gpu_notes(d: dict) -> list[str]:
    try:
        from .gpu import classify, is_refused
        out = []
        for f in classify(copy.deepcopy(d), setup_measured=False):
            if is_refused(f, False):
                out.append(f"  REFUSED by sma run: {f.get('key')}={f.get('value')} ({f.get('status')}"
                           + (f": {f['note']}" if f.get("note") else "") + ")")
        return out
    except (Exception, SystemExit) as e:  # the GPU check is advisory here: sma run checks again
        return [f"  (gpu check skipped: {e})"]
