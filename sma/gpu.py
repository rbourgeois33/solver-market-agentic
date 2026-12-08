"""GPU-only rule: classify the option values of a deck with sma/gpu_support.yaml.

Statuses (one vocabulary, also used by the catalogue view):
  gpu         runs on the device                     host_only   runs on the host: refused
  host_setup  setup step on the host: allowed when the setup is not measured (k = 0), refused when k > 0
  do_not_try  on the do-not-try list: refused        invalid     the library rejects or crashes: refused
  exempt      coarsest level (host or GPU allowed)   unknown     no rule: allowed, without a guarantee
  depends     (catalogue only) decided by a sub-parameter

Rules apply to EFFECTIVE values: the defaults of the libraries and of the tools are checked too (e.g.
MueLu's default Symmetric Gauss-Seidel smoother, PETSc's mat_type aijkokkos set by the tools).
`sma run` refuses a deck with a refused finding before running it (not charged).
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import yaml

from . import GPU_BACKENDS, gpu_backend
from .deck import petsc_options, strip_fieldsplit

COARSE = "coarsest level: host or GPU allowed"
RANK = {None: -1, "gpu": 0, "unknown": 0, "exempt": 0, "host_setup": 1, "host_only": 2, "do_not_try": 3, "invalid": 4}


@lru_cache
def rules() -> dict:
    """gpu_support.yaml, with each backend-keyed list ({cuda: [...], hip: [...]}) replaced by the list of
    $SMA_GPU_BACKEND."""
    return _for_backend(yaml.safe_load((Path(__file__).with_name("gpu_support.yaml")).read_text()), gpu_backend())


def _for_backend(node, backend: str):
    if isinstance(node, dict):
        if node and set(node) <= set(GPU_BACKENDS):
            return node.get(backend, [])
        return {k: _for_backend(v, backend) for k, v in node.items()}
    if isinstance(node, list):
        return [_for_backend(v, backend) for v in node]
    return node


def _f(key, value, status, source="", note="", rule=None):
    """One finding; status None = no GPU rule (kept for the lists). rule = (lib, parameter name), the key
    of the do-not-try and host-setup lists."""
    return {"key": key, "value": value, "status": status, "source": source, "note": note, "rule": rule}


def _value_status(v, r) -> str:
    v = v.strip() if isinstance(v, str) else v
    for st in ("gpu", "host_only", "host_setup", "invalid"):
        if v in r.get(st, []):
            return st
    return r.get("otherwise", "unknown")


def _value_rule(key, value, r, rule) -> dict:
    """A list value (hypre MGR per-level arrays) gets the strictest status of its entries."""
    vals = value if isinstance(value, (list, tuple)) else [value]
    st = max((_value_status(v, r) for v in vals), key=lambda x: RANK[x]) if vals else "unknown"
    return _f(key, value, st, r.get("source", ""), r.get("note", ""), rule)


def _leaves(d: dict, path: str = ""):
    """(location, key, value) for every leaf of a nested parameter dict."""
    for k, v in d.items():
        if isinstance(v, dict):
            yield from _leaves(v, f"{path}{k} / ")
        else:
            yield f"{path}{k}", k, v


# ------------------------------------------------------------------ hypre
def _hypre(deck: dict) -> list[dict]:
    """BoomerAMG keys (top level, or each block's BoomerAMG) use `rules`; MGR / FSAI top-level keys use
    `mgr_rules` / `fsai_rules` (MGR has keys named like BoomerAMG ones, with other meanings)."""
    R = rules()["hypre"]
    out = []
    pc = deck.get("precond", "boomeramg")
    if pc in ("mgr", "fsai"):
        table = R[f"{pc}_rules"]
        for key, value in deck["precond_params"].items():
            name = key.split(":")[0]
            if name in table:
                out.append(_value_rule(f"{pc} / {key}", value, table[name], None))
            else:
                out.append(_f(f"{pc} / {key}", value, None))
        for name, r in table.items():  # library defaults that matter (e.g. FSAI AlgoType on the device)
            if "default" in r and name not in deck["precond_params"]:
                out.append(_value_rule(f"{pc} / {name} (default)", r["default"], r, None))
    lists = [(f"blocks / {n} / ", (b or {}).get("precond_params") or {}) for n, b in deck["blocks"].items()] \
        if deck.get("blocks") else [] if pc != "boomeramg" else [("", deck["precond_params"])]
    for where, pp in lists:
        for key, value in pp.items():
            name = key.split(":")[0]  # "Name:k" setters: the rule of Name
            if key in R["exempt"]:
                out.append(_f(where + key, value, "exempt", COARSE, rule=("hypre", name)))
            elif name in R["rules"]:
                out.append(_value_rule(where + key, value, R["rules"][name], ("hypre", name)))
            else:
                out.append(_f(where + key, value, None, rule=("hypre", name)))
    return out


# ------------------------------------------------------------------ petsc
def _petsc(deck: dict) -> list[dict]:
    R = rules()["petsc"]
    H = R["pchypre"]
    opts = petsc_options(deck)
    out = []
    for key, value in opts.items():
        rest = strip_fieldsplit(key)
        if rest.startswith(R["exempt_prefix"]) or rest in H["exempt"]:
            out.append(_f(key, value, "exempt", COARSE, rule=("petsc", rest)))
        elif rest in H["options"]:  # BoomerAMG through PETSc: PETSc name -> hypre value -> hypre rule
            o = H["options"][rest]
            if str(value) not in o["names"]:
                out.append(_f(key, value, "unknown", H["source"], "not a PETSc name for this option"))
                continue
            hv = o["names"].index(str(value))
            f = _value_rule(key, hv, rules()["hypre"]["rules"][o["hypre"]], ("hypre", o["hypre"]))
            f.update(value=value, note=f"hypre {o['hypre']} {hv}", source=f["source"] + "; " + H["source"])
            out.append(f)
        elif m := re.match(r"^((?:mg_levels_(?:\d+_)?)?)(mat_type|vec_type|pc_type|ksp_type)$", rest):
            prefix, base = key[:len(key) - len(rest)] + m.group(1), m.group(2)
            r = R["rules"][base]
            if base == "pc_type" and value in r["factor"]:
                solver = opts.get(f"{prefix}pc_factor_mat_solver_type")
                out.append(_f(key, value, "gpu" if solver in R["factor_gpu_solvers"] else "host_only", r["source"],
                              f"factorization on the GPU needs {prefix}pc_factor_mat_solver_type "
                              f"{' or '.join(R['factor_gpu_solvers'])} (given: {solver})", ("petsc", rest)))
            else:
                out.append(_value_rule(key, value, r, ("petsc", rest)))
        else:
            out.append(_f(key, value, None, rule=("petsc", rest)))
    pf = R["prolongator_filter_crash"]
    for key, value in opts.items():
        if strip_fieldsplit(key) != "pc_gamg_prolongator_filter":
            continue
        try:
            on = float(value) > 0
        except (TypeError, ValueError):
            on = False
        if on and opts["mat_type"] in pf["mat_types"]:
            vendor = next(t for t in R["rules"]["mat_type"]["gpu"] if "kokkos" not in t)
            out.append(_f(key, value, "invalid", pf["source"],
                          f"crashes with mat_type {opts['mat_type']} (PETSc bug); use the vendor matrix type ({vendor})"))
    return out


# ------------------------------------------------------------------ muelu
def _muelu(deck: dict) -> list[dict]:
    """The MueLu ParameterList, or with a split each Teko inverse of Type MueLu (checked like a MueLu
    list); every parameter of the deck is also listed for the do-not-try / host-setup lists."""
    pl = deck["precond_params"]
    lists = [("", pl)]
    if deck.get("split"):
        lists = [(f"Inverse Factory Library / {n} / ", {k: v for k, v in x.items() if k != "Type"})
                 for n, x in (pl.get("Inverse Factory Library") or {}).items()
                 if isinstance(x, dict) and str(x.get("Type", "")).lower() == "muelu"]
    out = [f for where, x in lists for f in _muelu_list(x, where)]
    out += [_f(loc, v, None, rule=("muelu", k)) for loc, k, v in _leaves(deck["solver_params"])]
    return out + [_f(loc, v, None, rule=("muelu", k)) for loc, k, v in _leaves(pl)]


def _smoother_defs(pl: dict, where: str, top: bool):
    """(type location, type, params location, params) of every smoother defined at one level; the
    library default at the top level when none is."""
    found = False
    for side in ("", "pre ", "post "):
        t = pl.get(f"smoother: {side}type")
        if t is not None:
            found = True
            pkey = f"smoother: {side}params" if f"smoother: {side}params" in pl else "smoother: params"
            yield f"{where}smoother: {side}type", t, f"{where}{pkey}", pl.get(pkey) or {}
    if not found and top:
        yield (f"{where}smoother: type (default)", rules()["muelu"]["smoother_type_default"],
               f"{where}smoother: params", pl.get("smoother: params") or {})


def _muelu_list(pl: dict, where0: str) -> list[dict]:
    R = rules()["muelu"]
    out = []
    levels = [(where0, pl, True)] + [(f"{where0}{k} / ", v, False) for k, v in pl.items()
                                     if k.startswith("level ") and isinstance(v, dict)]
    for where, lv, top in levels:
        for tloc, stype, ploc, params in _smoother_defs(lv, where, top):
            st = R["smoother_types"].get(str(stype).upper())
            if st is None:
                out.append(_f(tloc, stype, "unknown", "no rule for this smoother type", rule=("muelu", "smoother: type")))
            elif st["status"] != "depends":
                out.append(_f(tloc, stype, st["status"], st["source"], rule=("muelu", "smoother: type")))
            else:  # RELAXATION -> "relaxation: type", RILUK -> "fact: type"
                key = st["depends_on"]
                table = R["sub_types"][key]
                value, loc = params.get(key), f"{ploc} / {key}"
                if value is None:
                    value, loc = table["default"], f"{tloc} / {key} (default)"
                out.append(_f(loc, value, table["values"].get(value, "unknown"), table["source"], rule=("muelu", key)))
    m = R["mis2_needs_symmetrized_graph"]
    col = pl.get("aggregation: coloring algorithm")
    sym = pl.get("aggregation: symmetrize graph after dropping", "no symmetrization")
    if col in m["coloring"] and (sym == "no symmetrization" or (
            sym == "weak wins" and pl.get("aggregation: dropping may create Dirichlet", True) is False)):
        out.append(_f(where0 + "aggregation: coloring algorithm", col, "invalid", m["source"],
                      "MueLu rejects MIS2 on an unsymmetrized graph: set \"aggregation: symmetrize graph after "
                      "dropping\" to \"strong wins\" (or \"weak wins\" with \"aggregation: dropping may create "
                      "Dirichlet\" true)"))
    for k, v in pl.items():
        if k.startswith(R["exempt_prefix"]):
            out.append(_f(where0 + k, v, "exempt", COARSE))
    for k, r in rules()["setup_rules"]["muelu"].items():  # library defaults of the host-setup keys
        if "default" in r and k not in pl:
            out.append(_f(f"{where0}{k} (default)", r["default"], None, rule=("muelu", k)))
    return out


# ------------------------------------------------------------------ all libraries
def _lists(rule, value, setup_measured: bool):
    """(status, source, note) from the do-not-try list or the host setup rules, or None."""
    if rule is None:
        return None
    lib, name = rule
    if value in rules()["do_not_try"].get(lib, {}).get(name, []):
        return "do_not_try", "", "on the do-not-try list"
    r = rules()["setup_rules"].get(lib, {}).get(name)
    if r and value in r.get("host_only", []):
        return "host_setup", r["source"], ("setup on the host: refused, the setup is measured (k > 0); choose a "
                                           "GPU value" if setup_measured else
                                           "setup on the host: allowed, the setup is not measured (k = 0)")
    return None


def classify(deck: dict, setup_measured: bool = False) -> list[dict]:
    """One finding per parameter location: GPU rules, then the do-not-try list and the host setup rules
    (the strictest status wins)."""
    found: dict[str, dict] = {}
    for f in {"hypre": _hypre, "petsc": _petsc, "muelu": _muelu}[deck["lib"]](deck):
        if f["key"] not in found or RANK[f["status"]] > RANK[found[f["key"]]["status"]]:
            found[f["key"]] = f
    out = []
    for f in found.values():
        hit = _lists(f["rule"], f["value"], setup_measured)
        if hit and RANK[hit[0]] > RANK[f["status"]]:
            f.update(status=hit[0], source=hit[1], note=hit[2])
        if f["status"] is not None:
            out.append({k: v for k, v in f.items() if k != "rule"})
    return out


def is_refused(f: dict, setup_measured: bool) -> bool:
    return f["status"] in ("host_only", "do_not_try", "invalid") or (f["status"] == "host_setup" and setup_measured)


def refused(deck: dict, setup_measured: bool = False) -> list[dict]:
    return [f for f in classify(deck, setup_measured) if is_refused(f, setup_measured)]


# ------------------------------------------------------------------ catalogue view
_SMOOTHER_KEYS = ("smoother: type", "smoother: pre type", "smoother: post type")


def value_status(lib: str, key: str, value) -> str | None:
    """GPU status of one value of one key, for the catalogue view (statuses above); None when no rule
    covers the key. lib: hypre | muelu (MueLu and Ifpack2 keys) | petsc."""
    hit = _lists((lib, key), value, False)
    if hit:
        return hit[0]
    sr = rules()["setup_rules"].get(lib, {}).get(key)
    if sr is not None:
        return "gpu" if value in sr.get("gpu", []) else "unknown"
    if lib != "muelu":
        return None
    M = rules()["muelu"]
    if key.startswith(M["exempt_prefix"]):
        return "exempt"
    if key in _SMOOTHER_KEYS:
        st = M["smoother_types"].get(str(value).upper())
        return st["status"] if st else "unknown"
    if key in M["sub_types"]:
        return M["sub_types"][key]["values"].get(value, "unknown")
    return None


def show(lib: str) -> str:
    """Human-readable rules for one library (sma params LIB --gpu)."""
    R = rules()
    d = {lib: R[lib]}
    if lib in R["setup_rules"]:
        d["host_setup (allowed when k = 0, refused when k > 0)"] = R["setup_rules"][lib]
    if lib in R["do_not_try"]:
        d["do_not_try (refused)"] = R["do_not_try"][lib]
    return yaml.safe_dump(d, sort_keys=False, width=110, allow_unicode=True)
