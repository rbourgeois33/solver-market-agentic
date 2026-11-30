"""GPU-only rule: classify a deck's option values as gpu / host_only / unknown (sma/gpu_support.yaml),
plus the "do not try" list (status ruled_out, refused without justification) and host setup options
(refused when k > 0), and invalid combinations the library rejects at setup (status invalid).

`sma-tools run` refuses a deck with a host_only, ruled_out or invalid finding (not charged to the budget). The coarsest-
level solve is exempt (it may run on the host). Rules apply to EFFECTIVE values, so library defaults
that run on the host (e.g. MueLu's default Symmetric Gauss-Seidel smoother) are caught too.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import yaml


@lru_cache
def rules() -> dict:
    return yaml.safe_load((Path(__file__).with_name("gpu_support.yaml")).read_text())


def _f(key, value, status, source, note=""):
    return {"key": key, "value": value, "status": status, "source": source, "note": note}


def _value_rule(key, value, r) -> dict:
    v = value if not isinstance(value, str) else value.strip()
    if v in r.get("gpu", []):
        st = "gpu"
    elif v in r.get("host_only", []):
        st = "host_only"
    else:
        st = r.get("otherwise", "unknown")
    return _f(key, value, st, r.get("source", ""), r.get("note", ""))


# ------------------------------------------------------------------ hypre
def _hypre(deck: dict) -> list[dict]:
    R = rules()["hypre"]
    out = []
    for where, pp in _hypre_precond_lists(deck):
        for key, value in pp.items():
            if key in R["exempt"]:
                out.append(_f(where + key, value, "exempt", "coarsest level: host or GPU allowed"))
                continue
            r = R["rules"].get(key.split(":")[0])
            if r:
                out.append(_value_rule(where + key, value, r))
    return out


def _hypre_precond_lists(deck: dict):
    """(location prefix, BoomerAMG params): the whole-matrix preconditioner, or one per block."""
    if deck.get("blocks"):
        for name, b in deck["blocks"].items():
            yield f"blocks / {name} / ", (b or {}).get("precond_params", {}) or {}
    else:
        yield "", deck.get("precond_params", {})


# ------------------------------------------------------------------ petsc
_FIELDSPLIT = re.compile(r"^(?:fieldsplit_[A-Za-z0-9]+_)*")   # split names: letters and digits only


def _petsc(deck: dict) -> list[dict]:
    R = rules()["petsc"]
    opts = {**deck.get("solver_params", {}), **deck.get("precond_params", {}), **deck.get("backend_params", {})}
    opts.setdefault("ksp_type", deck.get("solver"))
    out = []
    H = R["pchypre"]
    for key, value in opts.items():
        split_prefix = _FIELDSPLIT.match(key).group(0)
        rest = key[len(split_prefix):]
        if rest.startswith(R["exempt_prefix"]) or rest in H["exempt"]:
            out.append(_f(key, value, "exempt", "coarsest level: host or GPU allowed"))
            continue
        if rest in H["options"]:  # BoomerAMG through PETSc: name -> hypre value -> hypre rule
            o = H["options"][rest]
            names = o.get("names")
            try:
                hv = names.index(str(value)) if names else int(value)
            except ValueError:
                out.append(_f(key, value, "unknown", H["source"], "not a PETSc name for this option"))
                continue
            f = _value_rule(key, hv, rules()["hypre"]["rules"][o["hypre"]])
            f.update(value=value, note=f"hypre {o['hypre']} {hv}", source=f["source"] + "; " + H["source"])
            if hv in rules().get("do_not_try", {}).get("hypre", {}).get(o["hypre"], []):
                f.update(status="ruled_out", source="", note=DO_NOT_TRY)
            out.append(f)
            continue
        m = re.match(r"^((?:mg_levels_(?:\d+_)?)?)(mat_type|vec_type|pc_type|ksp_type)$", rest)
        if not m:
            continue
        prefix, base = m.groups()
        prefix = split_prefix + prefix
        r = R["rules"][base]
        if base == "pc_type" and value in r.get("factor", []):
            solver = opts.get(f"{prefix}pc_factor_mat_solver_type")
            st = "gpu" if solver in R["factor_gpu_solvers"] else "host_only"
            out.append(_f(key, value, st, r["source"],
                          f"factorization on the GPU needs {prefix}pc_factor_mat_solver_type "
                          f"{' or '.join(R['factor_gpu_solvers'])} (given: {solver})"))
        else:
            out.append(_value_rule(key, value, r))
    pf = R["prolongator_filter_crash"]
    mat_type = str(opts.get("mat_type", pf["driver_default_mat_type"]))
    for key, value in opts.items():
        if key[len(_FIELDSPLIT.match(key).group(0)):] != "pc_gamg_prolongator_filter":
            continue
        try:
            on = float(value) > 0
        except (TypeError, ValueError):
            on = False
        if on and mat_type in pf["mat_types"]:
            out.append(_f(key, value, "invalid", pf["source"],
                          f"crashes with mat_type {mat_type} (PETSc bug); it runs with mat_type aijcusparse"))
    return out


# ------------------------------------------------------------------ muelu
def _smoother_defs(pl: dict, where: str):
    """(location, type, params) for every smoother defined in a MueLu parameter list level."""
    found = False
    for side in ("", "pre ", "post "):
        t = pl.get(f"smoother: {side}type")
        if t is not None:
            found = True
            yield f"{where}smoother: {side}type", t, pl.get(f"smoother: {side}params", {}) or \
                pl.get("smoother: params", {})
    if not found and not where.rstrip(" /").split(" / ")[-1].startswith("level "):
        yield f"{where}smoother: type (default)", rules()["muelu"]["smoother_type_default"], pl.get("smoother: params", {})


def _muelu(deck: dict) -> list[dict]:
    """MueLu ParameterList, or with a split the Teko inverse library: each entry of
    "Inverse Factory Library" with Type MueLu is checked like a MueLu list."""
    pl = deck.get("precond_params", {})
    if not deck.get("split"):
        return _muelu_list(pl, "")
    out = []
    for name, sub in (pl.get("Inverse Factory Library") or {}).items():
        if isinstance(sub, dict) and str(sub.get("Type", "")).lower() == "muelu":
            out += _muelu_list({k: v for k, v in sub.items() if k != "Type"}, f"Inverse Factory Library / {name} / ")
    return out


def _muelu_list(pl: dict, where0: str) -> list[dict]:
    R = rules()["muelu"]
    levels = [(where0, pl)] + [(f"{where0}{k} / ", v) for k, v in pl.items()
                               if k.startswith("level ") and isinstance(v, dict)]
    out = []
    for where, lv in levels:
        for loc, stype, params in _smoother_defs(lv, where):
            st = R["smoother_types"].get(str(stype).upper())
            if st is None:
                out.append(_f(loc, stype, "unknown", "no rule for this smoother type"))
            elif st["status"] != "depends":
                out.append(_f(loc, stype, st["status"], st["source"]))
            elif st["depends_on"] == "relaxation: type":
                rt = params.get("relaxation: type")
                src = R["relaxation_types_source"]
                if rt is None:
                    rt, src = R["relaxation_type_default"], R["relaxation_type_default_source"] + "; " + src
                out.append(_f(f"{loc} / relaxation: type", rt, R["relaxation_types"].get(rt, "unknown"), src))
            else:  # RILUK
                ft = params.get("fact: type", R["fact_type_default"])
                out.append(_f(f"{loc} / fact: type", ft, R["fact_types"].get(ft, "unknown"), R["fact_types_source"]))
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
            out.append(_f(where0 + k, v, "exempt", "coarsest level: host or GPU allowed"))
    return out


def _walk(d: dict, path: str = ""):
    """(location, key, value) for every leaf of a nested parameter dict."""
    for k, v in d.items():
        if isinstance(v, dict):
            yield from _walk(v, f"{path}{k} / ")
        else:
            yield f"{path}{k}", k, v


def _extra(deck: dict, setup_measured: bool) -> list[dict]:
    """Do-not-try values, and host setup options (refused when the setup is measured, k > 0; allowed when
    k = 0). Setup rules with a "default" also check the library default when the deck does not set the key."""
    R, lib, out = rules(), deck["lib"], []
    params = {**deck.get("precond_params", {}), **deck.get("solver_params", {})}
    if deck.get("blocks"):
        params["blocks"] = {n: (b or {}).get("precond_params", {}) or {} for n, b in deck["blocks"].items()}
    for loc, k, v in _walk(params):
        if lib == "petsc":
            k = k[len(_FIELDSPLIT.match(k).group(0)):]
        r = R.get("do_not_try", {}).get(lib, {}).get(k)
        if r and v in r:
            out.append(_f(loc, v, "ruled_out", "", DO_NOT_TRY))
        r = R.get("setup_rules", {}).get(lib, {}).get(k)
        if r and v in r.get("host_only", []):
            out.append(_host_setup(loc, v, r, setup_measured))
    pl = deck.get("precond_params", {})
    lists = [("", pl)]
    if lib == "muelu" and deck.get("split"):  # one MueLu list per Teko inverse of Type MueLu
        lists = [(f"Inverse Factory Library / {n} / ", x) for n, x in (pl.get("Inverse Factory Library") or {}).items()
                 if isinstance(x, dict) and str(x.get("Type", "")).lower() == "muelu"]
    for where, lp in lists:
        for k, r in R.get("setup_rules", {}).get(lib, {}).items():
            if "default" in r and k not in lp and r["default"] in r.get("host_only", []):
                out.append(_host_setup(f"{where}{k} (default)", r["default"], r, setup_measured))
    return out


def _host_setup(loc, v, r, setup_measured: bool) -> dict:
    if setup_measured:
        return _f(loc, v, "host_only", r["source"], "setup on the host: refused, the setup is measured (k > 0); "
                                                    "choose a GPU value")
    return _f(loc, v, "host_setup_unmeasured", r["source"], "setup on the host: allowed, the setup is not "
                                                            "measured (k = 0)")


REFUSED = ("host_only", "ruled_out", "invalid")
DO_NOT_TRY = "on the do-not-try list"


def classify(deck: dict, setup_measured: bool = False) -> list[dict]:
    base = {"hypre": _hypre, "petsc": _petsc, "muelu": _muelu}[deck["lib"]](deck)
    # smoother values already classified: mark ruled-out ones
    ro = rules().get("do_not_try", {}).get(deck["lib"], {})
    for f in base:
        key = f["key"].split(" / ")[-1].split(":")[0] if deck["lib"] == "hypre" else f["key"].split(" / ")[-1]
        if key in ro and f["value"] in ro[key]:
            f.update(status="ruled_out", source="", note=DO_NOT_TRY)
    out = list(base)
    for e in _extra(deck, setup_measured):
        same = [b for b in base if (b["key"] == e["key"] or e["key"].endswith(b["key"].split(" / ")[-1]))
                and str(b["value"]) == str(e["value"])]
        if not same:
            out.append(e)
        elif e["status"].startswith("host") and all(b["status"] not in REFUSED for b in same):
            for b in same:  # a value the GPU rule allows can still be a host setup step (e.g. pc_type fieldsplit)
                b.update(status=e["status"], source=e["source"], note=e["note"])
    return out


def refused(deck: dict, setup_measured: bool = False) -> list[dict]:
    return [f for f in classify(deck, setup_measured) if f["status"] in REFUSED]


def host_only(deck: dict) -> list[dict]:  # kept for callers that only need the GPU rule
    return [f for f in classify(deck) if f["status"] == "host_only"]


_SMOOTHER_KEYS = ("smoother: type", "smoother: pre type", "smoother: post type")


def value_status(lib: str, key: str, value) -> str | None:
    """GPU status of one value of one key, for the catalogue view: gpu | depends | host_only | do_not_try |
    host_setup (allowed only when k = 0) | exempt (coarsest level) | unknown; None when no rule covers the key
    (no tag shown). lib: hypre | muelu (MueLu and Ifpack2 keys) | petsc."""
    R = rules()
    if value in R.get("do_not_try", {}).get(lib, {}).get(key, []):
        return "do_not_try"
    sr = R.get("setup_rules", {}).get(lib, {}).get(key)
    if sr is not None:
        return "host_setup" if value in sr.get("host_only", []) else "gpu" if value in sr.get("gpu", []) else "unknown"
    if lib != "muelu":
        return None
    M = R["muelu"]
    if key.startswith(M["exempt_prefix"]):
        return "exempt"
    if key in _SMOOTHER_KEYS:
        st = M["smoother_types"].get(str(value).upper())
        return st["status"] if st else "unknown"
    if key == "relaxation: type":
        return M["relaxation_types"].get(value, "unknown")
    if key == "fact: type":
        return M["fact_types"].get(value, "unknown")
    return None


def show(lib: str) -> str:
    """Human-readable rules for one library (sma-tools params LIB --gpu): GPU support of values,
    host setup options (allowed when k = 0, refused when k > 0), the do-not-try list."""
    R = rules()
    d = {lib: R[lib]}
    if lib in R.get("setup_rules", {}):
        d["setup_on_host (allowed when k = 0, refused when k > 0)"] = R["setup_rules"][lib]
    if lib in R.get("do_not_try", {}):
        d["do_not_try (refused)"] = R["do_not_try"][lib]
    return yaml.safe_dump(d, sort_keys=False, width=110, allow_unicode=True)
