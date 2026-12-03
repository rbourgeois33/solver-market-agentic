"""Toolbox helpers for the agent (and people): deck variants, run listings, library-output digests.

  derive   a deck from another one, key by key (YAML-aware: no sed), validated, optionally a sweep
  runs     one line per run of the campaign (journal.jsonl)
  show     one run in detail (per-solve times, iterations, residual history, deck), or two runs compared
  log      digest of runs/<id>/lib.log (PETSc log_view / ksp_view / ksp_monitor, hypre, MueLu)
"""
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
                if e["solver"] == "amg":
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


# ------------------------------------------------------------------ runs / show
def _ms(x) -> str:
    return "-" if x is None else f"{1e3 * x:.2f}"


def _e(x) -> str:
    return "-" if x is None else f"{x:.1e}"


def find_run(journal: list[dict], ref: str) -> dict:
    """A run by id, id fragment (e.g. the time 092807 or the suffix 0472c1), deck file name (latest run of
    that deck, with or without .yaml) or `best`/`last`."""
    if not journal:
        raise SystemExit("no runs yet")
    if ref == "last":
        return journal[-1]
    if ref == "best":
        valid = [e for e in journal if e.get("valid") and e.get("cost") is not None]
        if not valid:
            raise SystemExit("no valid run yet")
        return min(valid, key=lambda e: e["cost"])
    for e in journal:
        if e["id"] == ref:
            return e
    by_deck = [e for e in journal if e.get("deck_file") in (ref, ref + ".yaml", ref + ".yml")
               or Path(e.get("deck_file", "")).stem == ref]
    if by_deck:
        return by_deck[-1]
    frag = [e for e in journal if ref in e["id"]]
    if len(frag) == 1:
        return frag[0]
    if len(frag) > 1:
        raise SystemExit(f"{ref!r} matches several runs: {[e['id'] for e in frag]}")
    raise SystemExit(f"no run {ref!r} (id, id fragment, deck name, best or last)")


def _reason(r: dict) -> str:
    if r.get("error"):
        return "ERROR: " + r["error"].splitlines()[0][:60]
    return str(r.get("converged_reason") or ("lib converged" if r.get("lib_converged") else "lib not converged"))


def runs_table(journal: list[dict], sort: str = "time", valid_only: bool = False, lib: str | None = None,
               grep: str | None = None, why_width: int = 70) -> str:
    rows = journal
    if valid_only:
        rows = [e for e in rows if e.get("valid")]
    if lib:
        rows = [e for e in rows if e.get("deck", {}).get("lib") == lib]
    if grep:
        rx = re.compile(grep, re.I)
        rows = [e for e in rows if rx.search(e.get("deck_file", "")) or rx.search(e.get("why", ""))
                or rx.search(json.dumps(e.get("deck", {})))]
    if sort == "cost":
        rows = sorted(rows, key=lambda e: (not e.get("valid"), e.get("cost") if e.get("cost") is not None else 1e99))
    head = (f"{'id':22} {'deck':14} {'lib':5} {'solver':8} {'ok':3} {'cost ms':>8} {'its':>4} {'relres':>7} {'opc':>5} "
            f"{'memGiB':>6}  reason / why")
    out = [head]
    for e in rows:
        r, dk = e.get("result") or {}, e.get("deck") or {}
        ok = "yes" if e.get("valid") else ("n/c" if not e.get("charged", True) else "no")
        opc = r.get("operator_complexity")
        line = (f"{e['id']:22} {e.get('deck_file', '')[:14]:14} {dk.get('lib', '')[:5]:5} {str(dk.get('solver', ''))[:8]:8} "
                f"{ok:3} {_ms(e.get('cost')):>8} {str(r.get('iterations', '-')):>4} {_e(r.get('true_relres')):>7} "
                f"{(f'{opc:.2f}' if isinstance(opc, (int, float)) and opc == opc else '-'):>5} {_gib(r):>6}  "
                f"{_reason(r)[:28]} | {e.get('why', '')[:why_width]}")
        out.append(line)
    out.append(f"({len(rows)} runs; n/c = not charged; sma show ID|DECK for details)")
    return "\n".join(out)


def _gib(r: dict) -> str:
    """Peak GPU memory of a run (all processes on its GPU, the matrix included) in GiB, '-' when unknown."""
    m = r.get("gpu_mem_peak_bytes")
    return f"{m / 2**30:.2f}" if m else "-"


def _hist_lines(h: list[float], per_line: int = 10) -> list[str]:
    return [f"  it {i:>3}: " + " ".join(f"{v:.1e}" for v in h[i:i + per_line]) for i in range(0, len(h), per_line)]


def show_run(cdir: Path, e: dict) -> str:
    r = e.get("result") or {}
    rf = cdir / "runs" / e["id"] / "result.json"
    if rf.exists():
        r = {**r, **json.loads(rf.read_text())}
    out = [f"run {e['id']}  deck {e.get('deck_file')}  valid={e.get('valid')}  cost {_ms(e.get('cost'))} ms"
           + ("" if e.get("charged", True) else "  (not charged)"),
           f"why: {e.get('why', '')}",
           f"result: {_reason(r)}; iterations {r.get('iterations')}; true relres (max over solves) {_e(r.get('true_relres'))}"
           f" (tol {_e(r.get('tol'))})"]
    ts, its = r.get("t_solve") or [], r.get("iterations_all") or []
    if ts:
        out.append(f"t_solve ms: median {_ms(r.get('t_solve_median'))}, min {_ms(r.get('t_solve_min'))}, "
                   f"max {_ms(r.get('t_solve_max'))}; per solve: " + " ".join(_ms(t) for t in ts))
    if its:
        out.append("iterations per solve: " + " ".join(str(i) for i in its))
    if ts and its and len(ts) == len(its) and r.get("t_solve_median") and r.get("iterations"):
        per = [t / i for t, i in zip(ts, its) if i]
        if per:
            per.sort()
            out.append(f"time per iteration: {1e3 * per[len(per) // 2]:.3f} ms (median)")
    if r.get("t_setup"):
        out.append("t_setup ms: " + " ".join(_ms(t) for t in r["t_setup"]))
    mem = r.get("gpu_mem_peak_bytes")
    if mem:
        out.append(f"GPU memory peak {mem / 2**30:.2f} GiB (delta {r.get('gpu_mem_peak_delta_bytes', 0) / 2**30:.2f} GiB)")
    opc, gc = r.get("operator_complexity"), r.get("grid_complexity")
    rows, nnz = r.get("level_rows") or [], r.get("level_nnz") or []
    if rows:
        out.append(f"hierarchy ({r.get('levels')} levels, operator complexity {opc}, grid complexity {gc}):")
        out += [f"  L{i}: {int(n):,} rows, {int(z):,} nnz, {z / n:.1f}/row" if n else f"  L{i}: 0 rows"
                for i, (n, z) in enumerate(zip(rows, nnz))]
    h = r.get("residual_history")
    if h:
        from .campaign_state import history_summary
        out.append("residual history: " + history_summary(h, r.get("residual_history_norm")).replace(
            "; full list: sma show", ""))
        out += _hist_lines(h)
    for k in ("unused_options", "ksp_type", "pc_type", "mat_type", "solver", "prec_side"):
        if r.get(k):
            out.append(f"{k}: {r[k]}")
    if r.get("error"):
        out.append("error: " + r["error"][:1500])
    out.append("deck:")
    out += ["  " + l for l in dump(e.get("deck") or {}).splitlines()]
    out.append(f"files: runs/{e['id']}/ (deck.yaml, native inputs, result.json, lib.log: sma log {e['id']})")
    return "\n".join(out)


def compare_runs(cdir: Path, a: dict, b: dict) -> str:
    ra, rb = a.get("result") or {}, b.get("result") or {}
    out = [f"A {a['id']} ({a.get('deck_file')})  vs  B {b['id']} ({b.get('deck_file')})",
           f"{'':22}{'A':>14}{'B':>14}"]
    for label, fa in (("valid", lambda e, r: str(e.get("valid"))),
                      ("cost ms", lambda e, r: _ms(e.get("cost"))),
                      ("t_solve median ms", lambda e, r: _ms(r.get("t_solve_median"))),
                      ("t_solve min-max ms", lambda e, r: f"{_ms(r.get('t_solve_min'))}-{_ms(r.get('t_solve_max'))}"),
                      ("t_setup median ms", lambda e, r: _ms(r.get("t_setup_median"))),
                      ("iterations", lambda e, r: str(r.get("iterations"))),
                      ("true relres", lambda e, r: _e(r.get("true_relres"))),
                      ("op complexity", lambda e, r: str(r.get("operator_complexity"))),
                      ("levels", lambda e, r: str(r.get("levels"))),
                      ("GPU mem GiB", lambda e, r: f"{(r.get('gpu_mem_peak_bytes') or 0) / 2**30:.2f}")):
        out.append(f"{label:22}{fa(a, ra):>14}{fa(b, rb):>14}")
    ta, tb = ra.get("t_solve_min"), rb.get("t_solve_max")
    if ra.get("t_solve_min") is not None and rb.get("t_solve_min") is not None:
        overlap = not (ra["t_solve_max"] < rb["t_solve_min"] or rb["t_solve_max"] < ra["t_solve_min"])
        out.append("t_solve ranges " + ("OVERLAP: a tie (inside the noise)" if overlap else "do not overlap"))
    out.append("deck changes A -> B:")
    out += ["  " + l for l in (deck_diff(a.get("deck") or {}, b.get("deck") or {}) or ["(same deck)"])]
    return "\n".join(out)


# ------------------------------------------------------------------ log digest
_EVENT = re.compile(r"^(\S+)\s+(\d+)\s+\S+\s+(\S+)\s+\S+\s+(\S+)\s+\S+(?:\s+\S+){3}((?:\s+\d+){10})\s+(\S+)\s+(\S+)"
                    r"\s+(\d+)\s+(\S+)\s+(\d+)\s+(\S+)\s+(\d+)\s*$")


def _num(x: str):
    try:
        return float(x)
    except ValueError:
        return None


def petsc_log_view(text: str, top: int = 15) -> list[str]:
    i = text.find("--- Event Stage 0: Main Stage")
    if i < 0 or "Performance Summary" not in text:
        return []
    events = []
    for line in text[i:].splitlines()[1:]:
        if line.startswith("----") and events:
            break
        m = _EVENT.match(line)
        if m:
            pct = m.group(5).split()
            events.append({"name": m.group(1), "count": int(m.group(2)), "time": _num(m.group(3)),
                           "flop": _num(m.group(4)), "stage_T": int(pct[5]), "stage_F": int(pct[6]),
                           "gpu_mflops": m.group(7), "c2g": (int(m.group(8)), m.group(9)),
                           "g2c": (int(m.group(10)), m.group(11)), "gpu_F": int(m.group(12))})
    if not events:
        return []
    timed = sum(e["time"] is not None for e in events) > len(events) / 2
    key = (lambda e: e["time"] or 0.0) if timed else (lambda e: e["flop"] or 0.0)
    out = [f"PETSc log_view, Main Stage: top {top} events by {'time' if timed else 'flop (no event times)'}",
           f"  {'event':22}{'count':>7}{'time s':>11}{'%T':>4}{'%F':>4}{'GPU Mflop/s':>13}{'CpuToGpu':>10}"
           f"{'GpuToCpu':>10}{'GPU %F':>8}"]
    for e in sorted(events, key=key, reverse=True)[:top]:
        t = "n/a" if e["time"] is None else f"{e['time']:.3e}"
        out.append(f"  {e['name'][:22]:22}{e['count']:>7}{t:>11}"
                   f"{e['stage_T']:>4}{e['stage_F']:>4}{e['gpu_mflops']:>13}{e['c2g'][0]:>10}{e['g2c'][0]:>10}"
                   f"{e['gpu_F']:>8}")
    host = [e["name"] for e in events if (e["flop"] or 0) > 0 and e["gpu_F"] < 100]
    if host:
        out.append("  flops partly on the HOST (GPU %F < 100): " + ", ".join(host))
    copies = [f"{e['name']} ({e['g2c'][0]} GPU->CPU)" for e in events
              if e["g2c"][0] and e["name"] in ("KSPSolve", "PCApply", "MatMult", "KSPSolve_FS_0")]
    if copies:
        out.append("  device-to-host copies inside the solve: " + ", ".join(copies))
    if not timed:
        out.append("  event times are n/a: this driver build predates GPU event timing (log_view now turns on "
                   "-log_view_gpu_time); the stage total and flop shares are still valid")
    return out


_KSPVIEW_KEEP = re.compile(r"(KSP Object|PC Object|type:|type is|levels=|maximum iterations|tolerances|norm type|"
                           r"Complexity|#equations|^\s+\d+\s+\d+\s+\d+\s+\d+\s*$|Coarse grid solver|"
                           r"Down solver|Up solver|eigenvalue|Chebyshev polynomial|Threshold for dropping|"
                           r"aggressive|smoothing steps|rank of the matrix|preconditioning|block)", re.I)


def petsc_ksp_view(text: str) -> list[str]:
    starts = [m.start() for m in re.finditer(r"^KSP Object:", text, re.M)]
    if not starts:
        return []
    end = starts[1] if len(starts) > 1 else len(text)
    block = text[starts[0]:end].splitlines()
    out, in_mat = [], False
    for line in block:
        if re.match(r"^\s*(Mat Object|linear system matrix)", line):
            in_mat = True
            continue
        if in_mat and re.match(r"^\s*(type:\s*seqaij|rows=|total|not using|using I-node|type DIAGONAL)", line):
            continue
        in_mat = False
        if line.startswith(("PETSc Performance", "------")) and out:
            break
        if _KSPVIEW_KEEP.search(line) and "seqaij" not in line:
            out.append(line.rstrip())
    return [f"PETSc ksp_view (first of {len(starts)} printed), condensed:"] + ["  " + l for l in out]


_MON = re.compile(r"^\s*(\d+) KSP (?:(?:preconditioned|unpreconditioned|true) )?[Rr]esid(?:ual)? norm\s+(\S+)", re.M)


def petsc_monitor(text: str) -> list[str]:
    seqs, cur = [], []
    for m in _MON.finditer(text):
        it, v = int(m.group(1)), float(m.group(2))
        if it == 0 and cur:
            seqs.append(cur)
            cur = []
        cur.append(v)
    if cur:
        seqs.append(cur)
    if not seqs:
        return []
    s = seqs[0]
    rel = [v / s[0] if s[0] else v for v in s]
    from .campaign_state import history_summary
    lens = sorted({len(x) - 1 for x in seqs})
    return ([f"ksp_monitor: {len(seqs)} solves monitored, iterations {lens}; first solve relative to r0: "
             + history_summary(rel).split(" (warm-up")[0]] + _hist_lines(rel))


_HYPRE_ROW = re.compile(r"^\s*(\d+)\s+(\S+)\s+(\S+)(?:\s+(\S+))?\s*$")


def hypre_digest(text: str) -> list[str]:
    out = []
    i = text.find("Operator Matrix Information")
    if i >= 0:
        out.append("hypre BoomerAMG level table:")
        out += ["  " + l for l in text[i:].splitlines()[:24] if l.strip()]
    rows, seqs, in_table = [], [], False
    for line in text.splitlines():  # rows only right after an "Iters ..." header (and its ----- line)
        st = line.strip()
        if st.startswith("Iters"):
            if rows:
                seqs.append(rows)
            rows, in_table = [], True
            continue
        if not in_table or st.startswith("-----") or not st:
            continue
        m = _HYPRE_ROW.match(line)
        if m and _num(m.group(2)) is not None and _num(m.group(3)) is not None:
            rows.append(_num(m.group(4)) if m.group(4) else _num(m.group(2)))
        else:
            in_table = False
    if rows:
        seqs.append(rows)
    if seqs:
        out.append(f"hypre Krylov iteration tables: {len(seqs)}; first one (relative norms when printed):")
        out += _hist_lines(seqs[0])
    return out


def muelu_digest(text: str) -> list[str]:
    i = text.find("Multigrid Summary")
    if i < 0:
        return []
    lines = text[i:].splitlines()[:30]
    return ["MueLu multigrid summary:"] + ["  " + l for l in lines if l.strip()]


def log_digest(path: Path, top: int = 15, tail: int = 30) -> str:
    if not path.exists():
        return f"{path}: no lib.log"
    text = path.read_text(errors="replace")
    if not text.strip():
        return f"{path}: empty (the library printed nothing; raise its verbosity in the deck: PETSc ksp_view / " \
               "log_view / ksp_monitor, hypre PrintLevel, MueLu \"verbosity\": high)"
    parts = []
    for f in (petsc_ksp_view, petsc_monitor, lambda t: petsc_log_view(t, top), hypre_digest, muelu_digest):
        p = f(text)
        if p:
            parts.append("\n".join(p))
    if not parts:
        lines = text.splitlines()
        parts.append(f"(no known table found) last {tail} of {len(lines)} lines:\n" + "\n".join(lines[-tail:]))
    return f"{path} ({len(text.splitlines())} lines)\n\n" + "\n\n".join(parts)
