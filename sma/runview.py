"""sma runs / sma show: one line per run of the campaign (journal.jsonl); one run in detail (per-solve times,
iterations, residual history, deck), or two runs compared."""
from __future__ import annotations

import json
import re
from pathlib import Path

from .campaign_state import history_lines, history_summary
from .derive import deck_diff, dump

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
        first = (f"first {_ms(r['t_solve_first'])} (reported apart), " if r.get("t_solve_first") is not None
                 else "")
        out.append(f"t_solve ms: {first}median {_ms(r.get('t_solve_median'))}, min {_ms(r.get('t_solve_min'))}, "
                   f"max {_ms(r.get('t_solve_max'))}; per solve: " + " ".join(_ms(t) for t in ts))
    if its:
        out.append("iterations per solve: " + " ".join(str(i) for i in its))
    if ts and its and len(ts) == len(its) and r.get("t_solve_median") and r.get("iterations"):
        per = [t / i for t, i in zip(ts, its) if i]
        if per:
            per.sort()
            out.append(f"time per iteration: {1e3 * per[len(per) // 2]:.3f} ms (median)")
    if r.get("t_setup"):
        out.append("t_setup ms: " + " ".join(_ms(t) for t in r["t_setup"])
                   + (f"; effective (+ first-solve excess) {_ms(r['t_setup_eff'])}"
                      if r.get("t_setup_eff") is not None else ""))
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
        out.append("residual history: " + history_summary(h, r.get("residual_history_norm")).replace(
            "; full list: sma show", ""))
        out += history_lines(h)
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
                      ("t_setup eff ms", lambda e, r: _ms(r.get("t_setup_eff"))),
                      ("t_solve first ms", lambda e, r: _ms(r.get("t_solve_first"))),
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
