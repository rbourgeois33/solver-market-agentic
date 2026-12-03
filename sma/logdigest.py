"""sma log: digest of runs/<id>/lib.log (PETSc log_view / ksp_view / ksp_monitor, hypre, MueLu)."""
from __future__ import annotations

import re
from pathlib import Path

from .campaign_state import history_lines, history_summary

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
    lens = sorted({len(x) - 1 for x in seqs})
    return ([f"ksp_monitor: {len(seqs)} solves monitored, iterations {lens}; first solve relative to r0: "
             + history_summary(rel).split(" (warm-up")[0]] + history_lines(rel))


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
        out += history_lines(seqs[0])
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
