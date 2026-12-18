"""Publishing finished campaigns ("studies") to the public dataset: `sma dataset add-study` formats them into
the local copy of the dataset, `sma dataset push` uploads what changed in one Hugging Face commit.
See docs/dataset.md, "Publishing a study".

A study = the campaigns of one matrix on one GPU, one campaign per library, and optionally one expert run (a
reference configuration measured by sma, e.g. the application's own solver). Written into the local copy:
  results.jsonl                                       one row per charged run (failed runs included)
  matrices/<m>/results/<gpu>/<lib>/runs/<run>.yaml    run file: comment header (result, versions, the same
                                                      configuration in the library's own input form) + the sma
                                                      deck, runnable as is with `sma run`
  matrices/<m>/results/<gpu>/<lib>/expert/<run>.yaml  the expert run's file
  matrices/<m>/results/<gpu>/<lib>/reasoning.md       the agent's reasoning
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import yaml

ROW_KEYS = ("matrix", "gpu", "lib", "kind", "expert_label", "run", "valid", "failure_reason", "solve_ms",
            "setup_ms", "iterations", "true_relres", "peak_mem_gib", "speedup_vs_expert", "deck", "deck_file",
            "reasoning", "tol", "solves_per_setup", "budget", "agent", "agent_model", "agent_effort", "versions",
            "sma_commit", "date")
TOP_FILES = ("README.md", "matrices.jsonl", "results.jsonl")


# ------------------------------------------------------------------ small helpers
def url(repo: str, path: str) -> str:
    """Clickable link to a file of the dataset (the viewer only links full URLs)."""
    return f"https://huggingface.co/datasets/{repo}/blob/main/{path}"


def rel(repo: str, link: str) -> str:
    return link.split(f"/datasets/{repo}/blob/main/", 1)[-1]


def read_jsonl(f: Path) -> list[dict]:
    return [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []


def write_jsonl(f: Path, rows: list[dict]) -> None:
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))


def gpu_dir(name: str) -> str:
    """Folder name of a GPU: the first token of its name holding a digit, lowercased
    ('NVIDIA H100 80GB HBM3' -> h100, 'AMD Instinct MI250X' -> mi250x)."""
    for t in re.split(r"[\s_/]+", name):
        if re.search(r"\d", t) and re.search(r"[A-Za-z]", t):
            return t.lower()
    for t in re.split(r"[\s_/]+", name):
        if re.search(r"\d", t):
            return t.lower()
    raise SystemExit(f"cannot name a folder for GPU {name!r}: pass --gpu-dir NAME")


def leak_patterns() -> list[tuple[str, re.Pattern]]:
    """What must never be published: this machine's paths and user name, e-mail addresses."""
    pats = []
    for v in ("HOME", "WORK", "SMA_WORK", "SCRATCH", "USER"):
        x = os.environ.get(v)
        if x and len(x) >= 3:
            pats.append((f"${v}", re.compile(re.escape(x.rstrip("/")))))
    pats.append(("an e-mail address", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]*[A-Za-z]{2,}")))
    return pats


def leak_check(text: str, where: str) -> None:
    for name, p in leak_patterns():
        m = p.search(text)
        if m:
            line = text[:m.start()].count("\n") + 1
            raise SystemExit(f"{where}: line {line} contains {name} ({m.group(0)!r}): nothing was written. "
                             "Remove it from the campaign file (or the deck) and run add-study again.")


def fmt_relres(x) -> str | None:
    return None if x is None else f"{x:.1e}"


# ------------------------------------------------------------------ Hugging Face access (public API, urllib)
def _token() -> str | None:
    for f in (os.environ.get("HF_TOKEN_PATH"),
              str(Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface") / "token")):
        if f and Path(f).is_file():
            return Path(f).read_text().strip()
    return os.environ.get("HF_TOKEN")


def _get(u: str):
    req = urllib.request.Request(u)
    t = _token()
    if t:
        req.add_header("Authorization", f"Bearer {t}")
    return urllib.request.urlopen(req, timeout=60)


def remote_tree(repo: str) -> dict[str, dict]:
    """path -> {size, oid (git blob sha1), lfs_sha256} of every file of the dataset repository."""
    out, u = {}, f"https://huggingface.co/api/datasets/{repo}/tree/main?recursive=true&expand=false"
    while u:
        with _get(u) as r:
            for x in json.load(r):
                if x["type"] == "file":
                    out[x["path"]] = {"size": x["size"], "oid": x.get("oid"),
                                      "lfs_sha256": (x.get("lfs") or {}).get("oid")}
            m = re.search(r'<([^>]+)>;\s*rel="next"', r.headers.get("Link") or "")
            u = m.group(1) if m else None
    return out


def download(repo: str, path: str, dest: Path) -> bool:
    try:
        with _get(f"https://huggingface.co/datasets/{repo}/resolve/main/{urllib.parse.quote(path)}") as r:
            data = r.read()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return False
        raise
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return True


def refresh(ds: Path, repo: str) -> None:
    """Bring the small shared files of the local copy up to date with Hugging Face (the copy may be stale or
    partial): README.md, matrices.jsonl, results.jsonl, matrices/*/info.json."""
    print(f"refreshing the local copy {ds} from {repo} (README.md, *.jsonl, info.json)")
    for f in TOP_FILES:
        download(repo, f, ds / f)
    for m in read_jsonl(ds / "matrices.jsonl"):
        download(repo, f"matrices/{m['name']}/info.json", ds / "matrices" / m["name"] / "info.json")


# ------------------------------------------------------------------ campaigns
def journal(d: Path) -> list[dict]:
    return read_jsonl(d / "journal.jsonl")


def find_matrix(ds: Path, system_dir: Path) -> str:
    """The dataset matrix a campaign ran on (by the sha256 of A.csr and b.vec)."""
    sysj = json.loads((system_dir / "system.json").read_text())
    want = sysj.get("sha256") or {}
    names = [m["name"] for m in read_jsonl(ds / "matrices.jsonl")]
    for n in names:
        f = ds / "matrices" / n / "info.json"
        if f.exists():
            have = json.loads(f.read_text()).get("system_sha256") or {}
            if have and all(want.get(k) == v for k, v in have.items()):
                return n
    raise SystemExit(f"the campaign's system {system_dir} (A.csr sha256 {want.get('A.csr', '?')[:12]}...) is not a "
                     f"matrix of the dataset ({len(names)} matrices in matrices.jsonl). Results may only refer to "
                     "dataset matrices: add the matrix to the dataset first, or run the campaign on the system "
                     "made by `sma dataset get NAME`.")


def failure_reason(e: dict) -> str | None:
    """Short reason of an invalid run, without paths."""
    if e.get("valid"):
        return None
    r = e.get("result") or {}
    err = r.get("error") or ""
    if "Segmentation fault" in err:
        f = re.search(r"\((hypre_\w+)\+0x", err) or re.search(r"\((\w+)\+0x", err)
        return "crash: segmentation fault" + (f" in {f.group(1)}" if f else "")
    m = re.search(r'The "([^"]+)" parameter.*?Value entered: ([^\n]+)', err, re.S)
    if m:
        return f"library rejected the value {m.group(2).strip()!r} of {m.group(1)!r}"
    m = re.search(r"Throw test that evaluated to true:[^\n]*\n\s*([^\n]+)", err)
    if m:
        return "library rejected the configuration: " + m.group(1).strip()[:200]
    m = re.search(r"(CUSPARSE_STATUS_\w+)", err)
    if m:
        return f"cuSPARSE error {m.group(1)}"
    m = re.search(r"driver crashed or timed out after (\d+) s", err)
    if m:
        return f"timed out after {m.group(1)} s" if int(m.group(1)) >= 300 else f"driver crashed after {m.group(1)} s"
    if err.strip():
        return "error: " + re.sub(r"/\S+", "<path>", err.strip().splitlines()[0])[:200]
    if not e.get("mem_ok", True):
        return "over the memory limit"
    rr = r.get("true_relres")
    if r.get("lib_converged"):
        return f"library stopped on its own criterion but true relres {rr:.1e} > tol"
    return f"not converged: true relres {rr:.1e}" if rr is not None else "not converged"


def agent_of(d: Path) -> tuple[str | None, str | None, str | None]:
    """(agent, model, effort) the campaign's agent ran with (orchestrator.log: "agent A model M effort E"); agent
    claude | codex | cmd (any `cmd:` template)."""
    f = d / "orchestrator.log"
    found = {("cmd" if a.startswith("cmd:") else a, m, e) for a, m, e in
             re.findall(r": agent (.+?) model (\S+) effort (\S+) mode ", f.read_text())} if f.exists() else set()
    if len(found) > 1:
        raise SystemExit(f"{d}: the campaign ran with several agent settings {sorted(found)}: one study = one setting")
    (agent, model, effort), = found or {(None, None, None)}
    none = lambda x: None if x == "None" else x
    return agent, none(model), none(effort)


def versions(e: dict, lib: str) -> dict:
    """Versions of the packages the run's library links, as recorded with the run (journal `stack`); the
    dependency graph comes from this build's stack.json when the run's record has none."""
    from .build import lib_stack, read_stack
    st = e.get("stack")
    if st:
        keep = lib_stack(st, lib)
        if any("deps" not in v for v in st.values()):
            keep = lib_stack(read_stack(), lib) or st
        return {k: v["version"] for k, v in st.items() if k in keep}
    v = (e.get("result") or {}).get("lib_version")
    return {lib: v} if v else {}


# ------------------------------------------------------------------ run files
def _hypre_functions() -> dict:
    """(section, Name) -> hypre setter signature, from the catalogue of the installed headers (`sma catalog`)."""
    from .catalog import params_dir
    f = params_dir() / "hypre.json"
    if not f.exists():
        return {}
    return {(p["solver"], p["name"]): p["signature"] for p in json.loads(f.read_text())["params"]}


HYPRE_KRYLOV = {"pcg": "PCG", "gmres": "GMRES", "fgmres": "FlexGMRES", "lgmres": "LGMRES", "cogmres": "COGMRES",
                "bicgstab": "BiCGSTAB"}


def hypre_calls(cfg: str, deck: dict, fn: dict | None = None) -> list[str]:
    """hypre.cfg (sma/deck.py to_hypre) -> the hypre calls the sma driver makes (drivers/hypre/hypre_driver.cpp),
    as C: Krylov solver + BoomerAMG, MGR or FSAI preconditioner, or one BoomerAMG per block (block Jacobi)."""
    fn = _hypre_functions() if fn is None else fn
    lines = [l.split(None, 3) for l in cfg.splitlines() if l.strip() and not l.startswith("#")]
    solver = next(l[1] for l in lines if l[0] == "solver")
    precond = next((l[1] for l in lines if l[0] == "precond"), "boomeramg")
    H = HYPRE_KRYLOV[solver]
    fallback = {"backend": "HYPRE_Set", "amg": "HYPRE_BoomerAMGSet", "mgr": "HYPRE_MGRSet", "fsai": "HYPRE_FSAISet",
                solver: f"HYPRE_{H}Set"}

    def call(section, obj, key, value):
        name, _, k = key.partition(":")
        sig = fn.get((section, name)) or fallback[section] + name + "()"
        f, args = sig.split("(")[0], [a.strip() for a in sig.split("(", 1)[1].rstrip(")").split(",") if a.strip()]
        types = [re.sub(r"\w+$", "", a).replace(" ", "") for a in args[(1 if obj else 0):]]
        items = value.strip("[]").split(",")
        if types[:2] == ["HYPRE_Int", "HYPRE_Real*"]:  # count + array
            value = f"{len(items)}, (HYPRE_Real[]){{{value.strip('[]')}}}"
        elif types[:1] in (["HYPRE_Int*"], ["HYPRE_Real*"]):
            value = f"({types[0][:-1]}[]){{{value.strip('[]')}}}"
        elif "," in value:
            value = "(HYPRE_Real[]|HYPRE_Int[]){" + value.strip("[]") + "}"
        return f"{f}({', '.join(([obj] if obj else []) + [value] + ([k] if k else []))});"

    def kv(l):  # 'section key value' (block_param: 'block_param name key value')
        return l[1], " ".join(l[2:]) if len(l) > 2 else ""

    def new_amg(v):
        return [f"HYPRE_BoomerAMGCreate(&{v});",
                f"HYPRE_BoomerAMGSetTol({v}, 0.0); HYPRE_BoomerAMGSetMaxIter({v}, 1);  /* sma: 1 V-cycle per application */"]

    def block_params(b):  # 'block_param <block> key value'
        return [call("amg", f"amg_{b}", l[2], l[3] if len(l) > 3 else "")
                for l in lines if l[0] == "block_param" and l[1] == b]

    out = ["/* GPU: HYPRE_SetMemoryLocation(HYPRE_MEMORY_DEVICE); HYPRE_SetExecutionPolicy(HYPRE_EXEC_DEVICE); */"]
    out += [call("backend", None, *kv(l)) for l in lines if l[0] == "backend_param"]
    out.append(f"HYPRE_ParCSR{H}Create(comm, &solver);")
    out += [call(solver, "solver", *kv(l)) for l in lines if l[0] == "solver_param"]
    pparams = [kv(l) for l in lines if l[0] == "precond_param"]
    blocks = list(dict.fromkeys(l[1] for l in lines if l[0] == "block_param"))
    split = list((deck.get("split") or {}).items())
    if precond == "mgr":
        levels = [l[2].split(",") if len(l) > 2 else [] for l in sorted((l for l in lines if l[0] == "mgr_level"),
                                                                     key=lambda l: int(l[1]))]
        names = [n for n, _ in split]
        out += ["HYPRE_MGRCreate(&mgr);",
                "HYPRE_MGRSetTol(mgr, 0.0); HYPRE_MGRSetMaxIter(mgr, 1);  /* sma: 1 MGR cycle per application */",
                f"/* blocks (deck split, in order): {', '.join(f'{n} = rows [{r[0]}, {r[1]})' for n, r in split)} */",
                f"HYPRE_BigInt block_starts[] = {{{', '.join(str(r[0]) for _, r in split)}}};",
                f"HYPRE_Int num_cpts[] = {{{', '.join(str(len(l)) for l in levels)}}};"]
        for i, l in enumerate(levels):
            out.append(f"HYPRE_Int cpts_{i}[] = {{{', '.join(str(names.index(n)) for n in l)}}};  /* C-points kept at "
                       f"level {i}: {', '.join(l)} */")
        out += [f"HYPRE_Int *cpt_index[] = {{{', '.join(f'cpts_{i}' for i in range(len(levels)))}}};",
                f"HYPRE_MGRSetCpointsByContiguousBlock(mgr, {len(names)}, {len(levels)}, block_starts, num_cpts, "
                "cpt_index);",
                "HYPRE_MGRSetNonCpointsToFpoints(mgr, 1);"]
        out += [call("mgr", "mgr", k, v) for k, v in pparams]
        role, prev = {}, names
        for i, l in enumerate(levels):  # same rule as the driver: a block eliminated alone at a level = F-solver
            elim = [n for n in prev if n not in l]
            if len(elim) == 1:
                role[elim[0]] = ("F", i)
            prev = l
        if len(prev) == 1:
            role[prev[0]] = ("coarse", len(levels))
        for b in blocks:
            out += new_amg(f"amg_{b}") + block_params(b)
            kind, lvl = role.get(b, ("?", -1))
            out.append(f"HYPRE_MGRSetFSolverAtLevel(mgr, amg_{b}, {lvl});" if kind == "F" else
                       f"HYPRE_MGRSetCoarseSolver(mgr, HYPRE_BoomerAMGSolve, HYPRE_BoomerAMGSetup, amg_{b});")
        out.append(f"HYPRE_ParCSR{H}SetPrecond(solver, HYPRE_MGRSolve, HYPRE_MGRSetup, mgr);")
    elif precond == "fsai":
        out += ["HYPRE_FSAICreate(&fsai);",
                "HYPRE_FSAISetTolerance(fsai, 0.0); HYPRE_FSAISetMaxIterations(fsai, 1); HYPRE_FSAISetZeroGuess(fsai, 1);"
                "  /* sma: 1 application per call */"]
        out += [call("fsai", "fsai", k, v) for k, v in pparams]
        out.append(f"HYPRE_ParCSR{H}SetPrecond(solver, HYPRE_FSAISolve, HYPRE_FSAISetup, fsai);")
    elif blocks:
        for b in blocks:
            rows = dict(split).get(b)
            out.append(f"/* block {b}" + (f" = rows [{rows[0]}, {rows[1]})" if rows else "") +
                       ": one BoomerAMG on the diagonal block */")
            out += new_amg(f"amg_{b}") + block_params(b)
        out.append("/* preconditioner: additive block Jacobi, z_i = AMG_i(r_i) on each block (couplings A_ij ignored);"
                   " sma driver code, not a hypre call */")
    else:
        out += new_amg("amg") + [call("amg", "amg", k, v) for k, v in pparams]
        out.append(f"HYPRE_ParCSR{H}SetPrecond(solver, HYPRE_BoomerAMGSolve, HYPRE_BoomerAMGSetup, amg);")
    return out


def native(run_dir: Path, deck: dict) -> list[str]:
    """The run's configuration in the library's own input form (what the sma driver passed to the library)."""
    from .deck import muelu_prec_side
    lib = deck["lib"]
    split = "; ".join(f"{b} = rows [{r[0]}, {r[1]})" for b, r in (deck.get("split") or {}).items())
    if lib == "petsc":
        return ["PETSc options (one line; the matrix/vector types choose the GPU backend):",
                "  " + (run_dir / "petsc.opts").read_text().strip()] + (
               [f"fieldsplit blocks: PCFieldSplitSetIS(pc, name, contiguous rows): {split}"] if split else [])
    if lib == "hypre":
        return ["hypre calls (C):"] + ["  " + c for c in hypre_calls((run_dir / "hypre.cfg").read_text(), deck)]
    side = muelu_prec_side(deck)
    half = bool((deck.get("precond_params") or {}).get("half precision")) and not deck.get("split")
    if deck.get("split"):
        how = " (Teko block preconditioner on the split, built from the list below)"
    elif half:
        how = (" built with 'half precision' (float hierarchy applied to double vectors). That key is read by "
               "MueLu's Stratimikos adapter (Thyra::MueLuPreconditionerFactory); MueLu::CreateTpetraPreconditioner "
               "does not read it (the sma driver builds the float hierarchy itself)")
    else:
        how = " (MueLu::CreateTpetraPreconditioner)"
    out = [f"Belos solver \"{deck['solver']}\" (Belos::SolverFactory), MueLu as {side} preconditioner{how}."]
    if split:
        out.append(f"Teko blocks: {split}")
    out += ["belos.xml:"] + ["  " + l for l in (run_dir / "belos.xml").read_text().rstrip().splitlines()]
    out += ["muelu.xml:"] + ["  " + l for l in (run_dir / "muelu.xml").read_text().rstrip().splitlines()]
    return out


def run_file(row: dict, run_dir: Path, deck_txt: str, repeats: int | None) -> str:
    st = "valid" if row["valid"] else f"INVALID ({row['failure_reason']})"
    head = [f"{row['matrix']} | {row['lib']} | run {row['run']} | {row['gpu']}",
            f"result: {st}; solve {row['solve_ms']} ms" + (f" (median of {repeats})" if repeats else "") +
            f", setup {row['setup_ms']} ms, {row['iterations']} iterations, true relres {row['true_relres']} "
            f"(tol {row['tol']})",
            "versions: " + ", ".join(f"{k} {v}" for k, v in row["versions"].items()),
            f"reproduce: sma dataset get {row['matrix']}, then `sma run <this file>` in a campaign on that system "
            f"with --tol {row['tol']}",
            "Parameters not listed keep the library's default for these versions.",
            "", "Same configuration in the library's own input form:"]
    try:
        head += native(run_dir, yaml.safe_load(deck_txt))
    except FileNotFoundError as e:
        head.append(f"(not available: {Path(e.filename).name} missing from the run)")
    return "".join(("# " + l).rstrip() + "\n" for l in head) + "\n" + deck_txt


# ------------------------------------------------------------------ add-study
def _rows(c: Path, runs: list[dict], kind: str, matrix: str, gdir: str, gpu: str, repo: str,
          label: str | None, files: dict[str, str]) -> list[dict]:
    p = json.loads((c / "campaign.json").read_text())
    agent, model, effort = agent_of(c) if kind == "agent" else (None, None, None)
    out = []
    for e in runs:
        r = e.get("result") or {}
        lib = e["deck"]["lib"]
        deck_txt = (c / "runs" / e["id"] / "deck.yaml").read_text()
        ms = (lambda x: round(x * 1e3, 3) if x is not None else None)
        row = {"matrix": matrix, "gpu": gpu, "lib": lib, "kind": kind, "expert_label": label, "run": e["id"],
               "valid": bool(e.get("valid")), "failure_reason": failure_reason(e),
               "solve_ms": ms(r.get("t_solve_median")), "setup_ms": ms(r.get("t_setup_median")),
               "iterations": r.get("iterations"), "true_relres": fmt_relres(r.get("true_relres")),
               "peak_mem_gib": round(r["gpu_mem_peak_bytes"] / 2**30, 2) if r.get("gpu_mem_peak_bytes") else None,
               "speedup_vs_expert": None, "deck": deck_txt, "deck_file": None, "reasoning": None,
               "tol": p["tol"], "solves_per_setup": p["solves_per_setup"],
               "budget": p["budget"] if kind == "agent" else None, "agent": agent, "agent_model": model,
               "agent_effort": effort,
               "versions": versions(e, lib), "sma_commit": e.get("sma_commit"),
               "date": time.strftime("%Y-%m-%d", time.localtime(e["submitted"]))}
        path = f"matrices/{matrix}/results/{gdir}/{lib}/{'runs' if kind == 'agent' else 'expert'}/{e['id']}.yaml"
        files[path] = run_file(row, c / "runs" / e["id"], deck_txt, p.get("solve_repeats"))
        row["deck_file"] = url(repo, path)
        if kind == "agent" and (c / "reasoning.md").exists():
            rp = f"matrices/{matrix}/results/{gdir}/{lib}/reasoning.md"
            files[rp] = (c / "reasoning.md").read_text()
            row["reasoning"] = url(repo, rp)
        out.append(row)
    return out


def add_study(dirs: list[str], expert: str | None, label: str | None, gdir_opt: str | None, ds: Path,
              repo: str, offline: bool) -> None:
    if not dirs and not expert:
        raise SystemExit("nothing to add: give campaign directories and/or --expert DIR:RUN_ID")
    if expert and not label:
        raise SystemExit("--expert needs --expert-label TEXT (what the reference is, e.g. 'MyApp 2.1 default solver')")
    ds.mkdir(parents=True, exist_ok=True)
    if not offline:
        refresh(ds, repo)
    if not (ds / "matrices.jsonl").exists():
        raise SystemExit(f"{ds / 'matrices.jsonl'} missing: run without --offline (or check --repo)")
    studies = []  # (campaign dir, runs, kind)
    libs = set()
    for d in map(Path, dirs):
        if not (d / "campaign.json").exists():
            raise SystemExit(f"{d}: not a campaign directory (no campaign.json)")
        runs = [e for e in journal(d) if e.get("charged", True)]
        if not runs:
            raise SystemExit(f"{d}: no charged run to publish")
        dl = {e["deck"]["lib"] for e in runs}
        if len(dl) != 1 or dl & libs:
            raise SystemExit(f"{d}: one campaign per library in a study (libraries {sorted(dl)}, already {sorted(libs)})")
        libs |= dl
        studies.append((d, runs, "agent"))
    if expert:
        d, _, rid = expert.rpartition(":")
        e = [x for x in journal(Path(d)) if x["id"] == rid]
        if not d or not e:
            raise SystemExit(f"--expert {expert}: no run {rid!r} in {d or '?'}/journal.jsonl (form: CAMPAIGN_DIR:RUN_ID)")
        if not e[0].get("valid"):
            raise SystemExit(f"--expert {expert}: that run is not valid: the reference must be a valid run")
        studies.append((Path(d), e, "expert"))
    matrices = {find_matrix(ds, Path(json.loads((d / "campaign.json").read_text())["system"])) for d, _, _ in studies}
    gpus = {(e.get("result") or {}).get("gpu") for _, runs, _ in studies for e in runs} - {None}
    if len(matrices) != 1 or len(gpus) != 1:
        raise SystemExit(f"one study = one matrix on one GPU: got matrices {sorted(matrices)}, GPUs {sorted(gpus)}")
    matrix, gpu = matrices.pop(), gpus.pop()
    gdir = gdir_opt or gpu_dir(gpu)
    files, new = {}, []
    for d, runs, kind in studies:
        new += _rows(d, runs, kind, matrix, gdir, gpu, repo, label if kind == "expert" else None, files)
    for path, txt in files.items():
        leak_check(txt, path)
    for r in new:
        leak_check(json.dumps(r), f"results.jsonl row {r['run']}")
    # replace: rows of the same (matrix, gpu, lib, kind), and their run directories
    keys = {(r["matrix"], r["gpu"], r["lib"], r["kind"]) for r in new}
    old = read_jsonl(ds / "results.jsonl")
    kept = [r for r in old if (r["matrix"], r["gpu"], r["lib"], r["kind"]) not in keys]
    for (_, _, lib, kind) in keys:
        shutil.rmtree(ds / "matrices" / matrix / "results" / gdir / lib / ("runs" if kind == "agent" else "expert"),
                      ignore_errors=True)
    for path, txt in files.items():
        (ds / path).parent.mkdir(parents=True, exist_ok=True)
        (ds / path).write_text(txt)
    for r in kept:  # rows published before the `agent` column: every agent study then ran Claude Code
        if r.get("kind") == "agent" and "agent" not in r:
            r["agent"] = "claude"
    rows = kept + new
    set_speedups(rows)
    write_jsonl(ds / "results.jsonl", [{k: r.get(k) for k in ROW_KEYS} for r in rows])
    replaced = len(old) - len(kept)
    print(f"study {matrix} on {gpu}: {len(new)} rows written ({sum(not r['valid'] for r in new)} invalid), "
          f"{replaced} old rows replaced; {len(files)} files in {ds / 'matrices' / matrix / 'results' / gdir}")
    for r in sorted(best_rows([r for r in rows if r["matrix"] == matrix and r["gpu"] == gpu]),
                    key=lambda r: r["solve_ms"]):
        print(f"  best {r['kind']:6} {r['lib']:6} {r['solve_ms']:9.2f} ms  {r['iterations']} its  "
              f"speedup vs expert {r['speedup_vs_expert'] if r['speedup_vs_expert'] is not None else '-'}")
    print(f"next: sma dataset push --yes --message 'Add study {matrix} on {gdir}'")


def set_speedups(rows: list[dict]) -> None:
    """speedup_vs_expert = solve time of the expert run (same matrix and GPU) / solve time of the run."""
    ref = {}
    for r in rows:
        if r["kind"] == "expert" and r["valid"] and r["solve_ms"]:
            k = (r["matrix"], r["gpu"])
            ref[k] = min(ref.get(k, r["solve_ms"]), r["solve_ms"])
    for r in rows:
        x = ref.get((r["matrix"], r["gpu"]))
        r["speedup_vs_expert"] = round(x / r["solve_ms"], 3) if x and r["valid"] and r["solve_ms"] else None


def best_rows(rows: list[dict]) -> list[dict]:
    best = {}
    for r in rows:
        if r["valid"] and r["solve_ms"] is not None:
            k = (r["matrix"], r["gpu"], r["lib"], r["kind"])
            if k not in best or r["solve_ms"] < best[k]["solve_ms"]:
                best[k] = r
    return list(best.values())


# ------------------------------------------------------------------ push
def git_blob_sha1(p: Path) -> str:
    data = p.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def plan_push(ds: Path, remote: dict[str, dict], extra_delete: list[str]) -> tuple[list[str], list[str]]:
    """(files to upload, files to delete). Upload: local files that are new or differ. Delete: remote run files of
    the studies present locally (results/<gpu>/<lib>/runs|expert/) that are gone locally, + --delete paths."""
    up = []
    local = [p for p in sorted(ds.rglob("*")) if p.is_file() and not any(x.startswith(".") for x in p.relative_to(ds).parts)]
    for p in local:
        path = p.relative_to(ds).as_posix()
        if not (path in TOP_FILES or path.startswith("matrices/")):
            continue
        r = remote.get(path)
        if r is None or r["size"] != p.stat().st_size:
            up.append(path)
        elif r["lfs_sha256"]:
            if r["lfs_sha256"] != sha256(p):
                up.append(path)
        elif r["oid"] != git_blob_sha1(p):
            up.append(path)
    study_dirs = tuple(p.relative_to(ds).as_posix() + "/" for p in ds.glob("matrices/*/results/*/*/*")
                       if p.is_dir() and p.name in ("runs", "expert"))
    dele = [path for path in remote if path.startswith(study_dirs) and not (ds / path).exists()] if study_dirs else []
    for x in extra_delete:
        if x not in remote:
            raise SystemExit(f"--delete {x}: no such file in the dataset repository")
        if (ds / x).exists():
            raise SystemExit(f"--delete {x}: the file still exists in the local copy: remove it there first")
        dele.append(x)
    return up, sorted(set(dele))


def upload(repo: str, ds: Path, up: list[str], dele: list[str], msg: str, retries: int = 1) -> int:
    """One Hugging Face commit: upload the files `up` of the local copy `ds` and delete the remote files `dele`
    (exact paths, used as patterns). Through huggingface_hub's Python API (HfApi.upload_folder, allow_patterns /
    delete_patterns): the `hf upload` command line changed its --include syntax in huggingface_hub 1.x (one pattern
    per flag; the 0.x CLI took a list and keeps only the last flag), the API did not. Runs in $SMA_HF_SETUP's
    environment, like the hf CLI (sma.dataset.hf)."""
    import subprocess
    import tempfile
    spec = {"repo": repo, "folder": str(ds), "allow": up or ["__nothing__"], "delete": dele or None, "msg": msg}
    code = ("import json, sys\n"
            "from huggingface_hub import HfApi\n"
            "s = json.load(open(sys.argv[1]))\n"
            "HfApi().upload_folder(repo_id=s['repo'], repo_type='dataset', folder_path=s['folder'], path_in_repo='.',\n"
            "                      allow_patterns=s['allow'], delete_patterns=s['delete'], commit_message=s['msg'])\n")
    with tempfile.TemporaryDirectory() as td:
        (Path(td) / "spec.json").write_text(json.dumps(spec))
        (Path(td) / "upload.py").write_text(code)
        setup = os.environ.get("SMA_HF_SETUP", "")
        hf_home = os.environ.get("HF_HOME") or str(Path.home() / ".cache" / "huggingface")
        cmd = (f"{setup + '; ' if setup else ''}export HF_HOME={shlex.quote(hf_home)}; "
               f"python3 {shlex.quote(td)}/upload.py {shlex.quote(td)}/spec.json")
        for attempt in range(1, retries + 1):
            rc = subprocess.run(["bash", "-lc", cmd]).returncode
            if rc == 0 or attempt == retries:
                return rc
            print(f"upload failed (attempt {attempt}/{retries}, rc={rc}): retrying in 60 s")
            time.sleep(60)
    return rc


def push(ds: Path, repo: str, message: str | None, yes: bool, extra_delete: list[str]) -> int:
    if not (ds / "results.jsonl").exists():
        raise SystemExit(f"{ds}: no local copy of the dataset (run sma dataset add-study first)")
    up, dele = plan_push(ds, remote_tree(repo), extra_delete)
    if not up and not dele:
        print("nothing to push: the dataset repository already has the local copy's content")
        return 0
    for f in (ds / x for x in up):
        if f.suffix in (".md", ".jsonl", ".json", ".yaml"):
            leak_check(f.read_text(), str(f.relative_to(ds)))
    print(f"to {repo}: upload {len(up)} files, delete {len(dele)}")
    for x in up[:40]:
        print("  +", x)
    if len(up) > 40:
        print(f"  + ... ({len(up) - 40} more)")
    for x in dele[:40]:
        print("  -", x)
    if len(dele) > 40:
        print(f"  - ... ({len(dele) - 40} more)")
    if not yes:
        if not sys.stdin.isatty():
            raise SystemExit("not pushed: no terminal to confirm; add --yes to push")
        if input("push? [y/N] ").strip().lower() != "y":
            print("not pushed")
            return 1
    msg = message or "Update results"
    rc = upload(repo, ds, up, dele, msg, retries=2)
    print("pushed" if rc == 0 else f"push failed (exit code {rc}): nothing or part was committed; run it again")
    return rc
