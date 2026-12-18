"""sma campaign: run an agent on a tuning campaign until it is done.

    sma campaign DIR --system SYSDIR --lib LIB [--budget N --tol T --solves-per-setup K ...]
                     [--agent claude|codex|cmd:TEMPLATE] [--model M] [--effort E] [--mode slurm|local] [--no-exclusive]

1. Creates the campaign, or resumes it if DIR/campaign.json exists: the campaign parameters are then
   those of campaign.json, except --budget, which may be changed (e.g. raised to continue).
2. Writes the agent's prompt (prompts/agent.md, filled in) and its permissions. Claude: DIR/.claude/settings.json
   (sma, read-only commands, Slurm queries (cluster) or nvidia-smi / rocm-smi (local), reading the campaign /
   repo docs / installed libraries and sources, writing only in DIR, never in the record). Codex: a CODEX_HOME
   of its own, $SMA_WORK/codex-home/<campaign>-<hash> (config.toml: sandbox workspace-write = writes only in DIR,
   no network, no web search; rules/sma.rules: sma and the Slurm / GPU queries run outside the sandbox, the
   people-only sma subcommands are forbidden; auth.json linked to the user's). Codex cannot protect the record
   inside DIR from the agent's own shell (warned at start).
3. Runs agent sessions until: DONE file written, budget exhausted (+ final summary), 2 consecutive
   sessions without a new run, or --max-sessions. Transcripts: DIR/transcripts/session-NN.*
4. GPU worker on demand: started when a request is pending and no worker is alive; it exits after
   --idle-timeout without requests. Always stopped at the end, whatever the reason (also Ctrl-C,
   SIGTERM, errors).
   Ctrl-C (or SIGTERM/SIGHUP) in stages: 1st = stop the agent, let the current run finish and journal
   it, then a short summary session (--summary-timeout) and the normal end; 2nd = abandon the current run
   (journaled, not charged) and the summary; 3rd = exit now. A resume journals any run left behind.
5. Final outputs: report.png / report.md, best.yaml, index.md (links to everything).

Agents: "claude" (Claude Code CLI, `claude -p`), "codex" (OpenAI Codex CLI, `codex exec`; written from Codex's
sources and docs, not yet run), or "cmd:TEMPLATE" for any other CLI agent, with {prompt_file}, {workdir},
{model}, {effort} substituted (run through bash, in DIR).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shlex
import shutil
import signal
import string
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

from . import REPO_DIR, HelpFormatter, gpu_backend, slurm, sma_work
from .campaign_state import Campaign, add_campaign_args, given
from .status import StatusLine
from .worker import control

NO_PROGRESS_SESSIONS = 2
SESSION_RUNS = 15  # runs per agent session: the context (re-read at every request) stays short
USAGE_WAIT_JITTER = 300  # s, random extra wait after a usage-limit reset: parallel campaigns do not restart together
IDLE_TIMEOUT = control.IDLE_TIMEOUT
# Claude Code checks shell redirections (> >>) against the Edit rules, but not the output-file ARGUMENTS of a
# command: `sort -o FILE` and `uniq IN OUT` could overwrite the record. Commands that take one are therefore not
# here (they work inside `sma shell`, where the record is read-only).
READ_ONLY_CMDS = ["cd", "pwd", "ls", "cat", "head", "tail", "grep", "wc", "echo", "cut", "tr",
                  "diff", "comm", "column", "nl", "basename", "dirname", "realpath", "stat", "du", "date",
                  "true"]
AGENT_FORBIDDEN = ("campaign", "dataset", "worker start", "worker stop", "catalog", "build", "prepare")


# ------------------------------------------------------------------ permissions
def gpu_smi() -> str:
    """The GPU query tool the agent may run in mode local."""
    return "nvidia-smi" if gpu_backend() == "cuda" else "rocm-smi"


def read_roots(cdir: Path, system: Path) -> list[Path]:
    return [cdir, system, REPO_DIR / "docs", REPO_DIR / "decks", REPO_DIR / "prompts", REPO_DIR / "sma",
            REPO_DIR / "README.md", sma_work() / "share", sma_work() / "install", sma_work() / "view",
            sma_work() / "env" / "build_log.md", sma_work() / "logs"]


def add_dirs(cdir: Path, system: Path) -> list[Path]:
    """Extra working directories given to Claude Code (--add-dir), read-only through the rules: without
    them, `cd <dir>; cat ...` outside the campaign directory is refused as a compound command."""
    return [REPO_DIR] + [r for r in read_roots(cdir, system) if r != cdir and r.is_dir() and REPO_DIR not in r.parents]


def settings(cdir: Path, system: Path, mode: str) -> dict:
    a = lambda p: "/" + str(p)  # Claude Code absolute-path rule prefix: //abs/path
    read_roots_ = read_roots(cdir, system)
    # Plain read-only commands, chainable with ; && | (Claude Code checks each part). Loops (for/while)
    # cannot be allowed by a prefix rule: they go inside `sma shell '...'` (bwrap, writes only in
    # decks/ and work/), as do sed/awk/python/find, which could write anywhere if allowed directly.
    allow = ["Bash(sma:*)"] + [f"Bash({c}:*)" for c in READ_ONLY_CMDS]
    allow += ["Bash(squeue:*)", "Bash(sacct:*)"] if mode == "slurm" else [f"Bash({gpu_smi()}:*)"]
    for r in read_roots_:
        allow.append(f"Read({a(r)})")  # the path itself (e.g. Grep rooted at a directory)
        if r.suffix == "":
            allow.append(f"Read({a(r)}/**)")  # Read rules cover Read, Glob, Grep
    allow.append(f"Edit({a(cdir)}/**)")  # Edit rules cover Edit and Write
    record = ["journal.jsonl", "campaign.json", "runs/**", "queue/**", "transcripts/**", ".claude/**", "note.md"]
    deny = [f"Edit({a(cdir)}/{r})" for r in record]
    deny += [f"Bash(sma {c}:*)" for c in AGENT_FORBIDDEN]
    # auto-memory off: the campaign record (reasoning.md) is the agent's memory, and memory files would be
    # loaded into every request of every session
    return {"permissions": {"allow": allow, "deny": deny, "defaultMode": "dontAsk"}, "autoMemoryEnabled": False}


# Codex (https://github.com/openai/codex): every shell command of the agent runs in Codex's sandbox (bubblewrap on
# Linux); "workspace-write" = writable only in the working directory (DIR) and /tmp, no network. Its sandbox has
# no read-only sub-path, so the record inside DIR is NOT protected from the agent's shell (warned at start). Rules
# (Starlark prefix_rule, codex-rs/execpolicy): "allow" runs a command OUTSIDE the sandbox without asking when
# every segment of it (`a && b | c`) is allowed (codex-rs/core/src/exec_policy.rs), "forbidden" refuses it; the
# strictest matching rule wins. auth.json may be a symlink: Codex writes a refreshed login through it
# (codex-rs/login/src/auth/storage_file.rs, resolve_auth_file).
CODEX_CONFIG = """\
# Written by sma campaign before each session: edits are lost.
approval_policy = "never"
cli_auth_credentials_store = "file"
sandbox_mode = "workspace-write"
web_search = "disabled"

[sandbox_workspace_write]
network_access = false
"""


def codex_home(cdir: Path) -> Path:
    """CODEX_HOME of a campaign: outside DIR, so the sandboxed agent cannot change its own rules."""
    h = hashlib.sha256(str(cdir).encode()).hexdigest()[:8]
    return sma_work() / "codex-home" / f"{cdir.name}-{h}"


def user_codex_home() -> Path:
    return Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")


def codex_rules(mode: str) -> str:
    q = lambda xs: "[" + ", ".join(json.dumps(x) for x in xs) + "]"
    lines = ["# Written by sma campaign before each session: edits are lost.",
             "# sma runs outside the sandbox: it writes the record, starts no job, and `sma shell` uses its own",
             "# bubblewrap (which cannot nest inside Codex's).",
             'prefix_rule(pattern = ["sma"], decision = "allow")',
             '# so that `cd DIR && sma ...` is still all allowed (cd changes nothing)',
             'prefix_rule(pattern = ["cd"], decision = "allow")']
    lines += [f'prefix_rule(pattern = {q(["sma", *c.split()])}, decision = "forbidden", '
              'justification = "only the user runs this")' for c in AGENT_FORBIDDEN]
    tools = ["squeue", "sacct"] if mode == "slurm" else [gpu_smi()]  # network (Slurm) or GPU devices
    lines += [f'prefix_rule(pattern = {q([t])}, decision = "allow")' for t in tools]
    return "\n".join(lines) + "\n"


def write_codex_home(cdir: Path, mode: str) -> Path:
    """The campaign's CODEX_HOME: config.toml, rules/sma.rules, and auth.json linked to the user's login (an
    empty home otherwise: no user config, memories, MCP servers or AGENTS.md)."""
    home = codex_home(cdir)
    (home / "rules").mkdir(parents=True, exist_ok=True)
    (home / "config.toml").write_text(CODEX_CONFIG)
    (home / "rules" / "sma.rules").write_text(codex_rules(mode))
    auth, link = user_codex_home() / "auth.json", home / "auth.json"
    if auth.resolve() != link.resolve() or not link.is_symlink():
        link.unlink(missing_ok=True)
        if auth.exists():
            link.symlink_to(auth)
    return home


# ------------------------------------------------------------------ prompt
def prompt(c: Campaign, mode: str, session: int, session_runs: int = SESSION_RUNS) -> str:
    p = c.params
    sysmeta = json.loads((Path(p["system"]) / "system.json").read_text())
    k = p["solves_per_setup"]
    objective = ("t_solve (time of one solve; setup is free)" if k == 0 else
                 f"(t_setup_eff + {k} t_solve) / {k}: time per solve when one setup serves {k} solves "
                 "(t_setup_eff = setup + what the library defers to the first solve after it)")
    lim = p.get("mem_limit_bytes")
    extra = ("| `squeue --me`, `sacct` | the Slurm queue (the worker is a Slurm job) |" if mode == "slurm" else
             f"| `{gpu_smi()}` | the GPU |")
    note = "" if session == 1 else (
        f"\n**This is session {session}: you were relaunched.** Read `reasoning.md` and `sma status` "
        "first, then continue. If you were already done, write the final summary and `DONE`.")
    user_note = c.dir / "note.md"  # sma campaign --note
    if user_note.exists() and user_note.read_text().strip():
        note += "\n\n## Note from the user\n" + user_note.read_text().strip() + "\n"
    proj = sysmeta.get("rhs_projection")
    rhs_note = ("- **The right-hand side was projected at prepare time**: A is singular (constant null space) and the "
                f"given b had a constant component of {proj['floor_before']:.2e}*||b||, which no solver can remove. "
                "`b.vec` is b - mean(b) (original in `b.orig.vec`); validity is measured against it. See "
                "`sma doc \"Singular systems\"` for solver advice.\n" if proj else "")
    t = string.Template((REPO_DIR / "prompts" / "agent.md").read_text())
    return t.substitute(
        budget=p["budget"], campaign=c.dir, system=p["system"], nrows=sysmeta.get("nrows"), nnz=sysmeta.get("nnz"),
        tol=f"{p['tol']:g}", mem_limit=f"{lim / 2**30:.1f} GiB" if lim else "the GPU capacity",
        objective=objective, lib=", ".join(c.libs()), krylov=", ".join(p["krylov"]), amg=", ".join(p["amg"]),
        setup_repeats=p["setup_repeats"], solve_repeats=p["solve_repeats"], warmup=p.get("warmup", 1), extra_tools=extra,
        session_runs=session_runs,
        repo=REPO_DIR, share=sma_work() / "share" / "sma", session_note=note,
        rhs_note=string.Template(rhs_note).safe_substitute(repo=REPO_DIR),
        setup_rule=("The setup is not measured here (k = 0): setup work on the host is allowed." if k == 0 else
                    "The setup is measured (k > 0), so it must run on the GPU too: host setup options are "
                    "refused, library defaults included (e.g. MueLu's default \"serial\" aggregation coloring)."))


# ------------------------------------------------------------------ agents
def agent_cmd(agent: str, model: str | None, prompt_file: Path, settings_file: Path, cdir: Path,
              extra_dirs: list[Path] = (), effort: str | None = None) -> list[str]:
    if agent == "claude":
        cmd = ["claude", "-p", prompt_file.read_text(), "--permission-mode", "dontAsk",
               "--settings", str(settings_file), "--setting-sources", "", "--strict-mcp-config",
               *[x for d in extra_dirs for x in ("--add-dir", str(d))],
               "--tools", "Bash,Read,Write,Edit,Glob,Grep", "--disable-slash-commands",
               "--output-format", "stream-json", "--verbose"]
        return cmd + (["--model", model] if model else []) + (["--effort", effort] if effort else [])
    if agent == "codex":  # no --add-dir: in Codex it adds WRITABLE roots (the sandbox reads everything)
        cmd = ["codex", "exec", "--json", "--skip-git-repo-check", "--ephemeral", "--sandbox", "workspace-write",
               "-C", str(cdir)]
        cmd += (["--model", model] if model else []) + (["--effort", effort] if effort else [])
        return cmd + [prompt_file.read_text()]
    if agent.startswith("cmd:"):
        tpl = agent[4:].format(prompt_file=shlex.quote(str(prompt_file)), workdir=shlex.quote(str(cdir)),
                               model=shlex.quote(model or ""), effort=shlex.quote(effort or ""))
        return ["bash", "-c", tpl]
    raise SystemExit(f"unknown agent {agent!r} (claude | codex | cmd:TEMPLATE)")


NOT_LOGGED_IN = {
    "claude": "Claude Code is not logged in on this node: run `claude`, then `/login` (check: `claude auth status`)",
    "codex": "Codex is not logged in on this node: run `codex login --device-auth` (or `codex login --with-api-key`, "
             "or set CODEX_API_KEY); check: `codex login status`"}
AUTH_ERROR = re.compile(r"log ?in|logged in|auth|credential|api key|token", re.I)


def check_claude() -> None:
    """Before the first session: Claude Code is installed and logged in (`claude auth status`, no API call)."""
    if not shutil.which("claude"):
        raise SystemExit("claude (Claude Code) not found in PATH: install it (README, Requirements)")
    try:
        out = subprocess.run(["claude", "auth", "status"], capture_output=True, text=True, timeout=60).stdout
        logged_in = json.loads(out).get("loggedIn")
    except (subprocess.TimeoutExpired, ValueError, AttributeError) as e:
        print(f"WARNING: could not read `claude auth status` ({e!r}); starting anyway", flush=True)
        return
    if not logged_in:
        raise SystemExit(NOT_LOGGED_IN["claude"])


def check_codex(home: Path) -> None:
    """Before the first session: Codex is installed and logged in (`codex login status` with the campaign's
    CODEX_HOME, whose auth.json is the user's; exit 0 = logged in). CODEX_API_KEY needs no login."""
    if not shutil.which("codex"):
        raise SystemExit("codex (Codex CLI) not found in PATH: install it (README, Requirements)")
    if os.environ.get("CODEX_API_KEY"):
        return
    if not (home / "auth.json").exists():
        raise SystemExit(f"no Codex login file {user_codex_home() / 'auth.json'}: log in with file storage "
                         "(`cli_auth_credentials_store = \"file\"`, Codex's default; "
                         "a keyring login is not visible to sma), or set CODEX_API_KEY. " + NOT_LOGGED_IN["codex"])
    try:
        rc = subprocess.run(["codex", "login", "status"], capture_output=True, text=True, timeout=60,
                            env=dict(os.environ, CODEX_HOME=str(home))).returncode
    except subprocess.TimeoutExpired as e:
        print(f"WARNING: could not read `codex login status` ({e!r}); starting anyway", flush=True)
        return
    if rc != 0:
        raise SystemExit(NOT_LOGGED_IN["codex"])


def _events(transcript: Path) -> list[dict]:
    try:
        lines = transcript.read_text(errors="replace").splitlines()
    except OSError:
        return []
    out = []
    for line in lines:
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if isinstance(d, dict):
            out.append(d)
    return out


def codex_error(transcript: Path) -> str | None:
    """The error a Codex session ended with: the last `turn.failed` / `error` event of `codex exec --json`
    (codex-rs/exec/src/exec_events.rs) with no completed turn after it, else None."""
    err = None
    for d in _events(transcript):
        if d.get("type") == "turn.failed":
            err = str((d.get("error") or {}).get("message") or "error")
        elif d.get("type") == "error":
            err = str(d.get("message") or "error")
        elif d.get("type") == "turn.completed":
            err = None
    return err


def session_error(transcript: Path, agent: str = "claude") -> str | None:
    """The error a session ended with, else None. Claude Code: its `result` line has is_error."""
    if agent == "codex":
        return codex_error(transcript)
    if agent != "claude":
        return None
    try:
        lines = transcript.read_text(errors="replace").splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if d.get("type") == "result":
            return str(d.get("result") or d.get("api_error") or "error") if d.get("is_error") else None
    return None


# Codex's message (codex-rs/protocol/src/error.rs, UsageLimitReachedError): "You've hit your usage limit. ...
# try again at 3:04 PM." (local time, today) or "... try again at Dec 19th, 2026 3:04 PM.", else "try again later."
CODEX_USAGE_LIMIT = re.compile(r"hit your usage limit", re.I)
CODEX_RETRY_AT = re.compile(r"try again at ((?:[A-Z][a-z]{2} \d{1,2}(?:st|nd|rd|th), \d{4} )?\d{1,2}:\d{2} [AP]M)")


def codex_reset(message: str, now: datetime | None = None) -> float:
    """The reset time (epoch seconds) of a Codex usage-limit message; in an hour when it gives none."""
    now = now or datetime.now()
    m = CODEX_RETRY_AT.search(message)
    if m:
        txt = re.sub(r"(\d)(st|nd|rd|th),", r"\1,", m.group(1))
        try:
            if "," in txt:
                return datetime.strptime(txt, "%b %d, %Y %I:%M %p").timestamp()
            t = datetime.combine(now.date(), datetime.strptime(txt, "%I:%M %p").time())
            return (t + timedelta(days=1) if t < now - timedelta(minutes=5) else t).timestamp()
        except ValueError:
            pass
    return now.timestamp() + 3600


def usage_limit_reset(transcript: Path, agent: str = "claude") -> float | None:
    """When the session ended on the plan's usage limit: the reset time (epoch seconds), else None."""
    if agent == "codex":
        err = codex_error(transcript)
        return codex_reset(err) if err and CODEX_USAGE_LIMIT.search(err) else None
    if agent != "claude":
        return None
    try:
        lines = transcript.read_text(errors="replace").splitlines()
    except OSError:
        return None
    reached, reset = False, None
    for line in lines:
        try:
            d = json.loads(line)
        except ValueError:
            continue
        info = (d.get("api_error_params") or {}).get("rate_limit_info") or {} if isinstance(d, dict) else {}
        if info.get("resetsAt"):
            reset = float(info["resetsAt"])
        if d.get("type") == "result":  # the session's end: did it end on the usage limit?
            reached = d.get("api_error") == "usage_limit_reached"
    if not reached:
        return None
    return reset if reset else time.time() + 3600


# ------------------------------------------------------------------ worker on demand
class WorkerKeeper(threading.Thread):
    """Starts a worker when a request is pending and none is alive."""

    def __init__(self, c: Campaign, mode: str, time_limit: str, idle: int, exclusive: bool, log):
        super().__init__(daemon=True)
        self.c, self.mode, self.time_limit, self.idle, self.exclusive = c, mode, time_limit, idle, exclusive
        self.log, self.stop_evt = log, threading.Event()

    def alive(self) -> bool:
        st = control.status(self.c.dir)
        w, hb = st.get("worker"), st.get("heartbeat")
        if not w or (hb and hb.get("state") == "exited"):
            return False
        if w["mode"] == "slurm":
            return st.get("slurm_state", "not in queue") != "not in queue"
        try:
            os.kill(w["pid"], 0)
            return True
        except ProcessLookupError:
            return False

    def run(self):
        reqs = self.c.dir / "queue" / "requests"
        while not self.stop_evt.wait(15):
            try:
                if reqs.exists() and any(reqs.glob("*.req")) and not self.alive():
                    info = control.start(self.c.dir, self.c.params["system"], self.mode, self.time_limit,
                                         self.idle, self.exclusive)
                    self.log(f"worker started: {info}")
            except BaseException as e:  # keep the keeper alive; the request then times out as infra error
                self.log(f"worker start failed: {e}")


# ------------------------------------------------------------------ final outputs
def finalize(c: Campaign, end_reason: str, sessions: list[dict], log) -> None:
    from .report import report
    try:
        report(str(c.dir))
    except Exception as e:
        log(f"report failed: {e}")
    best = c.best()
    if best:
        (c.dir / "best.yaml").write_text((c.dir / "runs" / best["id"] / "deck.yaml").read_text())
    j = c.journal()
    lines = [f"# Campaign {c.dir.name}", "",
             f"- system: `{c.params['system']}`; tolerance {c.params['tol']:g} (true relative residual); "
             f"solves per setup k = {c.params['solves_per_setup']}",
             f"- budget {c.params['budget']}, used {c.used()}, valid {sum(e['valid'] for e in j)}",
             f"- end: {end_reason}; sessions: {len(sessions)}", ""]
    if best:
        r = best["result"]
        lines += ["## Best configuration", "",
                  f"`best.yaml` (run `{best['id']}`, {best['deck']['lib']}): cost {best['cost'] * 1e3:.2f} ms, "
                  f"{r.get('iterations')} iterations, setup {r.get('t_setup_eff', r.get('t_setup_median', 0)) * 1e3:.1f} ms, "
                  f"solve {r.get('t_solve_median', 0) * 1e3:.2f} ms", "", f"> {best.get('why', '')}", ""]
    lines += ["## Files", "",
              "| what | where |", "|---|---|",
              "| performance evolution (log) | [report.png](report.png) |",
              "| ranked table, failures, every configuration | [report.md](report.md) |",
              "| the agent's reasoning and final summary | [reasoning.md](reasoning.md) |",
              "| early-stop reason | [DONE](DONE) |" if (c.dir / "DONE").exists() else "| early-stop reason | (none) |",
              "| build suggestions | [suggestions.md](suggestions.md) |" if (c.dir / "suggestions.md").exists()
              else "| build suggestions | (none) |",
              "| every configuration: deck, native inputs, full result | `runs/<id>/` (ids in report.md) |",
              "| raw record | [journal.jsonl](journal.jsonl) |",
              "| agent transcripts | `transcripts/` |", "",
              "## Sessions", "", "| # | start | duration (min) | exit code | new runs | ended by |", "|---|---|---|---|---|---|"]
    lines += [f"| {s['n']} | {time.strftime('%Y-%m-%d %H:%M', time.localtime(s['start']))} | "
              f"{(s['end'] - s['start']) / 60:.1f} | {s['rc']} | {s['new_runs']} | {s.get('reason', '')} |"
              for s in sessions]
    (c.dir / "index.md").write_text("\n".join(lines) + "\n")
    log(f"final outputs: {c.dir / 'index.md'}")


# ------------------------------------------------------------------ staged Ctrl-C
class Stopper:
    """Ctrl-C / SIGTERM / SIGHUP, in stages. 1: stop the agent, let the current run finish and journal it, then
    a summary session and the normal end. 2: abandon the current run (not charged), skip the summary, fast
    cleanup. 3: exit now. The handler only counts (it never raises), so no cleanup step is cut in half; it
    writes with os.write, as the terminal lock may be held by the interrupted code."""

    MSG = {1: "stop requested: finishing the current run, then the agent's summary (Ctrl-C again: abandon)",
           2: "abandoning the current run and the summary, cleaning up (Ctrl-C again: exit now)"}

    def __init__(self, cdir: Path):
        self.cdir, self.level, self.signum, self.evt = cdir, 0, None, threading.Event()

    def install(self) -> None:
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, self.handle)

    def handle(self, signum, _frame) -> None:
        self.level += 1
        self.signum = signum
        self.evt.set()
        if self.level < 3:
            os.write(2, f"\r\033[K*** {self.MSG[self.level]}\n".encode())
            return
        os.write(2, b"\r\033[K*** exiting now: the worker may still be queued or running (squeue --me); "
                    b"the next `sma campaign DIR` recovers the campaign\n")
        for f in ("ORCHESTRATED", "CLOSED"):
            try:
                (self.cdir / "queue" / f).unlink()
            except OSError:
                pass
        os._exit(130)


def kill_group(p: subprocess.Popen, grace: float = 10) -> None:
    """Stops a process started with start_new_session=True and all its children."""
    if p.poll() is not None:
        return
    try:
        os.killpg(p.pid, signal.SIGTERM)
        p.wait(timeout=grace)
    except Exception:
        try:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait(timeout=grace)
        except Exception:
            pass


def recover(c: Campaign, log) -> None:
    """Runs submitted but never journaled (campaign killed while they ran): journaled now, with their result if
    one was written, else as interrupted (not charged). Their requests are withdrawn."""
    (c.dir / "queue" / "CLOSED").unlink(missing_ok=True)
    for rid in c.pending_runs():
        e = c.abandon(rid, "interrupted before completion (found at resume)")
        log(f"recovered run {rid}: {'journaled with its result' if e.get('charged', True) else 'not charged'}")


INTERRUPTED_NOTE = ("\n**The user interrupted the campaign.** Do not run anything (runs are refused now): read "
                    "`reasoning.md` and `sma status`, append a short final summary to `reasoning.md` (what was "
                    "tried, the best configuration, what you would try next), and stop.\n")


# ------------------------------------------------------------------ main loop
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="sma campaign", description=__doc__, formatter_class=HelpFormatter)
    ap.add_argument("dir", help="campaign directory (created, or resumed if it holds campaign.json)")
    add_campaign_args(ap)
    ap.add_argument("--agent", default="claude", help="claude (Claude Code CLI) | codex (OpenAI Codex CLI) | cmd:TEMPLATE")
    ap.add_argument("--model", default=None, help="model passed to the agent (default: the agent's default)")
    ap.add_argument("--effort", default=None, choices=["low", "medium", "high", "xhigh", "max"],
                    help="reasoning effort passed to the agent (default: the agent's default)")
    ap.add_argument("--mode", choices=["slurm", "local"], default="slurm",
                    help="slurm: the GPU worker is a Slurm job; local: a process on this machine")
    ap.add_argument("--no-exclusive", action="store_true",
                    help="worker on a shared GPU node: cheaper, noisier timings (tests)")
    ap.add_argument("--worker-time", default="02:00:00", help="Slurm time limit of each worker job")
    ap.add_argument("--idle-timeout", type=int, default=IDLE_TIMEOUT,
                    help="the worker exits after this many idle seconds")
    ap.add_argument("--note", help="text added to the agent's prompt in every session (e.g. a target to beat); "
                                   "saved in DIR/note.md, so a resume keeps it")
    ap.add_argument("--max-sessions", type=int, default=60, help="max agent sessions")
    ap.add_argument("--session-runs", type=int, default=SESSION_RUNS,
                    help="runs per agent session: past it `sma run` refuses and the agent is relaunched in a fresh "
                         "session (shorter context, fewer tokens); 0 = no cap")
    ap.add_argument("--summary-timeout", type=int, default=600,
                    help="after a Ctrl-C: max seconds of the agent's summary session (0 = no summary session)")
    ap.add_argument("--no-agent", action="store_true",
                    help="only create the campaign (or update its budget) and exit: run decks by hand with "
                         "`sma worker start` and `sma run`")
    a = ap.parse_args(argv)

    cdir = Path(a.dir).resolve()
    if a.mode == "slurm" and not a.no_agent:
        slurm.machine_script("gpu")  # fails early without a machine profile
    if not (cdir / "campaign.json").exists():
        Campaign.init(cdir, a)
    else:  # resume: campaign.json holds the parameters
        p = json.loads((cdir / "campaign.json").read_text())
        ignored = [o for o in given(a) if o not in ("--budget", "--system")]
        if a.system and Path(a.system).resolve() != Path(p["system"]):
            ignored.append("--system")
        if ignored:
            print(f"resuming {cdir}: {', '.join(ignored)} ignored (parameters fixed in campaign.json)")
        if a.budget is not None and a.budget != p["budget"]:
            print(f"budget changed: {p['budget']} -> {a.budget}")
            p["budget_history"] = p.get("budget_history", []) + [{"time": time.time(), "from": p["budget"]}]
            p["budget"] = a.budget
            (cdir / "campaign.json").write_text(json.dumps(p, indent=2) + "\n")
    c = Campaign(cdir)
    os.environ["SMA_SESSION_RUNS_SHOWN"] = str(max(0, a.session_runs))  # for the live status line
    if a.no_agent:
        print(f"campaign ready: {cdir} (budget {c.params['budget']}, used {c.used()})")
        return 0
    if a.agent not in ("claude", "codex") and not a.agent.startswith("cmd:"):
        raise SystemExit(f"unknown agent {a.agent!r} (claude | codex | cmd:TEMPLATE)")
    if a.agent == "claude":
        check_claude()
    elif a.agent == "codex":
        check_codex(write_codex_home(cdir, a.mode))
    if a.note is not None:
        (cdir / "note.md").write_text(a.note.strip() + "\n")
    system = Path(c.params["system"])

    (cdir / ".claude").mkdir(exist_ok=True)
    sfile = cdir / ".claude" / "settings.json"
    sfile.write_text(json.dumps(settings(cdir, system, a.mode), indent=2) + "\n")
    tdir = cdir / "transcripts"
    tdir.mkdir(exist_ok=True)
    olog = open(cdir / "orchestrator.log", "a")

    status = StatusLine(c, olog)

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        status.emit(line)  # above the live status line
        olog.write(line + "\n")
        olog.flush()

    # Claude Code: no auto-memory (reasoning.md is the memory); 5-minute prompt-cache writes instead of 1-hour
    # ones (requests come every few seconds; a 1-hour write costs 2x input, a 5-minute one 1.25x)
    env = dict(os.environ, SMA_CAMPAIGN=str(cdir), SMA_WORK=str(sma_work()),
               PATH=f"{REPO_DIR / 'bin'}:{os.environ.get('PATH', '')}",
               CLAUDE_CODE_DISABLE_AUTO_MEMORY="1", FORCE_PROMPT_CACHING_5M="1")
    env.pop("SMA_ALLOW_REBUILD", None)
    keeper = WorkerKeeper(c, a.mode, a.worker_time, a.idle_timeout, not a.no_exclusive, log)

    stopper = Stopper(cdir)
    stopper.install()

    sessions, end_reason, idle_sessions = [], "max sessions reached", 0
    first = 1 + len(list(tdir.glob("session-*.prompt.md")))
    next_n = first

    def run_session(n: int, text: str, kill_level: int, deadline: float | None = None) -> dict:
        """One agent session; stopped when the Ctrl-C stage reaches `kill_level` or at `deadline`."""
        pfile = tdir / f"session-{n:02d}.prompt.md"
        pfile.write_text(text)
        before = c.used()
        s = {"n": n, "start": time.time()}
        senv = dict(env, SMA_SESSION=str(n), SMA_SESSION_CAP=str(max(0, a.session_runs)))
        if a.agent == "codex":  # rewritten every session: config and rules as sma wrote them
            senv["CODEX_HOME"] = str(write_codex_home(cdir, a.mode))
        with open(tdir / f"session-{n:02d}.jsonl", "w") as out, open(tdir / f"session-{n:02d}.err", "w") as err:
            p = subprocess.Popen(agent_cmd(a.agent, a.model, pfile, sfile, cdir, add_dirs(cdir, system), a.effort), cwd=cdir,
                                 env=senv, stdout=out, stderr=err, stdin=subprocess.DEVNULL, start_new_session=True)
            if a.agent in ("claude", "codex"):  # the status reads the agent's transcript
                status.start_session(n, tdir / f"session-{n:02d}.jsonl", a.agent)
            try:
                while p.poll() is None:
                    if stopper.level >= kill_level or (deadline and time.time() > deadline):
                        kill_group(p)
                        break
                    stopper.evt.wait(0.5)
            finally:
                kill_group(p)
                status.end_session()
            s["rc"] = p.returncode
        s["end"], s["new_runs"] = time.time(), c.used() - before
        s["session_runs"] = c.session_runs(n)
        return s

    def record_session(s: dict) -> None:
        with open(cdir / "sessions.jsonl", "a") as f:
            f.write(json.dumps(s) + "\n")

    def banner(msg: str) -> None:
        """Restarts are visible: in the terminal / launch log and orchestrator.log."""
        log("=" * 12 + f" {msg} " + "=" * 12)

    def shutdown(interrupted: bool) -> None:
        """Ends the campaign whatever the reason; each step runs even if an earlier one failed."""
        q = cdir / "queue"
        q.mkdir(exist_ok=True)
        (q / "CLOSED").touch()  # `sma run` refuses new runs from now on
        try:  # runs whose `sma run` was killed with the agent: wait for them (stage 1) or abandon them (stage 2)
            for rid in c.pending_runs():
                res = None
                if stopper.level < 2:
                    log(f"waiting for run {rid} ({c.inflight(rid)}); Ctrl-C again to abandon it")
                    res = c.wait(rid, c.pending_timeout(rid), stop=lambda: stopper.level >= 2)
                e = c.abandon(rid, "abandoned by user (Ctrl-C)") if res is None else c.record(rid, res)
                log(f"run {rid}: " + ("abandoned, not charged" if res is None else
                                      f"journaled ({'valid' if e['valid'] else 'not valid'})"))
        except Exception as e:
            log(f"pending runs: {e}")
        if interrupted and stopper.level < 2 and a.summary_timeout > 0:
            try:
                log(f"session {next_n}: summary after the interruption (max {a.summary_timeout} s; "
                    "Ctrl-C again to skip)")
                s = run_session(next_n, prompt(c, a.mode, next_n, a.session_runs) + INTERRUPTED_NOTE, kill_level=2,
                                deadline=time.time() + a.summary_timeout)
                s["summary_only"] = True
                sessions.append(s)
                log(f"session {next_n} end: rc {s['rc']}")
            except Exception as e:
                log(f"summary session failed: {e}")
        keeper.stop_evt.set()
        status.stop_evt.set()
        status.end_session()
        (q / "ORCHESTRATED").unlink(missing_ok=True)
        try:
            log(f"worker stop: {control.stop(cdir, grace=60 if stopper.level < 2 else 5)}")
        except BaseException as e:
            log(f"worker stop failed: {e} -- check squeue/scancel by hand")
        (q / "CLOSED").unlink(missing_ok=True)
        try:
            finalize(c, end_reason, sessions, log)
        except Exception as e:
            log(f"finalize failed: {e}")
        log(f"end: {end_reason}")

    (cdir / "queue").mkdir(exist_ok=True)
    recover(c, log)
    (cdir / "queue" / "ORCHESTRATED").touch()
    keeper.start()
    status.start()
    log(f"campaign {cdir}: agent {a.agent} model {a.model} effort {a.effort} mode {a.mode} budget {c.params['budget']}, "
        f"used {c.used()}")
    if a.agent == "codex":
        log("WARNING: Codex's sandbox confines the agent's writes to the campaign directory but cannot make the record "
            "inside it read-only: the agent's own shell could edit journal.jsonl, runs/ or queue/ (sma's writes are "
            f"not affected). Codex config: {codex_home(cdir)}")
    elif a.agent != "claude":
        log("WARNING: the agent's permissions (.claude/settings.json: read-only record, allowed commands) are "
            "Claude Code settings; a cmd: agent runs with your full user rights and could edit the record")
    interrupted = False
    try:
        for n in range(first, first + a.max_sessions):
            if stopper.level:
                break
            if (cdir / "DONE").exists():
                end_reason = "agent wrote DONE"
                break
            summary_only = c.remaining() <= 0
            text = prompt(c, a.mode, n, a.session_runs)
            if summary_only:
                text += ("\n**The budget is exhausted.** Do not run anything: write the final summary in "
                         "`reasoning.md` and stop.\n")
            banner(f"{cdir.name}: session {n} starts (budget used {c.used()}/{c.params['budget']}"
                   + (f", at most {a.session_runs} runs in this session" if a.session_runs > 0 else "") + ")")
            s = run_session(n, text, kill_level=1)
            s["summary_only"] = summary_only
            next_n = n + 1
            sessions.append(s)
            reset = usage_limit_reset(tdir / f"session-{n:02d}.jsonl", a.agent)
            capped = a.session_runs > 0 and s["session_runs"] >= a.session_runs
            s["reason"] = ("usage limit" if reset else f"session cap ({a.session_runs} runs)" if capped
                           else "agent exited")
            record_session(s)
            log(f"session {n} end: rc {s['rc']}, {s['new_runs']} new runs, used {c.used()}/{c.params['budget']}")
            if stopper.level:
                break
            err = session_error(tdir / f"session-{n:02d}.jsonl", a.agent)
            if err and not reset:
                log(f"agent error: {err}")
                if AUTH_ERROR.search(err):
                    end_reason = f"agent not logged in or not authorized ({err}): {NOT_LOGGED_IN[a.agent]}"
                    break
            if summary_only:
                end_reason = "budget exhausted"
                break
            if reset:  # wait for the plan's usage limit to reset, then relaunch (not an idle session)
                until = reset + random.uniform(60, USAGE_WAIT_JITTER)
                banner(f"{cdir.name}: session {n} ended: usage limit reached; waiting until "
                       f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(until))}, then session {n + 1} "
                       "(Ctrl-C to stop)")
                while time.time() < until and not stopper.level:
                    stopper.evt.wait(min(60.0, max(0.0, until - time.time())))
                if stopper.level:
                    break
                continue
            if (cdir / "DONE").exists():
                end_reason = "agent wrote DONE"
                break
            if capped and c.remaining() > 0:
                banner(f"{cdir.name}: session {n} ended: session cap ({s['session_runs']}/{a.session_runs} runs); "
                       f"relaunching as session {n + 1} from reasoning.md (budget left {c.remaining()})")
            idle_sessions = idle_sessions + 1 if s["new_runs"] == 0 else 0
            if (cdir / "DONE").exists():
                end_reason = "agent wrote DONE"
                break
            if idle_sessions >= NO_PROGRESS_SESSIONS:
                end_reason = f"{NO_PROGRESS_SESSIONS} consecutive sessions without a new run"
                break
            if c.remaining() <= 0 and "Final summary" in (cdir / "reasoning.md").read_text():
                end_reason = "budget exhausted"
                break
    except Exception as e:
        end_reason = f"error: {e!r}"
        log(end_reason)
    finally:
        if stopper.level:
            interrupted = True
            end_reason = f"interrupted by user (signal {stopper.signum})"
            log(end_reason)
        shutdown(interrupted)
    return 0


if __name__ == "__main__":
    sys.exit(main())
