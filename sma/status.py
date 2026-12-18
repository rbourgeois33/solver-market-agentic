"""Live status of a running campaign, shown by `sma campaign`: one line per thing the agent did (a spell of
thinking, a tool call with its full command, a benchmark run with its result), and a live line for what it
is doing now, refreshed twice a second:

    [14:02:05]    6s  thinking
    [14:02:11]    2s  Bash  grep -n converged runs/r0005/lib.log
    [14:02:13] 4m10s  run   sma run decks/d05.yaml --why 'PMIS + ext+i'
                         -> d05.yaml: valid, 12.31 ms, 25 iterations, relres 8.2e-09
    [14:06:23]   12s  thinking  | session 1, runs 6/100, best 12.31 ms          <- live, rewritten in place

Sources, all read-only: the agent's transcript (transcripts/session-NN.jsonl: Claude Code stream-json, or the
events of `codex exec --json`) and the
worker queue files (queue/requests, queue/heartbeat.json, queue/worker.json): no Slurm query. The live line
(terminal only) says what a pending run waits for: worker job queued, starting, running on the GPU.
orchestrator.log gets the finished lines and each phase of each run.
"""
from __future__ import annotations

import json
import re
import os
import shlex
import shutil
import sys
import threading
import time
from pathlib import Path

RUN_CMD = re.compile(r"(?:^|[;&|]\s*|\s)sma(?:-tools)?\s+run\s+((?:[^\s-]\S*\s*)+)")
THINKING_MIN_S = 1.0  # shorter spells between two tool calls are not shown


def _fmt(s: float) -> str:
    s = int(s)
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s" if s >= 60 else f"{s}s"


def _text(content) -> str:
    """Text of a tool_result content (a string or a list of {type: text, text})."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(c.get("text", "") for c in content if isinstance(c, dict))
    return ""


def run_summary(entry: dict) -> str:
    """'d05.yaml: valid, 12.31 ms, 25 iterations' from a journal entry."""
    r = entry.get("result") or {}
    parts = ["valid" if entry.get("valid") else "invalid"]
    if entry.get("valid") and isinstance(entry.get("cost"), (int, float)):
        parts.append(f"{entry['cost'] * 1e3:.2f} ms")
    if "iterations" in r:
        parts.append(f"{r['iterations']} iterations")
    if isinstance(r.get("true_relres"), (int, float)):
        parts.append(f"relres {r['true_relres']:.1e}")
    if r.get("error"):
        parts.append(" ".join(str(r["error"]).split())[:150])
    deck = entry.get("deck_file") or entry.get("id", "?")
    return f"{deck}: " + ", ".join(parts)


def unwrap_shell(cmd: str) -> str:
    """The script of `/bin/bash -lc 'SCRIPT'` (how Codex reports a shell command), else cmd."""
    try:
        argv = shlex.split(cmd)
    except ValueError:
        return cmd
    if len(argv) == 3 and Path(argv[0]).name in ("bash", "sh", "zsh") and argv[1] in ("-lc", "-c"):
        return argv[2]
    return cmd


class Transcript:
    """Incremental reader of one agent transcript (agent "claude": Claude Code stream-json; "codex": `codex exec
    --json` events). `done` collects the finished items (thinking spells, tool calls) in order; `activity()` says
    what is going on now."""

    def __init__(self, path: Path, now: float | None = None, agent: str = "claude"):
        self.agent = agent
        self.path, self.offset, self.buf = path, 0, ""
        self.pending: dict[str, dict] = {}  # tool_use id -> {name, input, t}
        self.last_result = time.time() if now is None else now  # the agent has been thinking since
        self.tool_calls = 0
        self.done: list[dict] = []          # {kind, name, input, start, end, result}

    def update(self) -> None:
        try:
            with open(self.path) as f:
                f.seek(self.offset)
                data = f.read()
                self.offset = f.tell()
        except OSError:
            return
        self.buf += data
        *lines, self.buf = self.buf.split("\n")
        for line in lines:
            try:
                self.event(json.loads(line))
            except (ValueError, KeyError, TypeError, AttributeError):
                continue

    def _thinking_done(self, now: float) -> None:
        if not self.pending and now - self.last_result >= THINKING_MIN_S:
            self.done.append({"kind": "thinking", "start": self.last_result, "end": now})

    def event(self, e: dict, now: float | None = None) -> None:
        now = time.time() if now is None else now
        if self.agent == "codex":
            return self.codex_event(e, now)
        msg = e.get("message") if isinstance(e, dict) else None
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, list):
            return
        for c in content:
            if e.get("type") == "assistant" and c.get("type") == "tool_use":
                self._thinking_done(now)
                self.pending[c["id"]] = {"name": c.get("name", "?"), "input": c.get("input") or {}, "t": now}
                self.tool_calls += 1
            elif e.get("type") == "user" and c.get("type") == "tool_result":
                t = self.pending.pop(c.get("tool_use_id"), None)
                if t is not None:
                    self.done.append({"kind": classify(t)[0], "name": t["name"], "input": t["input"], "start": t["t"],
                                      "end": now, "result": _text(c.get("content"))})
                    if not self.pending:
                        self.last_result = now

    def codex_event(self, e: dict, now: float) -> None:
        """codex-rs/exec/src/exec_events.rs: item.started / item.completed of a command_execution (`command`,
        `aggregated_output`), item.completed of a file_change (`changes[].path`). Thinking = the gaps."""
        if not isinstance(e, dict) or not isinstance(e.get("item"), dict):
            return
        it, kind = e["item"], e.get("type")
        if it.get("type") == "command_execution":
            cmd = unwrap_shell(str(it.get("command", "")))
            if kind == "item.started":
                self._thinking_done(now)
                self.pending[it.get("id")] = {"name": "Bash", "input": {"command": cmd}, "t": now}
                self.tool_calls += 1
            elif kind == "item.completed":
                t = self.pending.pop(it.get("id"), None)
                if t is None:  # never seen starting
                    self._thinking_done(now)
                    t = {"name": "Bash", "input": {"command": cmd}, "t": now}
                    self.tool_calls += 1
                self.done.append({"kind": classify(t)[0], "name": t["name"], "input": t["input"], "start": t["t"],
                                  "end": now, "result": str(it.get("aggregated_output", ""))})
                if not self.pending:
                    self.last_result = now
        elif it.get("type") == "file_change" and kind == "item.completed":
            self._thinking_done(now)
            paths = " ".join(str(c.get("path", "")) for c in it.get("changes") or [] if isinstance(c, dict))
            self.done.append({"kind": "tool", "name": "Edit", "input": {"file_path": paths}, "start": now,
                              "end": now, "result": str(it.get("status", ""))})
            self.tool_calls += 1
            if not self.pending:
                self.last_result = now

    def finish(self, now: float | None = None) -> None:
        """End of the session: the last spell of thinking (the agent's final message) is finished too."""
        self._thinking_done(time.time() if now is None else now)

    def activity(self, now: float | None = None) -> tuple[str, str, float]:
        """(kind, detail, since): kind = thinking | tool | run; detail = the tool call or the deck of the run."""
        if not self.pending:
            return "thinking", "", self.last_result
        tool = max(self.pending.values(), key=lambda x: x["t"])
        kind, detail = classify(tool)
        return kind, detail, tool["t"]


def classify(tool: dict) -> tuple[str, str]:
    """('run', deck file name) for `sma run`, else ('tool', 'Name  full command or path')."""
    cmd = str(tool["input"].get("command", ""))
    m = RUN_CMD.search(cmd) if tool["name"] == "Bash" else None
    if m:  # one or several decks
        decks = [Path(x.strip("'\"")).name for x in m.group(1).split()]
        return "run", decks[0] if len(decks) == 1 else f"{decks[0]} +{len(decks) - 1}"
    what = cmd or tool["input"].get("file_path") or tool["input"].get("pattern") or tool["input"].get("description") or ""
    return "tool", f"{tool['name']}  {str(what).strip()}"


def finished_line(item: dict, clock: str = "%H:%M:%S", runs: list[dict] = ()) -> str:
    """One finished item; a multi-line command keeps its lines, indented under the first one. `runs`: the
    journal entries of the runs this tool call made, one `-> result` line each."""
    head = f"[{time.strftime(clock, time.localtime(item['start']))}] {_fmt(item['end'] - item['start']):>5}  "
    if item["kind"] == "thinking":
        return head + "thinking"
    kind, detail = classify(item)
    if kind == "run":
        detail = "run   " + str(item["input"].get("command", "")).strip()
    first, *rest = detail.splitlines() or [""]
    pad = " " * (len(head) + 2)
    return "\n".join([head + first] + [pad + ln for ln in rest] + [f"{pad}-> {run_summary(e)}" for e in runs])


def worker_phase(queue: Path) -> str:
    """What a pending run waits for, from the queue files (no Slurm query)."""
    pending = any((queue / "requests").glob("*.req")) if (queue / "requests").exists() else False
    try:
        hb = json.loads((queue / "heartbeat.json").read_text())
    except (OSError, ValueError):
        hb = None
    try:
        w = json.loads((queue / "worker.json").read_text())
    except (OSError, ValueError):
        w = None
    if hb and hb.get("state", "").startswith("running"):
        return f"running on the GPU ({hb.get('host', '?')})"
    if not pending:
        return "writing the result"
    if hb is None or hb.get("state") == "exited" or (w and hb.get("time", 0) < w.get("started", 0)):
        return "worker job queued" if w and w.get("mode") == "slurm" else "starting the worker"
    return "worker picking it up"


class StatusLine(threading.Thread):
    """Prints the finished items and refreshes the live line every `period` seconds while a session runs
    (see the module docstring). Everything written to the terminal goes through `emit`/`clear` so that the
    live line and the orchestrator's own messages do not overwrite each other."""

    def __init__(self, campaign, log_file, period: float = 0.5):
        super().__init__(daemon=True)
        self.c, self.log_file, self.period = campaign, log_file, period
        self.tty = sys.stdout.isatty()
        self.stop_evt = threading.Event()
        self.lock = threading.Lock()      # session state
        self.out = threading.Lock()       # terminal
        self.live = False                 # a live line is on screen
        self.session: tuple[int, Transcript] | None = None
        self.run_state: tuple[str, str] | None = None  # (deck, phase) last logged

    def start_session(self, n: int, transcript: Path, agent: str = "claude") -> None:
        with self.lock:
            self.session = (n, Transcript(transcript, agent=agent))

    def end_session(self) -> None:
        with self.lock:
            if self.session is not None:
                tr = self.session[1]
                tr.update()
                tr.finish()
                self._flush(tr)
            self.session, self.run_state = None, None
        self.clear()

    def clear(self) -> None:
        with self.out:
            self._clear()

    def _clear(self) -> None:
        if self.tty and self.live:
            sys.stdout.write("\r\033[K")
            sys.stdout.flush()
        self.live = False

    def emit(self, text: str) -> None:
        """A finished line, printed above the live line (which is redrawn at the next refresh)."""
        with self.out:
            self._clear()
            print(text, flush=True)

    def _log(self, msg: str, t: float | None = None) -> None:  # orchestrator.log only
        self.log_file.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(t))}] {msg}\n")
        self.log_file.flush()

    def _flush(self, tr: Transcript) -> None:
        for item in tr.done:
            runs = [e for e in self.c.journal() if item["start"] - 1 <= e.get("submitted", 0) <= item["end"]] \
                if item["kind"] == "run" else []
            self.emit(finished_line(item, runs=runs))
            self.log_file.write(finished_line(item, "%Y-%m-%d %H:%M:%S", runs) + "\n")
        if tr.done:
            self.log_file.flush()
        tr.done.clear()

    def line(self) -> str | None:
        """Prints what finished since the last call; returns the live line (None between sessions)."""
        with self.lock:
            if self.session is None:
                return None
            n, tr = self.session
            tr.update()
            self._flush(tr)
            kind, detail, since = tr.activity()
            now = time.time()
            if kind == "run":
                phase = worker_phase(self.c.dir / "queue")
                if self.run_state != (detail, phase):
                    self._log(f"run {detail}: {phase}")
                self.run_state = (detail, phase)
                state = f"run   {detail}: {phase}"
            else:
                self.run_state = None
                state = "thinking" if kind == "thinking" else detail
        best = self.c.best()
        best_s = f", best {best['cost'] * 1e3:.2f} ms" if best else ""
        head = f"[{time.strftime('%H:%M:%S', time.localtime(since))}] {_fmt(now - since):>5}  "
        cap = os.environ.get("SMA_SESSION_RUNS_SHOWN")  # set by the orchestrator (sma campaign --session-runs)
        sess = f"session {n} ({self.c.session_runs(n)}/{cap} runs)" if cap and cap != "0" else f"session {n}"
        return f"{head}{' '.join(state.split())}  | {sess}, budget {self.c.used()}/{self.c.params['budget']}{best_s}"

    def run(self):
        while not self.stop_evt.wait(self.period):
            try:
                text = self.line()
            except Exception:  # the status must never stop the campaign
                continue
            if text and self.tty:
                width = shutil.get_terminal_size((120, 24)).columns - 1  # a wrapped line cannot be redrawn
                with self.out:
                    sys.stdout.write("\r\033[K" + (text if len(text) <= width else text[:width - 1] + "…"))
                    sys.stdout.flush()
                    self.live = True
