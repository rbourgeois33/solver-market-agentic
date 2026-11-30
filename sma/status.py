"""Live status of a running campaign, shown by `sma campaign`: is the agent thinking, using a tool, or waiting
on a benchmark run (and is that run's worker job queued, starting or running)?

Sources, all read-only: the agent's transcript (Claude Code stream-json, transcripts/session-NN.jsonl), the
worker queue (queue/requests, queue/heartbeat.json, queue/worker.json) and the journal.
- In a terminal, one line is rewritten in place every few seconds:
    session 1 | waiting on run d05.yaml: running on the GPU (jzxh014) 1m10s | runs 4/100, best 12.3 ms
- In orchestrator.log, one line per run phase (worker queued / starting / running, done), and before each
  run a summary of the agent's work since the previous one (time, tool calls).
"""
from __future__ import annotations

import json
import re
import sys
import threading
import time
from pathlib import Path

RUN_CMD = re.compile(r"(?:^|[;&|]\s*|\s)sma(?:-tools)?\s+run\s+(\S+)")


def _fmt(s: float) -> str:
    s = int(s)
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s" if s >= 60 else f"{s}s"


class Transcript:
    """Incremental reader of one Claude Code stream-json transcript: the tool calls still waiting for a result."""

    def __init__(self, path: Path):
        self.path, self.offset, self.buf = path, 0, ""
        self.pending: dict[str, dict] = {}  # tool_use id -> {name, input, t}
        self.last_result = time.time()       # end of the last tool call: the agent has been thinking since
        self.tool_calls = 0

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

    def event(self, e: dict, now: float | None = None) -> None:
        now = time.time() if now is None else now
        msg = e.get("message") if isinstance(e, dict) else None
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, list):
            return
        for c in content:
            if e.get("type") == "assistant" and c.get("type") == "tool_use":
                self.pending[c["id"]] = {"name": c.get("name", "?"), "input": c.get("input") or {}, "t": now}
                self.tool_calls += 1
            elif e.get("type") == "user" and c.get("type") == "tool_result":
                if self.pending.pop(c.get("tool_use_id"), None) is not None:
                    self.last_result = now

    def activity(self, now: float | None = None) -> tuple[str, str, float]:
        """(kind, detail, since): kind = thinking | tool | run; detail = the tool call or the deck of the run."""
        now = time.time() if now is None else now
        if not self.pending:
            return "thinking", "", self.last_result
        tool = max(self.pending.values(), key=lambda x: x["t"])
        cmd = str(tool["input"].get("command", ""))
        m = RUN_CMD.search(cmd) if tool["name"] == "Bash" else None
        if m:
            return "run", Path(m.group(1).strip("'\"")).name, tool["t"]
        what = tool["input"].get("description") or cmd or tool["input"].get("file_path") or ""
        return "tool", f"{tool['name']}: {' '.join(str(what).split())[:60]}", tool["t"]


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
    """Refreshes the status every `period` seconds while a session runs (see the module docstring)."""

    def __init__(self, campaign, log_file, period: float = 5.0):
        super().__init__(daemon=True)
        self.c, self.log_file, self.period = campaign, log_file, period
        self.tty = sys.stdout.isatty()
        self.stop_evt = threading.Event()
        self.lock = threading.Lock()
        self.session: tuple[int, Transcript] | None = None
        self.run_state: tuple[str, str] | None = None  # (deck, phase) last logged
        self.calls_at_run = 0
        self.since_run = time.time()

    def start_session(self, n: int, transcript: Path) -> None:
        with self.lock:
            self.session = (n, Transcript(transcript))
            self.calls_at_run, self.since_run = 0, time.time()

    def end_session(self) -> None:
        with self.lock:
            self.session = None
        self.clear()

    def clear(self) -> None:
        if self.tty:
            sys.stdout.write("\r\033[K")
            sys.stdout.flush()

    def _log(self, msg: str) -> None:  # orchestrator.log only: the terminal shows the live line
        self.log_file.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n")
        self.log_file.flush()

    def line(self) -> str | None:
        with self.lock:
            if self.session is None:
                return None
            n, tr = self.session
            tr.update()
            kind, detail, since = tr.activity()
            now = time.time()
            if kind == "run":
                phase = worker_phase(self.c.dir / "queue")
                if self.run_state is None:
                    self._log(f"agent: {_fmt(now - self.since_run)} of work since the previous run "
                              f"({tr.tool_calls - self.calls_at_run} tool calls), now running {detail}")
                if self.run_state != (detail, phase):
                    self._log(f"run {detail}: {phase}")
                self.run_state = (detail, phase)
                state = f"waiting on run {detail}: {phase} {_fmt(now - since)}"
            else:
                if self.run_state is not None:
                    self._log(f"run {self.run_state[0]}: done")
                    self.run_state, self.calls_at_run, self.since_run = None, tr.tool_calls, now
                state = (f"agent thinking {_fmt(now - since)}" if kind == "thinking" else
                         f"agent running {detail} {_fmt(now - since)}")
        best = self.c.best()
        best_s = f", best {best['cost'] * 1e3:.2f} ms" if best else ""
        return f"session {n} | {state} | runs {self.c.used()}/{self.c.params['budget']}{best_s}"

    def run(self):
        while not self.stop_evt.wait(self.period):
            try:
                text = self.line()
            except Exception:  # the status must never stop the campaign
                continue
            if text and self.tty:
                sys.stdout.write("\r\033[K" + text[:200])
                sys.stdout.flush()
