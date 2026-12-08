"""`sma src`: search the installed libraries' sources ($SMA_WORK/share/sma/src) with a capped output, so that
a broad pattern does not flood the agent's context."""
from __future__ import annotations

import subprocess

from . import sma_work
from .deck import LIBS

# source tree prefixes per library (directories under share/sma/src)
_TREES = {"hypre": ("hypre-",), "petsc": ("petsc-",), "muelu": ("trilinos-",)}


def grep(regex: str, lib: str | None = None, max_lines: int = 40, glob: str | None = None) -> str:
    root = sma_work() / "share" / "sma" / "src"
    if not root.is_dir():
        raise SystemExit(f"no sources in {root} (sma build extracts them)")
    libs = [lib] if lib else list(LIBS)
    dirs = [str(d) for d in sorted(root.iterdir()) if d.is_dir() and any(d.name.startswith(p) for l in libs
                                                                         for p in _TREES[l])]
    if not dirs:
        raise SystemExit(f"no source tree for {', '.join(libs)} in {root}")
    cmd = ["grep", "-rnIE", "--exclude-dir=.git", "-m", "20"] + (["--include", glob] if glob else []) + \
          ["-e", regex, *dirs]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        raise SystemExit("search took more than 5 min: narrow it with --lib / --glob")
    hits = [l.replace(str(root) + "/", "", 1) for l in p.stdout.splitlines()]
    hits = [h if len(h) <= 240 else h[:240] + " ..." for h in hits]
    files = len({h.split(":", 1)[0] for h in hits})
    out = hits[:max_lines]
    if len(hits) > max_lines:
        out.append(f"... {len(hits) - max_lines} more matching lines in {files} files (at most 20 per file): "
                   "narrow the regex, --lib or --glob")
    if not hits:
        out.append("no match")
    out.append(f"(paths relative to {root})")
    return "\n".join(out)
