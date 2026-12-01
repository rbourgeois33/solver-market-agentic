"""solver-market-agentic toolbox."""
import argparse
import os
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent


class HelpFormatter(argparse.RawDescriptionHelpFormatter):
    """--help of every sma command: each option's default is shown as "(default: X)", unless its help text
    already states one (defaults computed at run time, e.g. "default: GPU capacity")."""

    def _get_help_string(self, action):
        h, d = action.help or "", action.default
        if not action.option_strings or "default" in h or d in (None, False, "", argparse.SUPPRESS):
            return h
        d = ",".join(map(str, d)) if isinstance(d, (list, tuple)) else d
        return f"{h} (default: {str(d).replace('%', '%%')})"


def sma_work() -> Path:
    """Root of all generated state (spack, installs, data, campaigns)."""
    w = os.environ.get("SMA_WORK")
    if not w:
        raise SystemExit("SMA_WORK is not set (source machines/<machine>/env.sh)")
    return Path(w)


GPU_BACKENDS = ("cuda", "hip")


def gpu_backend() -> str:
    """GPU runtime of this machine's stack: cuda or hip (SMA_GPU_BACKEND, set by machines/<machine>/env.sh)."""
    b = os.environ.get("SMA_GPU_BACKEND")
    if b not in GPU_BACKENDS:
        raise SystemExit(f"SMA_GPU_BACKEND={b!r}: must be one of {', '.join(GPU_BACKENDS)} (source machines/<machine>/env.sh)")
    return b
