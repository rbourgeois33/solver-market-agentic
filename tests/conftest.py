import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest


@pytest.fixture(autouse=True)
def cuda_backend(monkeypatch):
    """The tests' decks use the CUDA spellings (aijcusparse ...): pin the backend, whatever the machine."""
    monkeypatch.setenv("SMA_GPU_BACKEND", "cuda")
    from sma import gpu
    gpu.rules.cache_clear()
    yield
    gpu.rules.cache_clear()
