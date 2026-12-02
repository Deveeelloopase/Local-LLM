"""Shared fixtures.  Run from the repository root:  python -m pytest tests -q"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for sub in ("local-llm-core", "local-llm-server", "local-llm-client"):
    sys.path.insert(0, str(ROOT / sub))
sys.path.insert(0, str(ROOT / "tests"))


@pytest.fixture(scope="session")
def tiny_gguf(tmp_path_factory):
    """A real (random-weight) GGUF llama.cpp can load.  Set LOCAL_LLM_TEST_GGUF
    to run the engine tests against a real model instead."""
    override = os.environ.get("LOCAL_LLM_TEST_GGUF")
    if override:
        return override
    pytest.importorskip("gguf")
    out = tmp_path_factory.mktemp("models") / "tiny.gguf"
    subprocess.run([sys.executable, str(ROOT / "tests" / "make_tiny_model.py"), str(out)],
                   check=True, capture_output=True)
    return str(out)
