"""Shared fixtures. The embedding model is loaded once per test process."""

import os
from pathlib import Path

import pytest

from mcpify.config import ENV_DATA_DIR, Settings
from mcpify.embeddings import Embedder

ENV_TEST_MODEL_DIR = "MCPIFY_TEST_EMBEDDING_MODEL_DIR"
_HF_SNAPSHOTS = (
    Path.home()
    / ".cache"
    / "huggingface"
    / "hub"
    / "models--Qdrant--bge-small-en-v1.5-onnx-Q"
    / "snapshots"
)


def _find_model_dir() -> Path:
    """Locate the cached bge-small-en-v1.5 ONNX weights without hardcoding a snapshot hash."""
    override = os.environ.get(ENV_TEST_MODEL_DIR)
    if override:
        return Path(override)
    for candidate in sorted(_HF_SNAPSHOTS.glob("*")):
        if (candidate / "model_optimized.onnx").is_file():
            return candidate
    pytest.fail(
        f"bge-small-en-v1.5 ONNX weights not found under {_HF_SNAPSHOTS}; "
        f"set {ENV_TEST_MODEL_DIR} to a directory containing them."
    )


@pytest.fixture(autouse=True)
def _never_the_real_data_dir(tmp_path_factory, monkeypatch) -> None:
    """Point ``MCPIFY_DATA_DIR`` somewhere disposable for every test, as a floor.

    Most tests set it themselves; this is what catches the one that does not. A test in
    ``test_cli_operability.py`` called ``monkeypatch.undo()`` to stop patching ``uuid`` and
    undid the data directory with it -- pytest hands one ``monkeypatch`` instance to the
    whole test -- so the rest of it ran against the developer's real ``~/.mcpify`` and left
    a source behind in it. Without this fixture the next such slip is silent again, and a
    suite that can write to a user's own registry is a suite that eventually will.

    Autouse and function-scoped, so a test that sets its own value simply overrides it.
    """
    monkeypatch.setenv(ENV_DATA_DIR, str(tmp_path_factory.mktemp("mcpify-data")))


@pytest.fixture(scope="session")
def model_dir() -> Path:
    return _find_model_dir()


@pytest.fixture(scope="session")
def embedder(model_dir: Path) -> Embedder:
    return Embedder(Settings(embedding_model_path=model_dir).embedding_model_path)
