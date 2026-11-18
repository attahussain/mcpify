"""Shared fixtures. The embedding model is loaded once per test process."""

import os
from pathlib import Path

import pytest

from mcpify.config import Settings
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


@pytest.fixture(scope="session")
def model_dir() -> Path:
    return _find_model_dir()


@pytest.fixture(scope="session")
def embedder(model_dir: Path) -> Embedder:
    return Embedder(Settings(embedding_model_path=model_dir).embedding_model_path)
