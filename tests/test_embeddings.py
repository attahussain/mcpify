import os
import shutil
import socket
import subprocess
import sys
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


@pytest.fixture
def embedder_local_only(model_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Embedder:
    """A freshly loaded Embedder, built while the network is unreachable.

    The weights are copied to an isolated directory and every default cache location is
    redirected to an empty one, so the only place the model can come from is the explicit path.
    Any socket connection or DNS lookup raises, so an attempted download fails loudly.
    """
    local_model = tmp_path / "model"
    shutil.copytree(model_dir, local_model, ignore=shutil.ignore_patterns(".*"))
    empty_cache = tmp_path / "empty-cache"
    empty_cache.mkdir()
    for var in ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "FASTEMBED_CACHE_PATH"):
        monkeypatch.setenv(var, str(empty_cache))

    def _no_network(*args: object, **kwargs: object) -> None:
        raise OSError("network access is disabled in this test")

    monkeypatch.setattr(socket.socket, "connect", _no_network)
    monkeypatch.setattr(socket, "create_connection", _no_network)
    monkeypatch.setattr(socket, "getaddrinfo", _no_network)
    return Embedder(Settings(embedding_model_path=local_model).embedding_model_path)


def test_embedding_dimension_matches_declared(embedder):
    assert len(embedder.embed_query("hello")) == embedder.dimension


def test_same_text_embeds_identically(embedder):
    assert embedder.embed_query("hello") == embedder.embed_query("hello")


def test_loads_from_local_path_without_network(embedder_local_only):
    assert embedder_local_only.embed_query("x")


def test_dimension_is_384_for_bge_small(embedder):
    assert embedder.dimension == 384


def test_embed_texts_returns_one_plain_float_vector_per_text(embedder):
    vectors = embedder.embed_texts(["alpha", "beta", "gamma"])
    assert len(vectors) == 3
    for vector in vectors:
        assert len(vector) == embedder.dimension
        assert all(type(x) is float for x in vector)


def test_embed_texts_empty_input_returns_empty_list(embedder):
    assert embedder.embed_texts([]) == []


def test_embed_texts_matches_embed_query_for_same_text(embedder):
    assert embedder.embed_texts(["hello"])[0] == pytest.approx(embedder.embed_query("hello"), abs=1e-5)


def test_related_text_is_closer_than_unrelated_text(embedder):
    def dot(a, b):
        return sum(x * y for x, y in zip(a, b))

    query = embedder.embed_query("how do I reset my password")
    related, unrelated = embedder.embed_texts(
        ["Steps to reset a forgotten account password.", "The quarterly cafeteria menu rotation."]
    )
    assert dot(query, related) > dot(query, unrelated)


def test_missing_model_path_raises_instead_of_downloading(tmp_path):
    with pytest.raises(FileNotFoundError):
        Embedder(tmp_path / "does-not-exist")


def test_incomplete_model_directory_raises_instead_of_downloading(tmp_path):
    with pytest.raises(FileNotFoundError):
        Embedder(tmp_path)


def test_network_guard_in_fixture_actually_blocks_connections(embedder_local_only):
    with pytest.raises(OSError, match="network access is disabled"):
        socket.create_connection(("example.com", 443), timeout=1)


def test_importing_embeddings_forces_offline_mode_in_a_fresh_process():
    code = (
        "import os\n"
        "os.environ['HF_HUB_OFFLINE'] = '0'\n"
        "os.environ['TRANSFORMERS_OFFLINE'] = '0'\n"
        "import mcpify.embeddings\n"
        "from huggingface_hub import constants\n"
        "assert os.environ['HF_HUB_OFFLINE'] == '1'\n"
        "assert os.environ['TRANSFORMERS_OFFLINE'] == '1'\n"
        "assert constants.HF_HUB_OFFLINE is True\n"
    )
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    result = subprocess.run(
        [sys.executable, "-W", "error", "-c", code], capture_output=True, text=True, env=env
    )
    assert result.returncode == 0, result.stderr
