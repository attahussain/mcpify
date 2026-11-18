import os
import shutil
import socket
import subprocess
import sys
import time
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


class NetworkGuard:
    """Records every attempt to reach the network and makes each one fail."""

    def __init__(self) -> None:
        self.attempts: list[str] = []


# Every way the socket module can start a connection, send to a peer, or resolve a name.
# (name, owner): owner is "class" for socket.socket methods, "module" for socket functions.
_GUARDED_SOCKET_CALLS = (
    ("connect", "class"),
    ("connect_ex", "class"),
    ("sendto", "class"),
    ("create_connection", "module"),
    ("getaddrinfo", "module"),
    ("gethostbyname", "module"),
    ("gethostbyname_ex", "module"),
)


@pytest.fixture(autouse=True)
def network_guard(monkeypatch: pytest.MonkeyPatch) -> NetworkGuard:
    guard = NetworkGuard()

    def make_blocker(name: str):
        def blocked(*args: object, **kwargs: object) -> None:
            guard.attempts.append(name)
            raise OSError("network access is disabled in this test")

        return blocked

    for name, owner in _GUARDED_SOCKET_CALLS:
        target = socket.socket if owner == "class" else socket
        monkeypatch.setattr(target, name, make_blocker(name))
    return guard


@pytest.fixture
def embedder_local_only(
    model_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, network_guard: NetworkGuard
) -> Embedder:
    """A freshly loaded Embedder, built while the network is unreachable.

    The weights are copied to an isolated directory and every default cache location is
    redirected to an empty one, so the only place the model can come from is the explicit path.
    The autouse ``network_guard`` records and blocks every network attempt; this fixture requires
    zero attempts both after loading and (at teardown) after whatever the test did with it.
    """
    local_model = tmp_path / "model"
    shutil.copytree(model_dir, local_model, ignore=shutil.ignore_patterns(".*"))
    empty_cache = tmp_path / "empty-cache"
    empty_cache.mkdir()
    for var in ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "FASTEMBED_CACHE_PATH"):
        monkeypatch.setenv(var, str(empty_cache))

    loaded = Embedder(Settings(embedding_model_path=local_model).embedding_model_path)
    assert network_guard.attempts == [], "loading the model attempted network access"
    yield loaded
    assert network_guard.attempts == [], "using the model attempted network access"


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


def test_local_load_and_embedding_make_zero_network_attempts(embedder_local_only, network_guard):
    embedder_local_only.embed_texts(["alpha", "beta"])
    embedder_local_only.embed_query("x")
    assert network_guard.attempts == []


@pytest.mark.filterwarnings("ignore:Cannot enable progress bars:UserWarning")
def test_negative_control_loading_by_name_does_attempt_the_network(
    tmp_path, monkeypatch, network_guard
):
    """Proves the guard would catch fastembed's real download path.

    With offline mode undone (env vars and the huggingface_hub constant, which was frozen to True
    when mcpify.embeddings was imported) and an empty cache, loading the model *by name* must try
    to reach Hugging Face. If this stops failing, the zero-attempt assertions above prove nothing.
    """
    import huggingface_hub.constants as hf_constants
    from fastembed import TextEmbedding

    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "0")
    monkeypatch.setattr(hf_constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setattr(time, "sleep", lambda seconds: None)  # skip fastembed's retry backoff

    with pytest.raises(Exception):
        TextEmbedding("BAAI/bge-small-en-v1.5", cache_dir=str(tmp_path / "fastembed"), local_files_only=False)
    assert network_guard.attempts, "download path made no network attempt; the guard is not effective"


@pytest.mark.parametrize(
    "name,owner",
    [
        ("connect", "class"),
        ("connect_ex", "class"),
        ("sendto", "class"),
        ("create_connection", "module"),
        ("getaddrinfo", "module"),
        ("gethostbyname", "module"),
        ("gethostbyname_ex", "module"),
    ],
)
def test_guard_records_and_blocks_each_socket_entry_point(network_guard, name, owner):
    target = socket.socket() if owner == "class" else socket
    args = {
        "connect": (("127.0.0.1", 9),),
        "connect_ex": (("127.0.0.1", 9),),
        "sendto": (b"x", ("127.0.0.1", 9)),
        "create_connection": (("example.com", 443),),
        "getaddrinfo": ("example.com", 443),
        "gethostbyname": ("example.com",),
        "gethostbyname_ex": ("example.com",),
    }[name]
    try:
        with pytest.raises(OSError, match="network access is disabled"):
            getattr(target, name)(*args)
    finally:
        if owner == "class":
            target.close()
    assert network_guard.attempts == [name]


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
