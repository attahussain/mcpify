"""Tests for ``mcpify download-model`` and for the invariant it exists to protect.

``mcpify download-model`` is the only thing in this package that opens a socket. Everything
else -- indexing, searching, serving, the benchmark -- is local, and the README's headline
promise rests on that being true rather than merely intended. So these tests come in two
kinds, and the second kind is the point of the file:

* **Behaviour.** What the command prints before it fetches, that it is idempotent, that it
  respects ``MCPIFY_EMBEDDING_MODEL_PATH``, and that a failure says where it was writing.
  The suite runs with every non-loopback socket blocked, so no test here downloads anything:
  the fetch boundary (``cli._fetch_model``) is stubbed, which is the reason it is a function
  of its own.

* **The invariant.** ``test_the_package_has_exactly_one_network_call_site`` parses every
  module under ``src/mcpify`` and asserts that exactly one function anywhere imports
  anything that could reach the network. That is the test that catches somebody later making
  ``refresh`` or ``serve`` fetch weights on demand -- the change that would quietly turn the
  promise into a lie. Two behavioural tests back it up from the other side: with the weights
  missing, ``refresh`` and ``serve`` must fail with a message naming the command rather than
  going and getting them.

All fixture documents are fictional.
"""

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mcpify import cli
from mcpify.cli import EMBEDDING_MODEL_FILES, EMBEDDING_MODEL_REPO, EMBEDDING_MODEL_SIZE, app
from mcpify.config import ENV_DATA_DIR, ENV_EMBEDDING_MODEL_PATH

SRC = Path(__file__).resolve().parents[1] / "src"
PACKAGE = SRC / "mcpify"

#: Modules that can reach the network. A module that imports one of these is a candidate
#: network call site whatever it then does with it, which is the right bar for an invariant:
#: the question is not whether this particular call fetches, it is whether the capability has
#: appeared somewhere new.
#:
#: Dotted names rather than top-level packages, because the distinction matters here:
#: ``urllib.parse`` is string manipulation and ``extract.py`` legitimately uses it to read a
#: file uri, while ``urllib.request`` opens connections. A module name matches if it is one
#: of these or lies underneath one.
_NETWORK_MODULES = (
    "huggingface_hub",
    "requests",
    "httpx",
    "aiohttp",
    "urllib.request",
    "urllib.error",
    "urllib3",
    "http.client",
    "socket",
    "socketserver",
    "ftplib",
    "smtplib",
    "telnetlib",
    "websockets",
    "boto3",
)

#: The one place allowed to have it: ``(module, function, package)``.
_ALLOWED_NETWORK_SITES = {("cli.py", "_fetch_model", "huggingface_hub")}


# ---- fixtures ---------------------------------------------------------------------------


@pytest.fixture
def data_dir(tmp_path):
    return tmp_path / "data"


@pytest.fixture
def model_target(tmp_path):
    """Where the weights would land: a directory that does not exist yet."""
    return tmp_path / "weights"


@pytest.fixture
def cli_at(monkeypatch, data_dir):
    """Invoke the app against a throwaway data directory and a chosen model directory."""

    def make(model_path: Path):
        monkeypatch.setenv(ENV_DATA_DIR, str(data_dir))
        monkeypatch.setenv(ENV_EMBEDDING_MODEL_PATH, str(model_path))
        runner = CliRunner()
        return lambda args: runner.invoke(app, args)

    return make


@pytest.fixture
def fake_fetch(monkeypatch):
    """Stand in for the one network call, recording its arguments and writing the files.

    Nothing in this suite may reach the network, so the boundary is replaced rather than
    exercised. What is being tested is everything around it: the disclosure, the
    idempotence, the verification afterwards and the exit code.
    """
    calls: list[tuple[str, Path]] = []

    def fetch(repo_id: str, destination: Path) -> None:
        calls.append((repo_id, Path(destination)))
        Path(destination).mkdir(parents=True, exist_ok=True)
        for name in EMBEDDING_MODEL_FILES:
            (Path(destination) / name).write_bytes(b"not really a model")

    monkeypatch.setattr(cli, "_fetch_model", fetch)
    return calls


@pytest.fixture
def forbid_fetch(monkeypatch):
    """Make any fetch a failure. For the commands that must never download."""

    def fetch(repo_id: str, destination: Path) -> None:
        raise AssertionError(f"this command must never fetch {repo_id}")

    monkeypatch.setattr(cli, "_fetch_model", fetch)


def _present(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for name in EMBEDDING_MODEL_FILES:
        (directory / name).write_bytes(b"not really a model")
    return directory


# ---- the command ------------------------------------------------------------------------


def test_help_says_this_is_the_one_command_that_uses_the_network(cli_at, model_target):
    result = cli_at(model_target)(["download-model", "--help"])
    assert result.exit_code == 0
    assert "network" in result.stdout.lower()


def test_download_model_is_listed_in_the_apps_help(cli_at, model_target):
    result = cli_at(model_target)(["--help"])
    assert "download-model" in result.stdout


def test_it_says_what_it_will_fetch_and_where_before_fetching(
    cli_at, model_target, fake_fetch
):
    """The repository, the size and the destination, all before the download starts.

    The reviewer's complaint was not that the download is wrong -- it is that it was
    undisclosed. An operator has to be able to read the size and the path and stop.
    """
    result = cli_at(model_target)(["download-model"])
    assert result.exit_code == 0, result.output
    assert EMBEDDING_MODEL_REPO in result.stderr
    assert EMBEDDING_MODEL_SIZE in result.stderr
    assert str(model_target) in result.stderr
    assert "network" in result.stderr.lower()
    assert fake_fetch == [(EMBEDDING_MODEL_REPO, model_target)]


def test_it_fetches_into_the_configured_directory(cli_at, model_target, fake_fetch):
    assert cli_at(model_target)(["download-model"]).exit_code == 0
    repo, destination = fake_fetch[0]
    assert repo == EMBEDDING_MODEL_REPO
    assert destination == model_target
    # Not merely "a fetch happened": the weights have to be where the embedder will look.
    assert cli._missing_model_files(model_target) == []


def test_already_present_weights_are_reported_and_nothing_is_downloaded(
    cli_at, model_target, forbid_fetch
):
    """Idempotent, and the stub proves it: a second run that fetched would raise."""
    _present(model_target)
    result = cli_at(model_target)(["download-model"])
    assert result.exit_code == 0, result.output
    assert "already present" in result.stdout
    assert str(model_target) in result.stdout


def test_a_partial_directory_is_completed_rather_than_accepted(
    cli_at, model_target, fake_fetch
):
    """Four of the five files is not a model, and was the reviewer's actual failure mode."""
    model_target.mkdir(parents=True)
    for name in EMBEDDING_MODEL_FILES[1:]:
        (model_target / name).write_bytes(b"not really a model")
    assert cli_at(model_target)(["download-model"]).exit_code == 0
    assert len(fake_fetch) == 1


def test_a_failed_download_exits_nonzero_and_names_the_destination(
    cli_at, model_target, monkeypatch
):
    def boom(repo_id: str, destination: Path) -> None:
        raise OSError("connection reset")

    monkeypatch.setattr(cli, "_fetch_model", boom)
    result = cli_at(model_target)(["download-model"])
    assert result.exit_code != 0
    assert "connection reset" in result.stderr
    assert str(model_target) in result.stderr
    assert result.stdout == ""


def test_a_download_that_leaves_files_missing_is_a_failure(cli_at, model_target, monkeypatch):
    """A hub call that returns without error is not proof the weights are usable.

    This is the mutation that a bare ``snapshot_download`` and an exit 0 would survive: the
    command must check the directory it claimed to fill.
    """

    def half(repo_id: str, destination: Path) -> None:
        Path(destination).mkdir(parents=True, exist_ok=True)
        (Path(destination) / "config.json").write_bytes(b"{}")

    monkeypatch.setattr(cli, "_fetch_model", half)
    result = cli_at(model_target)(["download-model"])
    assert result.exit_code != 0
    assert "model_optimized.onnx" in result.stderr


def test_the_file_list_matches_what_the_embedder_requires():
    """Two lists of five filenames in two modules is a drift waiting to happen.

    The CLI names them so a failure message can; the embedder names them so a load can
    refuse. If they disagree, ``download-model`` reports success over a directory the
    embedder will reject.
    """
    from mcpify import embeddings

    assert set(EMBEDDING_MODEL_FILES) == set(embeddings._REQUIRED_FILES)


# ---- the missing-weights message --------------------------------------------------------


def test_refresh_without_weights_names_the_command_and_does_not_fetch(
    cli_at, tmp_path, model_target, forbid_fetch
):
    """The single most important message a new user ever sees.

    Before this it named a directory and stopped there: no repository, no file list, no
    size, no command. The ``forbid_fetch`` stub is the other half -- a refresh that helpfully
    downloaded the weights would be the end of "no network".
    """
    folder = tmp_path / "handbook"
    folder.mkdir()
    (folder / "heat.md").write_text("# Heat policy\n\nWork stops at 38 C.\n", encoding="utf-8")
    run = cli_at(model_target)
    assert run(["add", "folder", "--name", "handbook", "--path", str(folder)]).exit_code == 0

    result = run(["refresh", "--all"])
    assert result.exit_code != 0
    assert "mcpify download-model" in result.stderr
    assert EMBEDDING_MODEL_REPO in result.stderr
    assert EMBEDDING_MODEL_SIZE in result.stderr
    assert str(model_target) in result.stderr
    for name in EMBEDDING_MODEL_FILES:
        assert name in result.stderr
    assert result.stdout == ""


def test_serve_without_weights_fails_on_stderr_with_a_clean_stdout(tmp_path, data_dir):
    """Through a client this is "server disconnected" and nothing else, so the message has
    to be on stderr -- and stdout has to stay empty, because stdout is the protocol."""
    env = dict(os.environ)
    env[ENV_DATA_DIR] = str(data_dir)
    env[ENV_EMBEDDING_MODEL_PATH] = str(tmp_path / "nowhere")
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    env.pop("MCPIFY_TEST_EMBEDDING_MODEL_DIR", None)
    finished = subprocess.run(
        [sys.executable, "-m", "mcpify.cli", "serve"],
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert finished.returncode != 0
    assert finished.stdout == ""
    assert "mcpify download-model" in finished.stderr


# ---- the invariant ----------------------------------------------------------------------


def _network_imports(path: Path) -> list[tuple[str, str, str]]:
    """``(module, enclosing function, package)`` for every network-capable import in a file.

    Parsed rather than grepped, so a package named in a comment or a docstring -- which
    ``embeddings.py`` does, explaining that it forces offline mode before ``huggingface_hub``
    is imported -- is not a finding, and an import nested inside a function still is.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: list[tuple[str, str, str]] = []

    def imported(node: ast.AST) -> list[str]:
        """Every dotted module name an import statement brings into scope."""
        if isinstance(node, ast.Import):
            return [alias.name for alias in node.names]
        if isinstance(node, ast.ImportFrom):
            # A relative import cannot leave the package, so it cannot be a network import.
            if node.level or not node.module:
                return []
            # ``from urllib import request`` names the submodule in the alias, not the
            # module, so both forms have to be considered.
            return [node.module, *(f"{node.module}.{a.name}" for a in node.names)]
        return []

    def network(name: str) -> str | None:
        for module in _NETWORK_MODULES:
            if name == module or name.startswith(f"{module}."):
                return module
        return None

    def visit(node: ast.AST, where: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
                visit(child, child.name)
                continue
            # One statement is one finding: ``from huggingface_hub import snapshot_download``
            # names the package twice (the module and the attribute) and is one call site.
            for hit in sorted({h for n in imported(child) if (h := network(n))}):
                found.append((path.name, where, hit))
            visit(child, where)

    visit(tree, "<module>")
    return found


def test_the_package_has_exactly_one_network_call_site():
    """mcpify reaches the network in one function, on purpose, and nowhere else.

    This is the test that fails if a later change makes ``refresh`` or ``serve`` fetch the
    weights on demand, or adds an update check, or a telemetry ping. It does not judge what
    the import is used for -- the capability appearing in a new place is the finding, and
    the fix is either to move it or to widen this list deliberately, in a commit that says
    so.
    """
    modules = sorted(PACKAGE.rglob("*.py"))
    assert modules, f"no modules found under {PACKAGE}"
    sites = {site for module in modules for site in _network_imports(module)}
    assert sites == _ALLOWED_NETWORK_SITES


def test_the_scanner_would_notice_a_second_call_site(tmp_path):
    """The scanner has to be able to fail, or the test above is decoration.

    Written against a file that holds exactly the change being guarded against: an ingest
    module that fetches the weights itself.
    """
    planted = tmp_path / "ingest.py"
    planted.write_text(
        "def _ensure_weights(path):\n"
        "    from huggingface_hub import snapshot_download\n"
        "    snapshot_download('x', local_dir=path)\n",
        encoding="utf-8",
    )
    assert _network_imports(planted) == [("ingest.py", "_ensure_weights", "huggingface_hub")]


def test_the_scanner_ignores_a_package_named_only_in_prose(tmp_path):
    """``embeddings.py`` names huggingface_hub in a comment and must not be a finding."""
    planted = tmp_path / "embeddings.py"
    planted.write_text(
        '"""Forces offline mode before huggingface_hub is imported."""\n'
        "# huggingface_hub reads HF_HUB_OFFLINE once, at import time.\n"
        "import os\n",
        encoding="utf-8",
    )
    assert _network_imports(planted) == []
