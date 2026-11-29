"""Tests for the mcpify command line: add, list, refresh, remove and serve.

Every test drives the real Typer app through ``typer.testing.CliRunner`` and then checks the
*state* the command was supposed to change -- a registry row, a chunk count -- not merely that
the process exited zero. A command that parsed its arguments and did nothing would exit zero
too, so an exit code on its own proves nothing here.

Two things shape the fixtures:

* **The CLI opens its own index.** A ``DocumentIndex`` constructed before the table exists
  holds ``_table is None`` for its whole life and would report a count of zero however much
  the CLI had written. ``index`` is therefore a view that opens a fresh index per question,
  which is what a second process would see.
* **stdout belongs to the protocol.** ``mcpify serve`` speaks MCP over stdin and stdout, so
  every human-facing message the CLI prints -- including its errors -- goes to stderr.
  Assertions about messages are therefore made against ``result.output``, which
  ``CliRunner`` fills with both streams; ``test_serve_writes_its_banner_to_stderr_not_stdout``
  pins the separation itself. (The task brief's assertions name ``r.stdout`` for error
  messages. Writing errors to stdout would put prose in ``serve``'s protocol channel, so
  they go to stderr and the assertions read ``result.output``.)

All fixture documents are fictional.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mcpify.cli import app
from mcpify.config import ENV_DATA_DIR, ENV_EMBEDDING_MODEL_PATH, Settings
from mcpify.index import DocumentIndex
from mcpify.registry import Registry

try:  # pragma: no cover - import shape only
    from mcp import Client, StdioServerParameters
except ImportError:  # pragma: no cover
    pytest.skip("the mcp SDK is not installed", allow_module_level=True)

SRC = str(Path(__file__).resolve().parents[1] / "src")

# ---- fictional corpus -------------------------------------------------------------------

HEAT = """# Heat policy

Outdoor work at the Northgate depot stops when the measured heat index rises above
thirty-eight degrees Celsius, and the shift supervisor logs the time the crews came off
the yard.
"""

SCAFFOLD = """# Scaffolding

Every scaffold tower is inspected by a competent person before the first shift of the day
and after any alteration, with the inspection tag initialled at the access ladder.
"""


# ---- fixtures ---------------------------------------------------------------------------


@pytest.fixture
def anyio_backend():
    """asyncio only; the stdio transport is backend-agnostic and trio would double the suite."""
    return "asyncio"


@pytest.fixture
def data_dir(tmp_path):
    return tmp_path / "data"


@pytest.fixture
def cli(monkeypatch, data_dir, model_dir):
    """Invoke the app against a throwaway data directory and the cached model weights."""
    monkeypatch.setenv(ENV_DATA_DIR, str(data_dir))
    monkeypatch.setenv(ENV_EMBEDDING_MODEL_PATH, str(model_dir))
    runner = CliRunner()

    def invoke(args: list[str]):
        return runner.invoke(app, args)

    return invoke


@pytest.fixture
def settings(data_dir, model_dir):
    return Settings(data_dir=data_dir, embedding_model_path=model_dir)


@pytest.fixture
def registry(settings):
    return Registry.from_settings(settings)


class IndexView:
    """The index as a second process sees it: opened fresh for every question asked of it."""

    def __init__(self, settings: Settings, embedder) -> None:
        self._settings = settings
        self._embedder = embedder

    def count(self, source_id: str | None = None) -> int:
        return DocumentIndex(self._settings, self._embedder).count(source_id)


@pytest.fixture
def index(settings, embedder):
    return IndexView(settings, embedder)


@pytest.fixture
def tmp_folder(tmp_path):
    folder = tmp_path / "handbook"
    folder.mkdir()
    (folder / "heat.md").write_text(HEAT, encoding="utf-8")
    (folder / "scaffolding.md").write_text(SCAFFOLD, encoding="utf-8")
    return folder


@pytest.fixture
def added_source(cli, registry, tmp_folder):
    result = cli(["add", "folder", "--name", "handbook", "--path", str(tmp_folder)])
    assert result.exit_code == 0, result.output
    sources = registry.list()
    assert len(sources) == 1
    return sources[0]


@pytest.fixture
def indexed_source(cli, added_source):
    result = cli(["refresh", added_source.id])
    assert result.exit_code == 0, result.output
    return added_source


# ---- add --------------------------------------------------------------------------------


def test_add_folder_creates_source_and_prints_id(cli, registry, tmp_folder):
    result = cli(["add", "folder", "--name", "docs", "--path", str(tmp_folder)])
    assert result.exit_code == 0, result.output
    assert "docs" in result.stdout
    # The printed id must be the id that was persisted, not any 32 hex characters: a command
    # that printed a fresh uuid without writing one would pass on "docs" alone.
    sources = registry.list()
    assert len(sources) == 1
    assert sources[0].id in result.stdout
    assert sources[0].type == "folder"
    assert sources[0].config == {"path": str(tmp_folder)}


def test_add_rejects_bad_path_with_nonzero_exit(cli, registry, tmp_path):
    missing = tmp_path / "no" / "such"
    result = cli(["add", "folder", "--name", "d", "--path", str(missing)])
    assert result.exit_code != 0
    # Validation has to happen *before* the write, not after it.
    assert registry.list() == []


def test_add_rejects_a_file_as_a_folder_path(cli, registry, tmp_path):
    """A readable path that is not a directory is still not a folder source."""
    file = tmp_path / "heat.md"
    file.write_text(HEAT, encoding="utf-8")
    result = cli(["add", "folder", "--name", "d", "--path", str(file)])
    assert result.exit_code != 0
    assert registry.list() == []


def test_add_folder_without_a_path_fails_and_says_what_is_missing(cli, registry):
    result = cli(["add", "folder", "--name", "d"])
    assert result.exit_code != 0
    assert "path" in result.output.lower()
    assert registry.list() == []


def test_add_unknown_type_fails_clearly(cli, registry):
    result = cli(["add", "nope", "--name", "x"])
    assert result.exit_code != 0
    assert "unknown" in result.output.lower()
    # The message has to be about the type, and has to say what would have worked.
    assert "nope" in result.output
    assert "folder" in result.output
    assert registry.list() == []


def test_add_twice_creates_two_distinct_sources(cli, registry, tmp_folder):
    """Two sources over the same folder are legitimate and must not collide on their ids."""
    assert cli(["add", "folder", "--name", "a", "--path", str(tmp_folder)]).exit_code == 0
    assert cli(["add", "folder", "--name", "b", "--path", str(tmp_folder)]).exit_code == 0
    sources = registry.list()
    assert [s.name for s in sources] == ["a", "b"]
    assert sources[0].id != sources[1].id


# ---- list -------------------------------------------------------------------------------


def test_list_shows_added_source_with_status(cli, added_source):
    output = cli(["list"]).stdout
    assert added_source.name in output
    assert added_source.id in output
    # "new" is the status a source carries until it has been refreshed; a listing that
    # printed only names and ids would leave an operator unable to tell that apart from ready.
    assert added_source.status in output


def test_list_reports_counts_after_a_refresh(cli, indexed_source, registry, index):
    output = cli(["list"]).stdout
    refreshed = registry.get(indexed_source.id)
    assert refreshed.status == "ready"
    assert "ready" in output
    assert str(refreshed.doc_count) in output
    assert str(refreshed.chunk_count) in output
    assert refreshed.chunk_count == index.count(indexed_source.id)


def test_list_with_no_sources_says_so_and_succeeds(cli):
    result = cli(["list"])
    assert result.exit_code == 0
    assert "no sources" in result.output.lower()


def test_list_shows_every_source(cli, registry, tmp_folder):
    cli(["add", "folder", "--name", "alpha", "--path", str(tmp_folder)])
    cli(["add", "folder", "--name", "beta", "--path", str(tmp_folder)])
    output = cli(["list"]).stdout
    assert "alpha" in output and "beta" in output


# ---- refresh ----------------------------------------------------------------------------


def test_refresh_indexes_the_source(cli, added_source, index):
    assert cli(["refresh", added_source.id]).exit_code == 0
    assert index.count(added_source.id) > 0


def test_refresh_reports_what_it_indexed(cli, added_source, index):
    result = cli(["refresh", added_source.id])
    assert result.exit_code == 0
    # Two documents in the fixture folder, and the chunk count printed must be the number of
    # chunks actually written -- both quoted with their unit, so a report that happened to
    # contain the digit somewhere else does not pass.
    assert "2 documents" in result.output
    assert f"{index.count(added_source.id)} chunks" in result.output


def test_refresh_marks_the_source_ready(cli, added_source, registry):
    cli(["refresh", added_source.id])
    refreshed = registry.get(added_source.id)
    assert refreshed.status == "ready"
    assert refreshed.last_refresh_at is not None


def test_refresh_all_indexes_every_source(cli, registry, tmp_folder, index):
    cli(["add", "folder", "--name", "alpha", "--path", str(tmp_folder)])
    cli(["add", "folder", "--name", "beta", "--path", str(tmp_folder)])
    assert cli(["refresh", "--all"]).exit_code == 0
    for source in registry.list():
        assert index.count(source.id) > 0


def test_refresh_unknown_source_fails_and_names_it(cli):
    result = cli(["refresh", "deadbeef"])
    assert result.exit_code != 0
    assert "deadbeef" in result.output


def test_refresh_needs_a_source_id_or_all(cli, added_source, index):
    """Neither an id nor --all is a usage error, not a silent refresh of everything."""
    result = cli(["refresh"])
    assert result.exit_code != 0
    assert index.count(added_source.id) == 0


def test_refresh_all_with_no_sources_succeeds_quietly(cli):
    result = cli(["refresh", "--all"])
    assert result.exit_code == 0


def test_refresh_twice_writes_nothing_the_second_time(cli, added_source, index):
    first = cli(["refresh", added_source.id])
    written = index.count(added_source.id)
    second = cli(["refresh", added_source.id])
    assert second.exit_code == 0
    # The pipeline skips a document whose content hash is unchanged, so the second run writes
    # nothing while the index still holds every chunk.
    assert index.count(added_source.id) == written
    # Reported as "already up to date", not as "indexed 0 documents". The old number was
    # correct and read as a failure -- worse in a terminal, where the progress counter ticks
    # up to 25 and the summary then says zero. See ``cli._outcome``.
    assert "already up to date" in second.stdout
    assert "indexed" not in second.stdout
    assert "indexed 2 documents" in first.stdout


# ---- remove -----------------------------------------------------------------------------


def test_remove_deletes_source_and_its_chunks(cli, indexed_source, index, registry):
    before = index.count(indexed_source.id)
    assert before > 0
    cli(["remove", indexed_source.id, "--yes"])
    assert index.count(indexed_source.id) == 0
    assert registry.get(indexed_source.id) is None


def test_remove_leaves_another_sources_chunks_alone(cli, registry, tmp_folder, index):
    cli(["add", "folder", "--name", "alpha", "--path", str(tmp_folder)])
    cli(["add", "folder", "--name", "beta", "--path", str(tmp_folder)])
    alpha, beta = registry.list()
    cli(["refresh", "--all"])
    assert index.count(beta.id) > 0
    assert cli(["remove", alpha.id, "--yes"]).exit_code == 0
    assert index.count(alpha.id) == 0
    assert index.count(beta.id) > 0
    assert registry.get(beta.id) is not None


def test_remove_unknown_source_fails_and_names_it(cli):
    result = cli(["remove", "deadbeef"])
    assert result.exit_code != 0
    assert "deadbeef" in result.output


def test_remove_forgets_the_indexed_documents_so_a_new_source_reindexes(
    cli, indexed_source, registry, index, tmp_folder
):
    """The registry's record of indexed documents must go with the source.

    If it survived, a source added over the same folder would skip every document as
    already indexed while the index held none of its chunks.
    """
    cli(["remove", indexed_source.id, "--yes"])
    cli(["add", "folder", "--name", "again", "--path", str(tmp_folder)])
    fresh = registry.list()[0]
    assert cli(["refresh", fresh.id]).exit_code == 0
    assert index.count(fresh.id) > 0


# ---- serve ------------------------------------------------------------------------------


def _serve_env(data_dir: Path, model_dir: Path) -> dict[str, str]:
    env = dict(os.environ)
    env[ENV_DATA_DIR] = str(data_dir)
    env[ENV_EMBEDDING_MODEL_PATH] = str(model_dir)
    env["PYTHONPATH"] = SRC + os.pathsep + env.get("PYTHONPATH", "")
    return env


@pytest.mark.anyio
async def test_serve_speaks_mcp_over_stdio(indexed_source, data_dir, model_dir):
    """The deliverable: a real client, a real pipe, the registry the CLI just wrote.

    This does *not* police the stream: moving the banner to stdout was tried and the client
    handshook anyway, because the SDK's reader discards a line that is not JSON-RPC. The
    stream discipline is pinned by ``test_serve_writes_its_banner_to_stderr_not_stdout``
    instead, which is the test that went red under that mutation.
    """
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcpify.cli", "serve"],
        env=_serve_env(data_dir, model_dir),
    )
    async with Client(params) as client:
        tools = {t.name for t in (await client.list_tools()).tools}
        assert {"list_sources", "search", "fetch"} <= tools
        listed = await client.call_tool("list_sources", {})
        names = [s["name"] for s in listed.structured_content["sources"]]
        assert names == [indexed_source.name]
        found = await client.call_tool("search", {"query": "scaffold tower inspection"})
        uris = [hit["uri"] for hit in found.structured_content["results"]]
        assert any(uri.endswith("scaffolding.md") for uri in uris)


def test_serve_writes_its_banner_to_stderr_not_stdout(
    indexed_source, data_dir, model_dir
):
    """Everything the operator reads goes to stderr, because stdout is the MCP channel."""
    finished = subprocess.run(
        [sys.executable, "-m", "mcpify.cli", "serve"],
        env=_serve_env(data_dir, model_dir),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert finished.stdout == ""
    assert "mcpify" in finished.stderr.lower()
    assert indexed_source.name in finished.stderr


# ---- the app itself ---------------------------------------------------------------------


def test_every_command_is_reachable(cli):
    result = cli(["--help"])
    assert result.exit_code == 0
    for command in ("add", "list", "refresh", "remove", "serve"):
        assert command in result.stdout
