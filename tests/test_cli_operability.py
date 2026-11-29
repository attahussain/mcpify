"""The things that make a real install usable: naming a source, seeing what it reads,
recovering one an interrupted run wedged, and knowing a long refresh is alive.

Four findings, all of them about the gap between a command that works and a command a
stranger can use:

* **CLI-F7.** ``refresh`` and ``remove`` took only the 32-hex id, and the error misled:
  ``mcpify refresh handbook`` answered "no such source: handbook (see 'mcpify list')" while
  ``mcpify list`` was showing a source called handbook. The id is not something anybody
  types from memory; the name is the only handle the Quickstart gives them.
* **CLI-F8.** ``list`` had no PATH column, ``add`` never warned about a duplicate, and the
  index silently doubled -- same name and same folder gave two indistinguishable rows, and
  search then returned every passage twice, so ``limit 10`` yielded five distinct passages.
* **CLI-F6.** Ctrl-C left a source at ``status=indexing`` for ever with no ``last_error``,
  and ``index_incomplete`` is a *global* flag, so one wedged source made a client hedge every
  answer about every source indefinitely. ``status --reset`` is the way out, and it has to
  hold the ingest lock -- ``reset_stale_indexing``'s contract requires it, because holding
  the lock is what makes "still indexing" mean "nobody is indexing it".
* **CLI-F5.** Progress was ``None`` on every non-tty, which is every scripted run, so a
  5,000-document refresh -- about 85 minutes -- printed one line at the start and nothing
  until the end. And in a terminal the counter read ``N/? documents`` for ever, because the
  ``Sized`` branch in ``ingest.py`` was dead code for the only shipped connector.

All fixture documents are fictional.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mcpify import cli
from mcpify.cli import app
from mcpify.config import ENV_DATA_DIR, ENV_EMBEDDING_MODEL_PATH, Settings
from mcpify.registry import Registry

SRC = str(Path(__file__).resolve().parents[1] / "src")

HEAT = "# Heat policy\n\nWork at the Northgate depot stops above thirty-eight degrees.\n"
SCAFFOLD = "# Scaffolding\n\nEvery tower is inspected before the first shift of the day.\n"
LADDERS = "# Ladders\n\nA ladder is tied at the stile and footed by a second person.\n"


# ---- fixtures ---------------------------------------------------------------------------


@pytest.fixture
def data_dir(tmp_path):
    return tmp_path / "data"


@pytest.fixture
def run(monkeypatch, data_dir, model_dir):
    monkeypatch.setenv(ENV_DATA_DIR, str(data_dir))
    monkeypatch.setenv(ENV_EMBEDDING_MODEL_PATH, str(model_dir))
    runner = CliRunner()
    return lambda args: runner.invoke(app, args)


@pytest.fixture
def registry(data_dir, model_dir):
    return Registry.from_settings(
        Settings(data_dir=data_dir, embedding_model_path=model_dir)
    )


@pytest.fixture
def folder(tmp_path):
    root = tmp_path / "handbook"
    root.mkdir()
    (root / "heat.md").write_text(HEAT, encoding="utf-8")
    (root / "scaffolding.md").write_text(SCAFFOLD, encoding="utf-8")
    return root


@pytest.fixture
def added(run, registry, folder):
    assert run(["add", "folder", "--name", "handbook", "--path", str(folder)]).exit_code == 0
    return registry.list()[0]


# ---- CLI-F7: a source can be named -------------------------------------------------------


def test_refresh_accepts_the_name(run, added, folder):
    """The reproduction, from the other side."""
    result = run(["refresh", "handbook"])
    assert result.exit_code == 0, result.output
    assert "indexed 2 documents" in result.stdout


def test_remove_accepts_the_name(run, added, registry):
    assert run(["refresh", "handbook"]).exit_code == 0
    assert run(["remove", "handbook", "--yes"]).exit_code == 0
    assert registry.list() == []


def test_refresh_accepts_a_unique_id_prefix(run, added):
    result = run(["refresh", added.id[:8]])
    assert result.exit_code == 0, result.output
    assert "indexed 2 documents" in result.stdout


def test_show_accepts_the_name_the_prefix_and_the_id(run, added):
    for token in ("handbook", added.id[:8], added.id):
        result = run(["show", token])
        assert result.exit_code == 0, result.output
        assert added.id in result.stdout


def test_an_unknown_token_still_fails_and_names_it(run, added):
    result = run(["refresh", "handbok"])
    assert result.exit_code != 0
    assert "handbok" in result.stderr
    assert "mcpify list" in result.stderr


def test_a_duplicate_name_is_ambiguous_and_the_candidates_are_listed(run, registry, folder):
    """Guessing would index or delete the wrong source, and either is worse than a question."""
    assert run(["add", "folder", "--name", "twin", "--path", str(folder)]).exit_code == 0
    assert run(["add", "folder", "--name", "twin", "--path", str(folder)]).exit_code == 0
    first, second = registry.list()

    result = run(["refresh", "twin"])
    assert result.exit_code != 0
    assert "more than one" in result.stderr
    assert first.id in result.stderr
    assert second.id in result.stderr
    assert result.stdout == ""


def test_an_ambiguous_id_prefix_is_rejected_and_the_candidates_are_listed(
    run, registry, folder, monkeypatch
):
    """Two ids sharing a prefix, forced rather than hoped for.

    A random pair of uuid4 hex strings share a first character about one time in sixteen, so
    a test that added two sources and tried a one-character prefix would pass by luck. The
    ids are fixed instead.
    """
    import uuid

    ids = iter(
        [
            uuid.UUID("abcd0000000000000000000000000001"),
            uuid.UUID("abcd0000000000000000000000000002"),
        ]
    )
    monkeypatch.setattr(uuid, "uuid4", lambda: next(ids))
    assert run(["add", "folder", "--name", "alpha", "--path", str(folder)]).exit_code == 0
    assert run(["add", "folder", "--name", "bravo", "--path", str(folder)]).exit_code == 0

    result = run(["refresh", "abcd"])
    assert result.exit_code != 0
    assert "prefix of more than one" in result.stderr
    assert "abcd0000000000000000000000000001" in result.stderr
    assert "abcd0000000000000000000000000002" in result.stderr


def test_an_exact_id_wins_over_a_name_that_shadows_it(run, registry, folder):
    """Resolution order is id, then name, then prefix, so a name cannot steal an id.

    Adding a source *named* after another source's id must not change what that id means --
    otherwise a script that has been passing ids for months starts addressing a new source.

    The uuid is patched inside its own ``MonkeyPatch.context`` and not with the test's
    ``monkeypatch`` fixture. The first version of this test used that fixture and called
    ``monkeypatch.undo()`` to stop patching uuid -- which also undid the ``MCPIFY_DATA_DIR``
    the ``run`` fixture had set on the *same* instance, so the rest of the test wrote to the
    developer's real ``~/.mcpify``. A test must not be able to leave its data directory.
    """
    import uuid

    import pytest as _pytest

    fixed = "aaaa0000000000000000000000000001"
    with _pytest.MonkeyPatch.context() as ids:
        ids.setattr(uuid, "uuid4", lambda: uuid.UUID(fixed))
        added = run(["add", "folder", "--name", "original", "--path", str(folder)])
        assert added.exit_code == 0, added.output
    assert registry.list()[0].id == fixed

    shadow = run(["add", "folder", "--name", fixed, "--path", str(folder)])
    assert shadow.exit_code == 0, shadow.output
    assert len(registry.list()) == 2, "both sources must be in the test's own registry"

    result = run(["show", fixed])
    assert result.exit_code == 0, result.output
    assert "original" in result.stdout


# ---- CLI-F8: list shows the path, show shows the rest, add warns -------------------------


def test_list_shows_the_path_each_source_reads(run, added, folder):
    """The only way to learn this was to open the SQLite file."""
    result = run(["list"])
    assert result.exit_code == 0
    assert "PATH" in result.stdout
    assert str(folder) in result.stdout


def test_two_sources_over_one_folder_are_distinguishable_in_list(run, registry, tmp_path):
    """The deliberate duplicate must be *readable*, which is what the path column is for.

    The two folders differ, so a listing that printed the same path for both -- or none at
    all -- fails. The old table was two identical rows but for the id.
    """
    first = tmp_path / "policies"
    first.mkdir()
    (first / "heat.md").write_text(HEAT, encoding="utf-8")
    second = tmp_path / "site-rules"
    second.mkdir()
    (second / "ladders.md").write_text(LADDERS, encoding="utf-8")
    assert run(["add", "folder", "--name", "docs", "--path", str(first)]).exit_code == 0
    assert run(["add", "folder", "--name", "docs", "--path", str(second)]).exit_code == 0

    result = run(["list"])
    assert str(first) in result.stdout
    assert str(second) in result.stdout
    assert result.stdout.count("docs") >= 2


def test_add_warns_when_the_name_is_already_taken(run, added, folder):
    result = run(["add", "folder", "--name", "handbook", "--path", str(folder)])
    assert result.exit_code == 0, "a duplicate is legitimate; the warning is the fix"
    assert "warning" in result.stderr
    assert "handbook" in result.stderr
    # On stderr, not stdout: stdout carries the new source's id for a script to read.
    assert "warning" not in result.stdout


def test_add_warns_when_the_folder_is_already_read_and_says_what_it_costs(
    run, added, folder
):
    """The cost is immediate and was invisible: every passage comes back twice."""
    result = run(["add", "folder", "--name", "second-copy", "--path", str(folder)])
    assert result.exit_code == 0
    assert "twice" in result.stderr
    assert str(folder) in result.stderr


def test_add_does_not_warn_about_an_unrelated_source(run, added, tmp_path):
    """The control: a warning that always fires says nothing."""
    other = tmp_path / "other"
    other.mkdir()
    (other / "ladders.md").write_text(LADDERS, encoding="utf-8")
    result = run(["add", "folder", "--name", "other", "--path", str(other)])
    assert result.exit_code == 0
    assert "warning" not in result.stderr


def test_add_rejects_an_empty_name(run, registry, folder):
    result = run(["add", "folder", "--name", "", "--path", str(folder)])
    assert result.exit_code != 0
    assert registry.list() == []


def test_show_reports_the_config_and_the_whole_error(run, added, registry, folder):
    result = run(["show", "handbook"])
    assert result.exit_code == 0, result.output
    for expected in ("id", "name", "type", "status", "path", "last error"):
        assert expected in result.stdout
    assert str(folder) in result.stdout
    assert "(none)" in result.stdout


def test_list_warns_when_a_source_indexed_nothing(run, registry, tmp_path):
    """``ready 0 0`` is a green light over an empty index, usually a mistyped subfolder."""
    empty = tmp_path / "empty"
    empty.mkdir()
    assert run(["add", "folder", "--name", "nothing", "--path", str(empty)]).exit_code == 0
    assert run(["refresh", "nothing"]).exit_code == 0

    result = run(["list"])
    assert result.exit_code == 0
    assert "indexed no documents" in result.stderr
    assert str(empty) in result.stderr


def test_list_does_not_warn_about_a_healthy_source(run, added):
    assert run(["refresh", "handbook"]).exit_code == 0
    result = run(["list"])
    assert "indexed no documents" not in result.stderr


# ---- CLI-F6: status and --reset ----------------------------------------------------------


def test_status_says_the_index_is_complete(run, added):
    result = run(["status"])
    assert result.exit_code == 0, result.output
    assert "complete" in result.stdout


def test_status_names_a_wedged_source(run, added, registry):
    registry.set_status(added.id, "indexing")
    result = run(["status"])
    assert result.exit_code == 0
    assert "incomplete" in result.stdout
    assert added.id in result.stdout
    assert "--reset" in result.stderr


def test_status_reset_clears_a_wedged_source_and_leaves_a_reason(run, added, registry):
    """Honest, visible, actionable, and cleared by a successful refresh."""
    registry.set_status(added.id, "indexing")
    result = run(["status", "--reset"])
    assert result.exit_code == 0, result.output
    assert added.id in result.stdout

    after = registry.get(added.id)
    assert after.status == "error"
    assert after.last_error
    assert "refresh" in after.last_error.lower()


def test_a_refresh_after_a_reset_makes_the_source_ready_again(run, added, registry):
    registry.set_status(added.id, "indexing")
    assert run(["status", "--reset"]).exit_code == 0
    assert run(["refresh", "handbook"]).exit_code == 0
    assert registry.get(added.id).status == "ready"


def test_status_reset_holds_the_ingest_lock(run, added, registry):
    """``reset_stale_indexing``'s contract, and the reason for it.

    Holding the lock is what makes "still indexing" mean "nobody is indexing it". A reset
    that skipped it and raced a live run would mark a healthy refresh interrupted -- so with
    the lock held by somebody else, the command must change nothing and say why.
    """
    from filelock import FileLock

    from mcpify.ingest import lock_path

    registry.set_status(added.id, "indexing")
    held = FileLock(str(lock_path(registry.data_dir)))
    held.acquire()
    try:
        result = run(["status", "--reset"])
    finally:
        held.release()

    assert result.exit_code != 0
    assert "lock" in result.stderr
    # The point: the source it would have reset is untouched.
    assert registry.get(added.id).status == "indexing"


def test_status_reset_with_nothing_wedged_is_a_no_op(run, added, registry):
    result = run(["status", "--reset"])
    assert result.exit_code == 0
    assert "nothing to reset" in result.stdout
    assert registry.get(added.id).status == "new"


def test_status_reset_releases_the_lock_afterwards(run, added, registry):
    """A reset that kept the lock would wedge every later refresh, which is worse."""
    registry.set_status(added.id, "indexing")
    assert run(["status", "--reset"]).exit_code == 0
    assert run(["refresh", "handbook"]).exit_code == 0


def test_status_reset_does_not_need_the_embedding_weights(
    monkeypatch, data_dir, registry, folder, tmp_path
):
    """A recovery command must not fail for want of weights it never uses.

    Building an ``Ingestor`` to reach the lock path would require a ``DocumentIndex``, which
    requires the model -- so a user whose weights are missing could not recover a wedged
    source, which is exactly when they would be trying.
    """
    monkeypatch.setenv(ENV_DATA_DIR, str(data_dir))
    monkeypatch.setenv(ENV_EMBEDDING_MODEL_PATH, str(tmp_path / "no-weights-here"))
    runner = CliRunner()
    source = registry.add(name="wedged", type="folder", config={"path": str(folder)})
    registry.set_status(source.id, "indexing")

    result = runner.invoke(app, ["status", "--reset"])
    assert result.exit_code == 0, result.output
    assert registry.get(source.id).status == "error"


# ---- CLI-F5: progress --------------------------------------------------------------------


def test_the_progress_total_is_real_and_not_a_question_mark(run, registry, tmp_path):
    """The ``Sized`` branch was dead code, so the counter read ``N/?`` for ever."""
    folder = tmp_path / "many"
    folder.mkdir()
    for n in range(3):
        (folder / f"doc-{n}.md").write_text(f"# Doc {n}\n\nBody {n}.\n", encoding="utf-8")
    assert run(["add", "folder", "--name", "many", "--path", str(folder)]).exit_code == 0

    result = run(["refresh", "many"])
    assert result.exit_code == 0, result.output
    assert "3/3 documents" in result.stderr
    assert "/?" not in result.stderr


def test_the_connector_can_be_counted_before_it_is_read(tmp_path):
    """``len()`` on what ``discover`` returns, which is what makes a total possible."""
    from mcpify.connectors.folder import FolderConnector

    folder = tmp_path / "many"
    folder.mkdir()
    for n in range(4):
        (folder / f"doc-{n}.md").write_text(f"# Doc {n}\n\nBody {n}.\n", encoding="utf-8")
    (folder / "ignored.bin").write_bytes(b"not a document")

    discovered = FolderConnector().discover({"path": str(folder)})
    assert len(discovered) == 4
    # And counting must not consume it, which a generator-based answer would.
    assert len(list(discovered)) == 4


def test_counting_does_not_report_the_skips_twice(tmp_path):
    """The counting walk's findings are discarded; the real walk's are what is reported."""
    from mcpify.connectors.folder import FolderConnector

    folder = tmp_path / "many"
    folder.mkdir()
    (folder / "fine.md").write_text(HEAT, encoding="utf-8")
    (folder / "huge.txt").write_bytes(b"x" * 4096)

    connector = FolderConnector(max_file_bytes=1024)
    discovered = connector.discover({"path": str(folder)})
    assert len(discovered) == 2, "counting does not read, so it cannot know the size yet"
    list(discovered)
    assert len(connector.skipped) == 1


def test_progress_goes_to_stderr_and_never_to_stdout(run, registry, tmp_path):
    folder = tmp_path / "many"
    folder.mkdir()
    for n in range(3):
        (folder / f"doc-{n}.md").write_text(f"# Doc {n}\n\nBody {n}.\n", encoding="utf-8")
    assert run(["add", "folder", "--name", "many", "--path", str(folder)]).exit_code == 0
    result = run(["refresh", "many"])
    assert "documents" in result.stderr
    assert "/3" not in result.stdout


def test_a_pipe_still_gets_a_callback(capsys):
    """It used to be ``None`` here, which is every scripted and every tested run."""
    assert not sys.stderr.isatty()
    assert cli._progress("handbook") is not None


def test_the_pipe_callback_reports_at_the_interval_and_on_the_last_document(capsys):
    """Driven directly with a small interval, because the shipped one is 25 documents and a
    test that indexed 25 real documents to see one line would cost more than it proves."""
    from mcpify.ingest import IngestProgress

    report = cli._progress("handbook", every=3)
    for done in range(1, 8):
        report(IngestProgress(done=done, total=7))
    captured = capsys.readouterr()
    assert captured.out == ""
    counted = [line for line in captured.err.splitlines() if line]
    assert counted == [
        "handbook: 3/7 documents",
        "handbook: 6/7 documents",
        "handbook: 7/7 documents",
    ]


def test_an_unknown_total_is_reported_as_a_question_mark_not_invented(capsys):
    """A connector that will not say how many documents it has must not be given a number."""
    from mcpify.ingest import IngestProgress

    report = cli._progress("stream", every=2)
    report(IngestProgress(done=2, total=None))
    assert "2/? documents" in capsys.readouterr().err


def test_a_tty_gets_a_rewritten_line(monkeypatch, capsys):
    """The terminal path, which is the one that was never reached under test."""
    from mcpify.ingest import IngestProgress

    monkeypatch.setattr(sys.stderr, "isatty", lambda: True, raising=False)
    report = cli._progress("handbook")
    report(IngestProgress(done=1, total=4))
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "\rhandbook: 1/4 documents"


# ---- remove asks first -------------------------------------------------------------------


def test_remove_asks_before_deleting_and_a_pipe_means_no(run, added, registry):
    """It cannot be undone by anything cheaper than a full re-index.

    A non-interactive stdin answers "no" and exits non-zero rather than deleting silently,
    so `--yes` is the only way to remove a source unattended -- which matters more now that
    a name or a prefix, both easy to get wrong, will resolve.
    """
    assert run(["refresh", "handbook"]).exit_code == 0
    result = run(["remove", "handbook"])
    assert result.exit_code != 0
    assert registry.get(added.id) is not None
    assert "not removed" in result.stderr
    assert "--yes" in result.stderr


def test_remove_with_yes_deletes_without_asking(run, added, registry):
    assert run(["refresh", "handbook"]).exit_code == 0
    result = run(["remove", "handbook", "--yes"])
    assert result.exit_code == 0, result.output
    assert registry.get(added.id) is None


def test_the_confirmation_prompt_is_not_written_to_stdout(run, added):
    """``typer.confirm`` writes its prompt to stdout, which is the one place it must not go."""
    result = run(["remove", "handbook"])
    assert result.stdout == ""


# ---- through the installed script --------------------------------------------------------


def test_the_quickstart_path_works_by_name_end_to_end(tmp_path, model_dir, folder):
    """add, refresh by name, list, show, remove by name -- the sequence the README teaches."""
    env = dict(os.environ)
    env[ENV_DATA_DIR] = str(tmp_path / "data")
    env[ENV_EMBEDDING_MODEL_PATH] = str(model_dir)
    env["PYTHONPATH"] = SRC + os.pathsep + env.get("PYTHONPATH", "")

    def invoke(args):
        return subprocess.run(
            [sys.executable, "-m", "mcpify.cli", *args],
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=300,
        )

    assert invoke(["add", "folder", "-n", "handbook", "--path", str(folder)]).returncode == 0
    assert invoke(["refresh", "handbook"]).returncode == 0
    listed = invoke(["list"])
    assert str(folder) in listed.stdout
    shown = invoke(["show", "handbook"])
    assert str(folder) in shown.stdout
    assert invoke(["status"]).returncode == 0
    assert invoke(["remove", "handbook", "--yes"]).returncode == 0
