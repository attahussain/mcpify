"""An infrastructure failure is an ``error:`` line, not a Rich traceback.

CLI-F3. Three reproductions, all exit 1 and all a raw traceback before this:

* a concurrent refresh -- a LanceDB commit conflict, whose message **leaks**
  ``C:\\Users\\runneradmin\\.cargo`` build paths from inside the Rust crate into the user's
  terminal;
* a folder that has stopped existing, raising ``ConnectorConfigError``;
* a corrupt registry, ``sqlite3.DatabaseError: file is not a database``, which does not name
  the file -- and the file is the only thing the reader needs, because the fix is to move it
  aside.

``_fail`` already produced exactly the right shape and nothing routed these through it,
because ``main()`` was one line: ``app()``.

The division these tests pin is as important as the handling. A failure of the *environment*
becomes one line beginning ``error:`` and exit 1. A defect in *mcpify* keeps its traceback,
because that is what makes it reportable, and the two have to stay distinguishable from
outside. ``test_a_programmer_error_is_not_dressed_up_as_an_environment_failure`` is the test
that holds the second half.

CLI-F4 (= bugs-F8) lives here too: ``refresh --all`` abandoned every remaining source on the
first failure and printed *nothing at all* -- not even the sources that had already
succeeded. ``--all`` is what the Quickstart teaches.

All fixture documents are fictional.
"""

import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from mcpify import cli
from mcpify.config import ENV_DATA_DIR, ENV_EMBEDDING_MODEL_PATH
from mcpify.connectors import ConnectorConfigError

SRC = str(Path(__file__).resolve().parents[1] / "src")

HEAT = "# Heat policy\n\nWork at the Northgate depot stops above thirty-eight degrees.\n"


# ---- fixtures ---------------------------------------------------------------------------


@pytest.fixture
def data_dir(tmp_path):
    return tmp_path / "data"


@pytest.fixture
def env(data_dir, model_dir):
    environment = dict(os.environ)
    environment[ENV_DATA_DIR] = str(data_dir)
    environment[ENV_EMBEDDING_MODEL_PATH] = str(model_dir)
    environment["PYTHONPATH"] = SRC + os.pathsep + environment.get("PYTHONPATH", "")
    return environment


@pytest.fixture
def run(env):
    """The CLI as a real process, through ``main()`` -- which is where the handler lives.

    ``CliRunner`` invokes ``app`` directly and never reaches ``main``, so a test of the
    top-level handler written with it would be testing nothing.
    """

    def invoke(args: list[str]) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-m", "mcpify.cli", *args],
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=300,
        )

    return invoke


@pytest.fixture
def folder(tmp_path):
    root = tmp_path / "handbook"
    root.mkdir()
    (root / "heat.md").write_text(HEAT, encoding="utf-8")
    return root


# ---- CLI-F3: the three reproductions -----------------------------------------------------


def test_a_folder_that_has_stopped_existing_is_an_error_line(run, folder, tmp_path):
    """``add`` validates, so this is the state a folder reaches *after* it was registered."""
    assert run(["add", "folder", "-n", "handbook", "--path", str(folder)]).returncode == 0
    (folder / "heat.md").unlink()
    folder.rmdir()

    finished = run(["refresh", "--all"])
    assert finished.returncode != 0
    assert "Traceback" not in finished.stderr
    assert "error:" in finished.stderr
    # "not a directory" was also the message for a path that is not there at all, which sent
    # people looking for the wrong mistake; a typo read as a permissions problem.
    assert "no such directory" in finished.stderr
    assert str(folder) in finished.stderr


def test_a_corrupt_registry_is_an_error_line_that_names_the_file(run, data_dir):
    """sqlite3 never says which file, and the file is the whole of what the reader needs."""
    data_dir.mkdir(parents=True)
    registry = data_dir / "mcpify.db"
    registry.write_bytes(b"this is not a database, it is a note about one\n")

    finished = run(["list"])
    assert finished.returncode != 0
    assert "Traceback" not in finished.stderr
    assert finished.stderr.startswith("error:")
    assert str(registry) in finished.stderr
    assert finished.stdout == ""


def test_a_concurrent_ingest_is_an_error_line_and_does_not_leak_build_paths(
    monkeypatch, capsys
):
    """The one that leaked ``C:\\Users\\runneradmin\\.cargo`` into a user's terminal.

    Driven through ``main`` with a raised ``ConcurrentIngestError`` rather than by holding
    the lock for real: the ingest lock's timeout is five minutes by design (wave 1), and a
    test that waited it out would cost more than the whole suite. What is under test is the
    routing -- wave 1 wrote that message to be printed as-is, and nothing printed it.
    """
    from mcpify.ingest import ConcurrentIngestError

    message = "another ingest is using C:\\Users\\me\\.mcpify and did not finish within 300s"

    def boom():
        raise ConcurrentIngestError(message)

    monkeypatch.setattr(cli, "app", boom)
    with pytest.raises(SystemExit) as exit_info:
        cli.main()

    assert exit_info.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == f"error: {message}\n"


def test_a_connector_config_error_is_handled_through_main(monkeypatch, capsys):
    def boom():
        raise ConnectorConfigError("not a directory: /nowhere")

    monkeypatch.setattr(cli, "app", boom)
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == 1
    assert capsys.readouterr().err == "error: not a directory: /nowhere\n"


def test_an_os_error_is_handled_through_main(monkeypatch, capsys):
    """A full disk, a vanished directory, a denied file: the machine, not the program."""

    def boom():
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(cli, "app", boom)
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == 1
    assert "No space left on device" in capsys.readouterr().err


def test_a_sqlite_error_without_settings_still_reports_something(monkeypatch, capsys):
    """The message builder must not be able to fail while reporting a failure."""

    def no_settings():
        raise RuntimeError("settings are unavailable")

    monkeypatch.setattr(cli, "_settings", no_settings)
    assert "not a database" in cli._infrastructure_message(
        sqlite3.DatabaseError("file is not a database")
    )


# ---- the other half: a defect here is not dressed up --------------------------------------


def test_a_programmer_error_is_not_dressed_up_as_an_environment_failure(monkeypatch):
    """The distinction the docstring promises, held from outside.

    A ``TypeError`` in mcpify is a bug in mcpify. Turning it into a tidy ``error:`` line
    would make it harder to report and no easier to live with, and would make the two
    outcomes indistinguishable -- so one line means the environment, a traceback means a
    defect here.
    """

    def boom():
        raise TypeError("unsupported operand type(s)")

    monkeypatch.setattr(cli, "app", boom)
    with pytest.raises(TypeError):
        cli.main()


def test_a_keyboard_interrupt_passes_straight_through(monkeypatch):
    """Ctrl-C is a decision, not a failure, and it is a ``BaseException``."""

    def boom():
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "app", boom)
    with pytest.raises(KeyboardInterrupt):
        cli.main()


def test_a_normal_exit_is_left_alone(monkeypatch):
    """``app()`` exits through ``SystemExit`` on every ordinary run, including a success."""

    def quietly():
        raise SystemExit(0)

    monkeypatch.setattr(cli, "app", quietly)
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == 0


def test_concurrent_ingest_is_not_handled_before_the_module_is_imported(monkeypatch):
    """The lazy lookup is a real mechanism and this is what keeps it honest.

    ``ConcurrentIngestError`` is found through ``sys.modules`` so that ``mcpify list`` does
    not pay several seconds of ONNX and Arrow to import the class. If ``mcpify.ingest`` has
    not been imported, nothing can have raised it -- and the handled set must not pretend
    otherwise, because a ``RuntimeError`` superclass appearing in it by accident would start
    swallowing ordinary runtime errors.

    The unimported state is simulated with ``setitem(..., None)`` rather than by deleting the
    entry and letting the module be imported again. The first version of this test did
    delete it, and re-importing left ``mcpify.ingest`` bound to a *second* module object on
    the parent package: every other test file's module-level ``from mcpify.ingest import
    Ingestor`` then held a class whose globals nobody could patch, and two tests in
    ``test_ingest_reconcile.py`` failed in the full suite while passing alone.
    """
    import mcpify.ingest

    assert mcpify.ingest.ConcurrentIngestError in cli._handled_classes()

    monkeypatch.setitem(sys.modules, "mcpify.ingest", None)
    handled = cli._handled_classes()
    assert mcpify.ingest.ConcurrentIngestError not in handled
    assert not any(issubclass(RuntimeError, klass) for klass in handled)


# ---- CLI-F4: --all reports every source --------------------------------------------------


def test_refresh_all_continues_past_a_failing_source(run, tmp_path):
    """Three sources, the middle one broken: the other two must still be indexed and said.

    The names are chosen so the broken source is neither first nor last in the registry's
    ordering (by name), because a loop that stopped on the failure would still report the
    first source and a loop that reported nothing until the end would still report the last.
    """
    good_one = tmp_path / "alpha"
    good_one.mkdir()
    (good_one / "heat.md").write_text(HEAT, encoding="utf-8")
    broken = tmp_path / "bravo"
    broken.mkdir()
    (broken / "heat.md").write_text(HEAT, encoding="utf-8")
    good_two = tmp_path / "charlie"
    good_two.mkdir()
    (good_two / "heat.md").write_text(HEAT, encoding="utf-8")

    for name, path in (("alpha", good_one), ("bravo", broken), ("charlie", good_two)):
        assert run(["add", "folder", "-n", name, "--path", str(path)]).returncode == 0
    (broken / "heat.md").unlink()
    broken.rmdir()

    finished = run(["refresh", "--all"])

    assert finished.returncode != 0, "a run with a failed source must not exit zero"
    assert "Traceback" not in finished.stderr
    # Every source reported, by name, on stdout.
    for name in ("alpha", "bravo", "charlie"):
        assert name in finished.stdout, finished.stdout
    assert "alpha: indexed 1 documents" in finished.stdout
    assert "charlie: indexed 1 documents" in finished.stdout
    assert "bravo: failed" in finished.stdout
    # The outcome is on stdout and the reason is on stderr: every source is reported in the
    # data channel, and no error message is written to it.
    assert "no such directory" not in finished.stdout
    assert "no such directory" in finished.stderr
    # And a summary saying how many, so a script does not have to parse the lines.
    assert "1 of 3" in finished.stderr

    listed = run(["list"])
    assert "ready" in listed.stdout
    assert "error" in listed.stdout


def test_refresh_all_exits_zero_when_every_source_works(run, tmp_path):
    """The control: the new non-zero path must not fire on a clean run."""
    for name in ("alpha", "bravo"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "heat.md").write_text(HEAT, encoding="utf-8")
        assert run(["add", "folder", "-n", name, "--path", str(folder)]).returncode == 0
    finished = run(["refresh", "--all"])
    assert finished.returncode == 0, finished.stderr
    assert "failed" not in finished.stdout


def test_a_single_sources_failure_is_also_an_error_line(run, folder):
    assert run(["add", "folder", "-n", "handbook", "--path", str(folder)]).returncode == 0
    (folder / "heat.md").unlink()
    folder.rmdir()
    finished = run(["refresh", "--all"])
    assert finished.returncode != 0
    assert "handbook: failed" in finished.stdout
    assert finished.stderr.rstrip().endswith("handbook")


# ---- the logging posture ------------------------------------------------------------------


def test_the_package_installs_only_a_null_handler():
    """A library configures no handlers. ``logging.lastResort`` was the alternative.

    An unprefixed, unformatted warning on stderr from inside an application that had not
    configured logging is indistinguishable from the program's own output -- and there was
    no ``basicConfig`` anywhere in ``src/`` to replace it.
    """
    import importlib
    import logging

    importlib.import_module("mcpify")
    handlers = logging.getLogger("mcpify").handlers
    assert any(isinstance(h, logging.NullHandler) for h in handlers)


def test_no_module_in_the_package_configures_logging_at_import_time():
    """``basicConfig`` in a library configures the root logger of whatever imported it."""
    import ast

    package = Path(SRC) / "mcpify"
    offenders = []
    for module in sorted(package.rglob("*.py")):
        tree = ast.parse(module.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "basicConfig"
            ):
                offenders.append(module.name)
    assert offenders == []


def test_the_cli_sends_library_logs_to_stderr_with_a_prefix(run, folder, monkeypatch):
    """At INFO, the connector's own account of the walk is readable and clearly labelled."""
    assert run(["add", "folder", "-n", "handbook", "--path", str(folder)]).returncode == 0
    (folder / "huge.txt").write_bytes(b"x" * 4096)

    finished = subprocess.run(
        [sys.executable, "-m", "mcpify.cli", "refresh", "--all"],
        env={
            **os.environ,
            ENV_DATA_DIR: str(folder.parent / "data"),
            "MCPIFY_LOG_LEVEL": "INFO",
            "PYTHONPATH": SRC + os.pathsep + os.environ.get("PYTHONPATH", ""),
        },
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=300,
    )
    # Whatever the outcome, any log line that appears is prefixed and on stderr.
    assert "mcpify: " not in finished.stdout
    if "INFO" in finished.stderr:
        assert "mcpify: INFO:" in finished.stderr


def test_a_warning_level_run_does_not_print_the_skip_twice(run, folder):
    """The skip is reported as a message; logging it at WARNING too would be the same
    sentence twice, which is why the connector's skips log at INFO."""
    assert run(["add", "folder", "-n", "handbook", "--path", str(folder)]).returncode == 0
    (folder / "broken.docx").write_bytes(b"this is not a docx")
    finished = run(["refresh", "--all"])
    assert finished.returncode == 0, finished.stderr
    assert finished.stderr.count("broken.docx") == 1
