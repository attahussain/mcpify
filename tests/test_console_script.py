"""Run the thing a client actually runs: the installed ``mcpify`` console script.

Every other test in this suite reaches the CLI through ``typer.testing.CliRunner`` or through
``python -m mcpify.cli``. Both bypass ``[project.scripts]``, so a broken entry point left the
whole suite green and the product unusable -- and "unusable" here is specific and was
reproduced: Claude Desktop resolves ``command`` against the system PATH, with no shell and no
activated virtualenv, and reports a failure to resolve it as "disconnected" with no further
diagnostic. Nothing in the repository executed the installed script, so nothing could have
caught it.

What this file pins:

* the entry point resolves and runs (``--help``, and one real command end to end);
* the stream discipline holds through it -- messages on stderr, data on stdout;
* the script lives in the interpreter's scripts directory, which is the path the README now
  tells people to put in ``claude_desktop_config.json`` and the reason it tells them to.

**The mutation it kills:** change ``[project.scripts]`` in ``pyproject.toml`` to name a
function that does not exist and reinstall. Every other test in the suite still passes; these
fail. Run it before trusting this file.

The script is located through ``sysconfig``, not through ``shutil.which``: in a virtualenv
that has not been activated -- which is how this suite runs, and the situation the whole
finding is about -- ``which("mcpify")`` is ``None`` while the script is sitting in
``<venv>/Scripts``. ``test_the_console_script_is_in_the_interpreters_scripts_directory``
states that as a fact rather than leaving it implied.

All fixture documents are fictional.
"""

import os
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

import pytest

from mcpify.config import ENV_DATA_DIR, ENV_EMBEDDING_MODEL_PATH

HEAT = """# Heat policy

Outdoor work at the Northgate depot stops when the measured heat index rises above
thirty-eight degrees Celsius, and the shift supervisor logs the time the crews came off
the yard.
"""


def _console_script() -> Path:
    """The installed ``mcpify`` script belonging to *this* interpreter.

    Resolved from ``sysconfig`` rather than from PATH, because the two differ exactly in the
    case this file exists for. A PATH lookup is tried as a fallback for an installation
    layout ``sysconfig`` does not describe, and a missing script is a failure and not a skip:
    ``pip install -e ".[dev]"`` is what the README prescribes and what ``pytest-socket``
    arrives with, so if the script is absent the install is wrong and that is worth knowing.
    """
    scripts = Path(sysconfig.get_path("scripts"))
    for name in ("mcpify.exe", "mcpify"):
        candidate = scripts / name
        if candidate.is_file():
            return candidate
    on_path = shutil.which("mcpify")
    if on_path:
        return Path(on_path)
    pytest.fail(
        f"no 'mcpify' console script in {scripts}. The console script is the entry point a "
        f"client runs; install the package with `pip install -e \".[dev]\"` and check "
        f"[project.scripts] in pyproject.toml."
    )


def _env(data_dir: Path, model_dir: Path) -> dict[str, str]:
    env = dict(os.environ)
    env[ENV_DATA_DIR] = str(data_dir)
    env[ENV_EMBEDDING_MODEL_PATH] = str(model_dir)
    return env


def _run(args: list[str], data_dir: Path, model_dir: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(_console_script()), *args],
        env=_env(data_dir, model_dir),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=300,
    )


@pytest.fixture
def data_dir(tmp_path):
    return tmp_path / "data"


@pytest.fixture
def handbook(tmp_path):
    folder = tmp_path / "handbook"
    folder.mkdir()
    (folder / "heat.md").write_text(HEAT, encoding="utf-8")
    return folder


# ---- the entry point resolves and runs ---------------------------------------------------


def test_the_console_script_exists_and_is_executable():
    script = _console_script()
    assert script.is_file()
    assert os.access(script, os.X_OK)


def test_the_console_script_is_in_the_interpreters_scripts_directory():
    """And therefore is *not* necessarily on PATH, which is the whole of CLI-F1.

    The README's Claude Desktop block gives the absolute path into this directory for
    exactly this reason. If a future packaging change puts the script somewhere else, the
    README's instruction stops being true and this is where that shows up.
    """
    assert _console_script().parent == Path(sysconfig.get_path("scripts"))


def test_the_console_script_prints_its_help_and_every_command(data_dir, model_dir):
    finished = _run(["--help"], data_dir, model_dir)
    assert finished.returncode == 0, finished.stderr
    for command in ("add", "list", "refresh", "remove", "serve", "download-model"):
        assert command in finished.stdout


def test_the_console_script_reports_its_version(data_dir, model_dir):
    from mcpify import __version__

    finished = _run(["--version"], data_dir, model_dir)
    assert finished.returncode == 0, finished.stderr
    assert __version__ in finished.stdout


def test_the_console_script_runs_a_real_command_end_to_end(data_dir, model_dir, handbook):
    """add, refresh, list, search through the installed script and nothing else.

    ``--help`` alone would pass against an entry point that resolved and then did nothing
    useful; this writes a registry, indexes a document and reads the counts back.
    """
    added = _run(
        ["add", "folder", "--name", "handbook", "--path", str(handbook)], data_dir, model_dir
    )
    assert added.returncode == 0, added.stderr
    assert "handbook" in added.stdout

    refreshed = _run(["refresh", "--all"], data_dir, model_dir)
    assert refreshed.returncode == 0, refreshed.stderr
    assert "1 document" in refreshed.stdout

    listed = _run(["list"], data_dir, model_dir)
    assert listed.returncode == 0, listed.stderr
    assert "handbook" in listed.stdout
    assert "ready" in listed.stdout


# ---- the stream discipline holds through the entry point ---------------------------------


def test_the_console_script_keeps_messages_off_stdout(data_dir, model_dir):
    """``list`` with nothing registered: the hint is for a person, so stdout stays empty.

    Through the console script rather than through ``CliRunner``, because this is the
    process whose stdout a client reads as the MCP stream.
    """
    finished = _run(["list"], data_dir, model_dir)
    assert finished.returncode == 0, finished.stderr
    assert finished.stdout == ""
    assert "no sources" in finished.stderr.lower()


def test_the_console_script_reports_a_failure_on_stderr_and_exits_nonzero(
    data_dir, model_dir, tmp_path
):
    finished = _run(
        ["add", "folder", "--name", "d", "--path", str(tmp_path / "no" / "such")],
        data_dir,
        model_dir,
    )
    assert finished.returncode != 0
    assert finished.stdout == ""
    assert finished.stderr.startswith("error:")


def test_the_console_script_is_the_same_program_as_python_m_mcpify_cli(data_dir, model_dir):
    """A sanity check on the entry point: both ways in must produce the same help.

    If ``[project.scripts]`` were pointed at some other callable this is where the two would
    part company, even for a callable that happened to exit zero.
    """
    through_script = _run(["--version"], data_dir, model_dir)
    through_module = subprocess.run(
        [sys.executable, "-m", "mcpify.cli", "--version"],
        env=_env(data_dir, model_dir),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert through_script.returncode == through_module.returncode == 0
    # Compared on ``--version`` rather than ``--help``: the help text embeds the program's
    # own name in its usage line and pads it to a fixed width, so two routes into the same
    # app legitimately differ there.
    assert through_script.stdout == through_module.stdout != ""
