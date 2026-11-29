"""What the folder connector refuses to read, and how it says so.

Three controls, all of them things the connector used to do silently or not at all:

* **A size limit on one file.** ``_read`` called ``path.read_bytes()`` with no cap, and the
  whole document is then held in memory a second time as text, so a 126 MB ``.txt`` dropped
  into a documents folder was read whole, twice.
* **Exclusion by name.** Nothing was excluded, and the reviewer demonstrated the cost from
  the user's side: a Markdown file planted under ``.git/`` was indexed and searchable after
  one ``mcpify refresh``. In ``.git`` the planted file is specifically an *old version of* a
  document, which is worse than noise.
* **The hard-link hole (sec-F4).** ``_within_root`` is the real control and it works on
  resolved paths, which is what catches a symlink and a Windows junction. It cannot catch a
  *hard link*: a hard link is a second real directory entry for the same file, so one placed
  inside the folder pointing at a file outside it resolves to a path that genuinely is inside
  the root. ``st_nlink`` is the check that sees it, and it is added to ``_within_root``, not
  substituted for it.

And over all three: whatever is declined is **reported**, with its uri and a reason, so a
dropped document is a line an operator reads rather than a count that is quietly one lower.

All fixture documents are fictional.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from mcpify.connectors import get_connector
from mcpify.connectors.folder import (
    EXCLUDED_NAMES,
    MAX_FILE_BYTES,
    FolderConnector,
)

POLICY = "# Heat policy\n\nWork stops above thirty-eight degrees.\n"


def _docs(connector: FolderConnector, root) -> list:
    return list(connector.discover({"path": str(root)}))


def _names(docs) -> set[str]:
    return {doc.title for doc in docs}


@pytest.fixture
def folder(tmp_path):
    root = tmp_path / "handbook"
    root.mkdir()
    (root / "heat.md").write_text(POLICY, encoding="utf-8")
    return root


# ---- the size limit ---------------------------------------------------------------------


def test_the_default_limit_is_past_any_real_document_and_short_of_trouble():
    """A number nobody trips over by accident, stated so a change to it is deliberate."""
    assert MAX_FILE_BYTES == 64 * 1024 * 1024


def test_an_over_size_file_is_skipped_with_its_size_and_the_limit(folder):
    (folder / "enormous.txt").write_bytes(b"x" * 2048)
    connector = FolderConnector(max_file_bytes=1024)
    docs = _docs(connector, folder)
    assert _names(docs) == {"heat"}
    assert len(connector.skipped) == 1
    uri, reason = connector.skipped[0]
    assert uri.endswith("enormous.txt")
    assert "2048" in reason
    assert "1024" in reason


def test_an_over_size_file_does_not_end_the_walk(folder):
    """The good documents on either side of it still arrive.

    The fixture puts the outsized file in the middle of the name order on purpose: a
    connector that raised, or that returned early, would lose ``scaffolding.md``.
    """
    (folder / "aaa.md").write_text(POLICY, encoding="utf-8")
    (folder / "mmm.txt").write_bytes(b"x" * 4096)
    (folder / "scaffolding.md").write_text(POLICY, encoding="utf-8")
    connector = FolderConnector(max_file_bytes=1024)
    assert _names(_docs(connector, folder)) == {"aaa", "heat", "scaffolding"}


def test_a_file_that_grows_past_the_limit_while_being_read_is_skipped(folder, monkeypatch):
    """The cap has to bound the *read*, not a number taken from the path beforehand.

    ``path.stat()`` then ``path.read_bytes()`` is two syscalls against a name, so the size
    checked is not the size read and the read has no ceiling. No attacker is needed: a file
    being appended to while the walk runs -- a log, an export, a sync in progress -- stats
    under the limit and reads over it, and that is the ordinary condition of the folders
    people point mcpify at. On a writable share it is also the adversarial version.

    Simulated by making the handle's first ``read`` return more than ``fstat`` promised,
    which is precisely what a growing file does.
    """
    growing = folder / "growing.txt"
    growing.write_bytes(b"x" * 16)
    real_open = Path.open

    def opener(self, *args, **kwargs):
        handle = real_open(self, *args, **kwargs)
        if self.name != "growing.txt":
            return handle

        class Growing:
            def __init__(self, inner):
                self._inner = inner

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return self._inner.__exit__(*exc)

            def fileno(self):
                return self._inner.fileno()

            def read(self, size=-1):
                return b"y" * (size if size and size > 0 else 2048)

        return Growing(handle)

    monkeypatch.setattr(Path, "open", opener)
    connector = FolderConnector(max_file_bytes=1024)
    docs = _docs(connector, folder)

    assert _names(docs) == {"heat"}
    assert not any(doc.title == "growing" for doc in docs)
    uris = {uri.rsplit("/", 1)[-1]: reason for uri, reason in connector.skipped}
    assert "growing.txt" in uris
    assert "grew past" in uris["growing.txt"]
    # Its own wording, not folded into "cannot be read": the file was read perfectly well
    # and was simply too big by the time it finished.
    assert "cannot be read" not in uris["growing.txt"]


def test_the_read_is_bounded_even_when_it_is_refused(folder, monkeypatch):
    """The backstop must not hold the whole file in order to find out it is too big.

    Pinned on the argument the read is given rather than on the bytes returned, because the
    bytes are what the limit is protecting against: a ``read()`` with no argument, or with
    the file's own length, would defeat the purpose even with the length check in place.
    """
    (folder / "big.txt").write_bytes(b"x" * 64)
    sizes: list[int] = []
    real_open = Path.open

    def opener(self, *args, **kwargs):
        handle = real_open(self, *args, **kwargs)
        if self.name != "big.txt":
            return handle
        real_read = handle.read

        def read(size=-1):
            sizes.append(size)
            return real_read(size)

        handle.read = read  # type: ignore[method-assign]
        return handle

    monkeypatch.setattr(Path, "open", opener)
    _docs(FolderConnector(max_file_bytes=1024), folder)
    assert sizes == [1025]


def test_a_file_at_exactly_the_limit_is_read(folder):
    """The boundary belongs to the allowed side; an off-by-one here silently drops a file."""
    (folder / "exact.txt").write_bytes(b"x" * 1024)
    connector = FolderConnector(max_file_bytes=1024)
    assert "exact" in _names(_docs(connector, folder))
    assert connector.skipped == []


def test_the_limit_is_a_constructor_argument(folder):
    """An operator with a genuinely huge handbook raises it rather than editing the module."""
    (folder / "big.txt").write_bytes(b"x" * 4096)
    assert "big" in _names(_docs(FolderConnector(max_file_bytes=8192), folder))
    assert "big" not in _names(_docs(FolderConnector(max_file_bytes=100), folder))


def test_the_registered_connector_carries_the_default_limit(folder):
    """``get_connector`` takes no arguments, so the default has to be the useful one."""
    (folder / "ordinary.md").write_text(POLICY, encoding="utf-8")
    connector = get_connector("folder")
    assert _names(list(connector.discover({"path": str(folder)}))) == {"heat", "ordinary"}
    assert connector.skipped == []


# ---- exclusion by name ------------------------------------------------------------------


def test_a_document_under_dot_git_is_not_indexed(folder):
    """The reviewer's reproduction, from the connector's side."""
    git = folder / ".git"
    git.mkdir()
    (git / "ORIG_HEAD.md").write_text("# Superseded policy\n\nWork stops above 45 C.\n",
                                      encoding="utf-8")
    connector = FolderConnector()
    assert _names(_docs(connector, folder)) == {"heat"}


def test_node_modules_is_not_walked(folder):
    modules = folder / "node_modules" / "left-pad"
    modules.mkdir(parents=True)
    (modules / "README.md").write_text("# left-pad\n\nPads a string.\n", encoding="utf-8")
    assert _names(_docs(FolderConnector(), folder)) == {"heat"}


def test_an_excluded_directory_is_not_reported_as_a_skip(folder):
    """It is not a dropped document; it is not a document. Reporting it would be noise.

    This separates the two channels on purpose: ``skipped`` is for things an operator may
    want to act on, and ``.git`` is not one of them.
    """
    (folder / ".git").mkdir()
    (folder / ".git" / "HEAD.md").write_text(POLICY, encoding="utf-8")
    connector = FolderConnector()
    _docs(connector, folder)
    assert connector.skipped == []


def test_the_exclusion_list_is_a_constructor_argument(folder):
    """An operator can extend it -- and, deliberately, can also empty it."""
    archive = folder / "archive"
    archive.mkdir()
    (archive / "old.md").write_text(POLICY, encoding="utf-8")
    extended = FolderConnector(excluded_names={*EXCLUDED_NAMES, "archive"})
    assert _names(_docs(extended, folder)) == {"heat"}
    assert _names(_docs(FolderConnector(), folder)) == {"heat", "old"}


def test_a_root_that_is_itself_excluded_by_name_is_still_walked(tmp_path):
    """Pointing mcpify at ``.git`` is a choice; the exclusion is about what is found inside.

    The list filters entries during the walk, never the root the operator named, so an
    operator who really does want that directory indexed is not silently given nothing.
    """
    root = tmp_path / ".git"
    root.mkdir()
    (root / "note.md").write_text(POLICY, encoding="utf-8")
    assert _names(_docs(FolderConnector(), root)) == {"note"}


def test_the_names_excluded_are_version_control_and_build_directories():
    """Stated, so adding to the list is a decision somebody reads rather than a habit."""
    assert {".git", "node_modules", "__pycache__", ".venv"} <= EXCLUDED_NAMES


# ---- sec-F4: the hard link ---------------------------------------------------------------


def _hard_link(link, target) -> bool:
    """Make a hard link, or report that this filesystem will not. ``True`` on success."""
    try:
        os.link(target, link)
    except (OSError, NotImplementedError, AttributeError):
        return False
    return link.exists() and link.stat().st_nlink > 1


def test_a_hard_link_to_a_file_outside_the_root_is_not_read(tmp_path, folder):
    """The hole, and the reason ``_within_root`` cannot close it.

    The link's resolved path is inside the folder -- that is what a hard link *is* -- so the
    resolved-path check passes and the bytes come from outside the folder the operator
    pointed at. The assertion on ``_within_root`` below is the evidence for that claim: it
    says yes, and the document is still not read.
    """
    from mcpify.connectors.folder import _within_root

    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "payroll.md"
    secret.write_text("# Payroll\n\nEvery salary at the Northgate depot.\n", encoding="utf-8")
    link = folder / "innocent.md"
    if not _hard_link(link, secret):
        pytest.skip("this filesystem does not support hard links")

    assert _within_root(link.resolve(), folder.resolve()), (
        "the premise of this test: a hard link resolves to a path inside the root"
    )
    connector = FolderConnector()
    docs = _docs(connector, folder)
    assert _names(docs) == {"heat"}
    assert not any(b"Payroll" in doc.payload for doc in docs)


def test_a_refused_hard_link_is_reported_rather_than_dropped(tmp_path, folder):
    """A security refusal the operator cannot see is a document that mysteriously vanished."""
    outside = tmp_path / "outside"
    outside.mkdir()
    target = outside / "elsewhere.md"
    target.write_text(POLICY, encoding="utf-8")
    link = folder / "linked.md"
    if not _hard_link(link, target):
        pytest.skip("this filesystem does not support hard links")

    connector = FolderConnector()
    _docs(connector, folder)
    assert len(connector.skipped) == 1
    uri, reason = connector.skipped[0]
    assert uri.endswith("linked.md")
    assert "hard link" in reason


def test_a_benign_hard_link_inside_the_root_is_also_refused_and_both_entries_reported():
    """The cost of the check, stated rather than discovered later.

    A hard link whose twin is also inside the folder is harmless, and it is refused anyway:
    the only way to tell it from the leaking case is to enumerate every directory entry of
    the file, and no portable interface offers that. So the conservative answer is taken,
    *both* entries are reported by name, and an operator who meant it can see exactly which
    two paths were declined and why.

    The content used here is unique to these two files. An earlier version of this test
    counted documents matching text the fixture's other file also contained, so it passed
    with the check removed -- the repo's signature defect, found by running the mutation.
    """
    import tempfile

    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary) / "handbook"
        root.mkdir()
        (root / "heat.md").write_text(POLICY, encoding="utf-8")
        real = root / "aaa-real.md"
        real.write_text("# Ventilation\n\nLocal exhaust is proved before each shift.\n",
                        encoding="utf-8")
        link = root / "zzz-copy.md"
        if not _hard_link(link, real):
            pytest.skip("this filesystem does not support hard links")

        connector = FolderConnector()
        docs = _docs(connector, root)
        assert not any(b"Ventilation" in doc.payload for doc in docs)
        assert _names(docs) == {"heat"}
        refused = {uri.rsplit("/", 1)[-1] for uri, _reason in connector.skipped}
        assert refused == {"aaa-real.md", "zzz-copy.md"}


def test_an_ordinary_file_has_one_directory_entry_and_is_read(folder):
    """The control for the test above: the check must not refuse normal files.

    Without this, a connector that refused *everything* would pass every assertion in this
    section -- the fixture's shape rather than the behaviour.
    """
    connector = FolderConnector()
    assert _names(_docs(connector, folder)) == {"heat"}
    assert connector.skipped == []
    assert (folder / "heat.md").stat().st_nlink == 1


# ---- read failures are reported ----------------------------------------------------------


def test_a_file_that_cannot_be_read_is_reported_with_its_uri(folder, monkeypatch):
    """CLI-F9 at its source: ``_read`` returned ``None`` and the file left no trace.

    The failure is injected rather than made with an ACL, because a real permission denial
    is not reproducible across the two operating systems CI runs.
    """
    denied = folder / "restricted.md"
    denied.write_text(POLICY, encoding="utf-8")
    real_open = Path.open

    def opener(self, *args, **kwargs):
        if self.name == "restricted.md":
            raise PermissionError(13, "Permission denied")
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", opener)
    connector = FolderConnector()
    docs = _docs(connector, folder)
    assert _names(docs) == {"heat"}
    assert len(connector.skipped) == 1
    uri, reason = connector.skipped[0]
    assert uri.endswith("restricted.md")
    assert "cannot be read" in reason


def test_a_directory_that_cannot_be_listed_is_reported_and_ends_completeness(
    folder, monkeypatch
):
    """And the second half matters more: the walk must admit it did not see everything.

    ``discovery_complete`` is what the ingest pipeline requires before it will treat an
    undiscovered document as deleted. A directory it could not list makes everything inside
    look undiscovered, so this flag is the thing standing between an ACL hiccup and the
    deletion of real content.
    """
    from pathlib import Path

    locked = folder / "restricted"
    locked.mkdir()
    (locked / "inside.md").write_text(POLICY, encoding="utf-8")
    real_iterdir = Path.iterdir

    def iterdir(self):
        if self.name == "restricted":
            raise PermissionError(13, "Permission denied")
        return real_iterdir(self)

    monkeypatch.setattr(Path, "iterdir", iterdir)
    connector = FolderConnector()
    assert _names(_docs(connector, folder)) == {"heat"}
    assert connector.discovery_complete is False
    assert any("cannot be listed" in reason for _uri, reason in connector.skipped)


def test_a_clean_walk_reports_itself_complete(folder):
    connector = FolderConnector()
    _docs(connector, folder)
    assert connector.discovery_complete is True
    assert connector.skipped == []


def test_discovery_complete_is_false_until_the_walk_has_finished(folder):
    """It is read after the iterator is exhausted, so an abandoned walk must not claim it.

    A generator consumed half way is exactly the shape of a killed refresh, and a stale
    ``True`` there would authorise a deletion pass on a partial picture.
    """
    (folder / "second.md").write_text(POLICY, encoding="utf-8")
    connector = FolderConnector()
    documents = connector.discover({"path": str(folder)})
    assert connector.discovery_complete is False
    next(iter(documents))
    assert connector.discovery_complete is False
    list(documents)
    assert connector.discovery_complete is True


def test_a_link_out_of_the_folder_is_now_reported_too(tmp_path, folder):
    """The existing control, with the reporting the rest of this file adds.

    The refusal itself is pinned in ``tests/test_connector_folder.py``; what is new is that
    it is no longer invisible.
    """
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "elsewhere.md").write_text(POLICY, encoding="utf-8")
    link = folder / "shortcut"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("this platform does not allow creating symlinks here")

    connector = FolderConnector()
    assert _names(_docs(connector, folder)) == {"heat"}
    assert any("outside the source folder" in reason for _u, reason in connector.skipped)


# ---- and through the CLI -----------------------------------------------------------------


def test_the_cli_counts_and_prints_a_read_failure(tmp_path, model_dir, folder):
    """CLI-F9 end to end: "indexed 1 documents" with no mention of the one that failed.

    Run as a subprocess so the failure is injected into the real pipeline through a
    ``sitecustomize``-free route: the folder holds a directory the process cannot list.
    """
    locked = folder / "restricted"
    locked.mkdir()
    (locked / "inside.md").write_text(POLICY, encoding="utf-8")

    env = dict(os.environ)
    env["MCPIFY_DATA_DIR"] = str(tmp_path / "data")
    env["MCPIFY_EMBEDDING_MODEL_PATH"] = str(model_dir)
    env["PYTHONPATH"] = str(tmp_path / "shim") + os.pathsep + env.get("PYTHONPATH", "")
    shim = tmp_path / "shim"
    shim.mkdir()
    # ``sitecustomize`` and not ``usercustomize``: ``site`` imports the first
    # unconditionally from sys.path, and the second only when the user site directory is
    # enabled, which it is not inside a virtualenv.
    (shim / "sitecustomize.py").write_text(
        "from pathlib import Path\n"
        "_real = Path.iterdir\n"
        "def iterdir(self):\n"
        "    if self.name == 'restricted':\n"
        "        raise PermissionError(13, 'Permission denied')\n"
        "    return _real(self)\n"
        "Path.iterdir = iterdir\n",
        encoding="utf-8",
    )

    def run(args):
        return subprocess.run(
            [sys.executable, "-m", "mcpify.cli", *args],
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )

    assert run(["add", "folder", "-n", "h", "--path", str(folder)]).returncode == 0
    refreshed = run(["refresh", "--all"])
    assert refreshed.returncode == 0, refreshed.stderr
    assert "skipped 1" in refreshed.stdout
    assert "cannot be listed" in refreshed.stderr
