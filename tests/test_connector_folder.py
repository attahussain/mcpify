"""Tests for the connector protocol, its registry, and the local folder connector.

Most of this file is about the two ways a folder walk goes wrong: a link that points back at
an ancestor, which makes the traversal endless, and a link that points out of the configured
folder, which makes mcpify read a file the operator never pointed it at.

Both are tested three ways, because no single way is available everywhere:

* with a real symlink, which needs ``SeCreateSymbolicLinkPrivilege`` on Windows and is
  skipped with that named reason when the account does not hold it;
* with a Windows *directory junction*, which needs no privilege, is resolved by
  ``Path.resolve`` exactly as a symlink is, and -- unlike a symlink -- is **not** reported by
  ``os.path.islink``, so it would walk straight past a guard that looked for links instead of
  resolving paths;
* directly against ``_within_root`` with crafted paths, which needs no filesystem support at
  all and so proves the guard itself on any machine.

The loop tests take a bounded number of documents rather than the whole iterator: a broken
guard should fail the test, not hang the suite.

All fixture documents are fictional.
"""

import hashlib
import os
import subprocess
import sys
from itertools import islice
from pathlib import Path

import pytest

from mcpify.connectors import ConnectorConfigError, get_connector, register_connector
from mcpify.connectors.folder import CONTENT_TYPES, FolderConnector, _within_root
from mcpify.extract import SUPPORTED_CONTENT_TYPES, SUPPORTED_SUFFIXES

SRC = str(Path(__file__).resolve().parents[1] / "src")

A_MD = "Northgate depot notes. Every reference in this file is fictional.\n"
B_TXT = "Scaffold towers are inspected before the first shift of the day.\n"
C_HTML = "<html><body><p>The canteen serves a cooked meal from eleven thirty.</p></body></html>"


def _discover(folder, **config):
    return list(FolderConnector().discover({"path": str(folder), **config}))


def _uris(folder, **config):
    return [d.uri for d in _discover(folder, **config)]


def _link_to_directory(link: Path, target: Path) -> str:
    """Link ``link`` to the directory ``target``; return which kind of link was created.

    Falls back to a directory junction, which needs no privilege, and skips the test only if
    neither form is available -- naming the limitation in the skip reason.
    """
    try:
        os.symlink(target, link, target_is_directory=True)
        return "symlink"
    except (OSError, NotImplementedError):
        pass
    if os.name == "nt":
        done = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(target)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if done.returncode == 0:
            return "junction"
    pytest.skip(
        "no directory link available here: os.symlink needs SeCreateSymbolicLinkPrivilege "
        "on Windows, and mklink /J was unavailable too. _within_root is tested directly."
    )


def _link_to_file(link: Path, target: Path) -> str:
    try:
        os.symlink(target, link)
        return "symlink"
    except (OSError, NotImplementedError):
        pytest.skip(
            "no file symlink available here: os.symlink needs "
            "SeCreateSymbolicLinkPrivilege on Windows and there is no unprivileged "
            "equivalent for a single file -- a junction links only directories, and a hard "
            "link is indistinguishable from the file itself by path. The escape guard is "
            "still proven by test_a_directory_link_out_of_the_root_is_not_followed and by "
            "the _within_root tests."
        )


@pytest.fixture
def tmp_folder(tmp_path):
    """Three supported documents, flat, named so that sorted order is a.md, b.txt, c.html."""
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "a.md").write_bytes(A_MD.encode("utf-8"))
    (folder / "b.txt").write_bytes(B_TXT.encode("utf-8"))
    (folder / "c.html").write_bytes(C_HTML.encode("utf-8"))
    return folder


@pytest.fixture
def tmp_folder_with_binary(tmp_folder):
    (tmp_folder / "image.bin").write_bytes(bytes(range(256)))
    (tmp_folder / "notes.odt").write_bytes(b"not a format extraction handles")
    return tmp_folder


@pytest.fixture
def secret_file(tmp_path):
    """A readable file outside any source folder. Nothing should ever reach it."""
    secret = tmp_path / "elsewhere" / "secret.md"
    secret.parent.mkdir(parents=True)
    secret.write_text("Fictional payroll figures that no source points at.\n", encoding="utf-8")
    return secret


# ---- the tests from the task brief ----


def test_discover_yields_one_rawdoc_per_supported_file(tmp_folder):
    assert len(list(FolderConnector().discover({"path": str(tmp_folder)}))) == 3


def test_unsupported_extensions_are_skipped(tmp_folder_with_binary):
    uris = [d.uri for d in FolderConnector().discover({"path": str(tmp_folder_with_binary)})]
    assert not any(u.endswith(".bin") for u in uris)
    assert not any(u.endswith(".odt") for u in uris)
    assert len(uris) == 3


def test_content_hash_changes_when_file_changes(tmp_folder):
    # Identified by uri rather than by taking the first document: the brief's ``next(...)``
    # form silently depends on a.md happening to be walked first.
    target = (tmp_folder / "a.md").resolve().as_uri()
    before = {d.uri: d.content_hash for d in _discover(tmp_folder)}[target]
    (tmp_folder / "a.md").write_text("different")
    after = {d.uri: d.content_hash for d in _discover(tmp_folder)}[target]
    assert before != after


def test_validate_rejects_missing_directory():
    with pytest.raises(ConnectorConfigError):
        FolderConnector().validate({"path": "/no/such/dir"})


def test_get_connector_returns_registered_type():
    assert get_connector("folder").type_name == "folder"


# ---- what a discovered document carries ----


def test_rawdoc_fields_describe_the_file(tmp_folder):
    doc = {d.uri: d for d in _discover(tmp_folder)}[(tmp_folder / "b.txt").resolve().as_uri()]
    assert doc.payload == B_TXT.encode("utf-8")
    assert doc.content_type == "text/plain"
    assert doc.title == "b"
    assert doc.content_hash == hashlib.sha256(B_TXT.encode("utf-8")).hexdigest()


def test_uri_is_a_file_uri_for_the_real_path(tmp_folder):
    assert _uris(tmp_folder) == [
        (tmp_folder / name).resolve().as_uri() for name in ("a.md", "b.txt", "c.html")
    ]


def test_content_hash_is_sha256_of_the_bytes_not_of_their_size(tmp_folder):
    # Same length, different bytes: a hash over anything but the content collides here.
    (tmp_folder / "alpha.md").write_bytes(b"aaaaa")
    (tmp_folder / "bravo.md").write_bytes(b"bbbbb")
    hashes = {d.uri: d.content_hash for d in _discover(tmp_folder)}
    assert (
        hashes[(tmp_folder / "alpha.md").resolve().as_uri()]
        != hashes[(tmp_folder / "bravo.md").resolve().as_uri()]
    )


def test_content_hash_is_stable_across_two_walks(tmp_folder):
    assert {d.uri: d.content_hash for d in _discover(tmp_folder)} == {
        d.uri: d.content_hash for d in _discover(tmp_folder)
    }


def test_every_supported_suffix_is_discovered(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    for suffix in CONTENT_TYPES:
        (folder / f"doc{suffix}").write_bytes(b"payload")
    types = {d.content_type for d in _discover(folder)}
    assert len(_discover(folder)) == len(CONTENT_TYPES)
    assert types == set(CONTENT_TYPES.values())


def test_the_connector_offers_only_formats_extraction_can_read(tmp_folder):
    # The drift guard between Task 2 and this connector: discovering a file nothing can
    # extract would turn every walk into a stream of ExtractionErrors in Task 11.
    assert set(CONTENT_TYPES) == set(SUPPORTED_SUFFIXES)
    assert set(CONTENT_TYPES.values()) <= set(SUPPORTED_CONTENT_TYPES)


# ---- walking ----


def test_documents_in_subdirectories_are_discovered(tmp_folder):
    nested = tmp_folder / "2026" / "april"
    nested.mkdir(parents=True)
    (nested / "report.md").write_text("April service window.\n", encoding="utf-8")
    assert (nested / "report.md").resolve().as_uri() in _uris(tmp_folder)


def test_an_empty_folder_yields_nothing(tmp_path):
    folder = tmp_path / "empty"
    folder.mkdir()
    assert _discover(folder) == []


def test_a_folder_of_only_unsupported_files_yields_nothing(tmp_path):
    folder = tmp_path / "binaries"
    folder.mkdir()
    (folder / "a.bin").write_bytes(b"\x00\x01")
    assert _discover(folder) == []


def test_the_order_is_the_same_on_every_walk(tmp_folder):
    (tmp_folder / "sub").mkdir()
    (tmp_folder / "sub" / "d.md").write_text("Nested.\n", encoding="utf-8")
    assert _uris(tmp_folder) == _uris(tmp_folder)


def test_discovery_does_not_modify_the_folder(tmp_folder):
    def snapshot():
        return sorted(
            (str(p.relative_to(tmp_folder)), p.stat().st_size, p.stat().st_mtime_ns)
            for p in tmp_folder.rglob("*")
        )

    before = snapshot()
    _discover(tmp_folder)
    assert snapshot() == before


# ---- config validation ----


@pytest.mark.parametrize(
    "config",
    [{}, {"path": ""}, {"path": "   "}, {"path": None}, {"path": 7}, {"folder": "/data"}],
)
def test_validate_rejects_a_config_without_a_usable_path(config):
    with pytest.raises(ConnectorConfigError):
        FolderConnector().validate(config)


def test_validate_rejects_a_path_that_is_a_file(tmp_folder):
    with pytest.raises(ConnectorConfigError):
        FolderConnector().validate({"path": str(tmp_folder / "a.md")})


def test_validate_accepts_a_real_directory(tmp_folder):
    assert FolderConnector().validate({"path": str(tmp_folder)}) is None


def test_discover_rejects_a_bad_config_before_it_is_iterated(tmp_folder):
    # A plain generator would defer this to the first ``next``, so an ingest would report a
    # typo in the path as a failure of the first document instead of of the source.
    with pytest.raises(ConnectorConfigError):
        FolderConnector().discover({"path": str(tmp_folder / "nope")})


# ---- the connector registry ----


def test_get_connector_returns_an_instance_of_the_registered_class():
    assert isinstance(get_connector("folder"), FolderConnector)


def test_get_connector_rejects_an_unknown_type():
    with pytest.raises(KeyError):
        get_connector("sharepoint")


def test_register_connector_makes_a_new_type_available():
    class StubConnector:
        type_name = "stub-for-tests"

        def validate(self, config):
            return None

        def discover(self, config):
            return iter(())

    register_connector(StubConnector)
    try:
        assert isinstance(get_connector("stub-for-tests"), StubConnector)
    finally:
        from mcpify.connectors import _REGISTRY

        del _REGISTRY["stub-for-tests"]


def test_register_connector_rejects_a_class_without_a_type_name():
    class Nameless:
        pass

    with pytest.raises(ValueError):
        register_connector(Nameless)


def test_importing_the_package_is_enough_to_find_the_folder_connector():
    # Task 11 looks a connector up by ``source.type``; it must not have to know which module
    # to import first.
    code = (
        f"import sys; sys.path.insert(0, {SRC!r})\n"
        "import mcpify.connectors as c\n"
        "print(c.get_connector('folder').type_name)\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=True
    )
    assert done.stdout.strip() == "folder"


# ---- the containment guard, proven directly ----


def test_within_root_accepts_the_root_itself(tmp_folder):
    assert _within_root(tmp_folder, tmp_folder)


def test_within_root_accepts_a_file_inside_the_root(tmp_folder):
    assert _within_root(tmp_folder / "a.md", tmp_folder)
    assert _within_root(tmp_folder / "a" / "b" / "c.md", tmp_folder)


def test_within_root_rejects_a_relative_escape(tmp_folder, secret_file):
    assert not _within_root(tmp_folder / ".." / "elsewhere" / "secret.md", tmp_folder)
    assert not _within_root(tmp_folder / "sub" / ".." / ".." / "secret.md", tmp_folder)


def test_within_root_rejects_the_parent_and_a_sibling(tmp_folder, secret_file):
    assert not _within_root(tmp_folder.parent, tmp_folder)
    assert not _within_root(secret_file, tmp_folder)


def test_within_root_rejects_a_sibling_whose_name_starts_with_the_root_name(tmp_path):
    # "docs-backup" is not inside "docs", however much its path looks like it: the guard must
    # compare path components, never string prefixes.
    root = tmp_path / "docs"
    root.mkdir()
    assert not _within_root(tmp_path / "docs-backup" / "a.md", root)


# ---- the two link hazards, on the filesystem ----


def test_a_directory_link_pointing_at_an_ancestor_terminates_the_walk(tmp_path):
    root = tmp_path / "docs"
    (root / "sub").mkdir(parents=True)
    (root / "a.md").write_bytes(A_MD.encode("utf-8"))
    (root / "sub" / "b.md").write_bytes(B_TXT.encode("utf-8"))
    kind = _link_to_directory(root / "sub" / "loop", root)

    # Bounded, so a missing cycle guard fails here instead of hanging: without it the same
    # documents come back for ever.
    docs = list(islice(FolderConnector().discover({"path": str(root)}), 40))
    assert [d.uri for d in docs] == [
        (root / "a.md").resolve().as_uri(),
        (root / "sub" / "b.md").resolve().as_uri(),
    ], f"walked through a {kind}"


def test_a_directory_link_out_of_the_root_is_not_followed(tmp_path, secret_file):
    root = tmp_path / "docs"
    root.mkdir()
    (root / "a.md").write_bytes(A_MD.encode("utf-8"))
    kind = _link_to_directory(root / "outside", secret_file.parent)

    docs = list(islice(FolderConnector().discover({"path": str(root)}), 40))
    assert [d.uri for d in docs] == [(root / "a.md").resolve().as_uri()], f"followed a {kind}"
    # Said again on the content, because a uri comparison alone would pass if the secret were
    # read under its in-root path.
    assert all(secret_file.read_bytes() != d.payload for d in docs)


def test_a_file_symlink_out_of_the_root_is_not_read(tmp_path, secret_file):
    root = tmp_path / "docs"
    root.mkdir()
    (root / "a.md").write_bytes(A_MD.encode("utf-8"))
    _link_to_file(root / "policy.md", secret_file)

    docs = _discover(root)
    assert [d.uri for d in docs] == [(root / "a.md").resolve().as_uri()]
    assert all(secret_file.read_bytes() != d.payload for d in docs)


def test_a_directory_link_inside_the_root_is_followed_once(tmp_path):
    root = tmp_path / "docs"
    (root / "real").mkdir(parents=True)
    (root / "real" / "a.md").write_bytes(A_MD.encode("utf-8"))
    _link_to_directory(root / "alias", root / "real")

    docs = list(islice(FolderConnector().discover({"path": str(root)}), 40))
    # Reachable twice, indexed once: the same file under two names is one document.
    assert [d.uri for d in docs] == [(root / "real" / "a.md").resolve().as_uri()]
