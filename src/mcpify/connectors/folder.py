"""Read-only discovery of documents in a local folder.

Config: ``{"path": "<a directory>"}``. Every file under it whose extension mcpify can extract
becomes one :class:`~mcpify.models.RawDoc`, with the file's bytes and the SHA-256 of those
bytes so a later refresh can tell what changed.

Two things about the walk are security properties rather than conveniences, and the tests for
them are in ``tests/test_connector_folder.py``:

* **It terminates.** Every directory is recorded by its *resolved* path before it is listed,
  so a link pointing back at an ancestor ends that branch instead of recursing for ever.
* **It stays inside the folder.** Every candidate is resolved and checked against the root
  before it is opened, so a link whose target lies outside the configured folder is not read
  even when the target is perfectly readable. The operator pointed mcpify at one folder; a
  link inside it is not consent to leave it.

Both checks work on resolved paths, which is the only form that catches every case. On
Windows a *directory junction* is a link the filesystem follows but ``os.path.islink``
reports as ``False``, so a guard written in terms of links would walk straight through one;
resolving the path catches junctions, symlinks and ``..`` segments alike.

A file reachable by two paths (a link inside the folder beside the real file) is yielded once,
under its real path, so the same document is not indexed twice.

Known limitations:

* There is no size limit. A folder holding one enormous file will try to read it into memory.
* Nothing is excluded by name: a folder containing ``.git`` or ``node_modules`` is walked
  like any other, and only the extension list keeps most of it out.
* Entries that cannot be listed or read -- a permission error, a broken link, a file deleted
  between listing and reading -- are logged at warning level and skipped, so one bad file
  cannot abort a walk over thousands of good ones.
"""

from __future__ import annotations

import hashlib
import logging
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from mcpify.connectors import ConnectorConfigError, register_connector
from mcpify.models import RawDoc

_log = logging.getLogger(__name__)

#: Extension -> content type, for the formats ``mcpify.extract`` can turn into text. A test
#: holds this to ``extract.SUPPORTED_SUFFIXES`` so the two cannot drift apart.
CONTENT_TYPES: dict[str, str] = {
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".html": "text/html",
    ".htm": "text/html",
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
}


class FolderConnector:
    """Discovers documents in a directory on this machine."""

    type_name = "folder"

    def validate(self, config: dict[str, Any]) -> None:
        _root_of(config)

    def discover(self, config: dict[str, Any]) -> Iterator[RawDoc]:
        """Every supported document under ``config["path"]``, in a stable order.

        The config is checked before anything is returned, so a mistyped path raises from
        this call rather than from the first document; reading is lazy after that.
        """
        return _documents(_root_of(config))


register_connector(FolderConnector)


def _root_of(config: dict[str, Any]) -> Path:
    """The resolved root directory, or ``ConnectorConfigError`` saying what was wrong."""
    path = config.get("path")
    if isinstance(path, os.PathLike):
        path = os.fspath(path)
    if not isinstance(path, str) or not path.strip():
        raise ConnectorConfigError(
            "a folder source needs a 'path' giving the directory to read"
        )
    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        raise ConnectorConfigError(f"not a directory: {path}")
    return root


def _documents(root: Path) -> Iterator[RawDoc]:
    for path in _walk(root):
        payload = _read(path)
        if payload is None:
            continue
        yield RawDoc(
            uri=path.as_uri(),
            title=path.stem,
            payload=payload,
            content_type=CONTENT_TYPES[path.suffix.lower()],
            content_hash=hashlib.sha256(payload).hexdigest(),
        )


def _walk(root: Path) -> Iterator[Path]:
    """Resolved paths of the supported files under ``root``, deepest-last and name-ordered.

    Each directory's own files come before its subdirectories. The order is a function of the
    tree alone, so two walks of an unchanged folder agree -- which is what lets a refresh
    compare hashes rather than re-index everything.
    """
    seen: set[Path] = set()
    stack = [root]
    while stack:
        directory = stack.pop().resolve()
        if not _claim(directory, root, seen):
            continue
        try:
            entries = sorted(directory.iterdir())
        except OSError as exc:
            _log.warning("skipping directory that cannot be listed: %s (%s)", directory, exc)
            continue
        subdirectories = []
        for entry in entries:
            real = entry.resolve()
            if real.is_dir():
                subdirectories.append(real)
            elif real.suffix.lower() in CONTENT_TYPES and _claim(real, root, seen):
                yield real
        # Reversed, because the stack is popped from the end and the names are sorted.
        stack.extend(reversed(subdirectories))


def _claim(real: Path, root: Path, seen: set[Path]) -> bool:
    """Record ``real`` as visited and say whether to use it.

    ``False`` when it has been visited already -- which is what ends a cycle -- or when it
    resolves outside ``root``, which is what stops a link out of the folder being read.
    """
    if real in seen:
        return False
    seen.add(real)
    if not _within_root(real, root):
        _log.warning("skipping %s: it resolves outside the source folder %s", real, root)
        return False
    return True


def _within_root(path: Path, root: Path) -> bool:
    """Whether ``path`` is ``root`` or lies inside it, judged on both resolved paths.

    Resolving is the point: a symlink, a Windows junction and a ``..`` segment are all
    invisible until the path is resolved. The comparison is by path component -- ``parents``,
    never a string prefix -- so ``/data/docs-backup`` is correctly outside ``/data/docs``.
    """
    real, real_root = path.resolve(), root.resolve()
    return real == real_root or real_root in real.parents


def _read(path: Path) -> bytes | None:
    """The file's bytes, or ``None`` (logged) if it cannot be read."""
    try:
        return path.read_bytes()
    except OSError as exc:
        _log.warning("skipping file that cannot be read: %s (%s)", path, exc)
        return None
