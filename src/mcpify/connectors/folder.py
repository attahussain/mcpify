"""Read-only discovery of documents in a local folder.

Config: ``{"path": "<a directory>"}``. Every file under it whose extension mcpify can extract
becomes one :class:`~mcpify.models.RawDoc`, with the file's bytes and the SHA-256 of those
bytes so a later refresh can tell what changed.

Four things about the walk are security or governance properties rather than conveniences,
and the tests for them are in ``tests/test_connector_folder.py``:

* **It terminates.** Every directory is recorded by its *resolved* path before it is listed,
  so a link pointing back at an ancestor ends that branch instead of recursing for ever.
* **It stays inside the folder.** Every candidate is resolved and checked against the root
  before it is opened, so a link whose target lies outside the configured folder is not read
  even when the target is perfectly readable. The operator pointed mcpify at one folder; a
  link inside it is not consent to leave it.
* **A hard link is checked separately, because resolving cannot see one.** A symlink and a
  junction have a target that ``resolve()`` reveals; a *hard link* is a second real directory
  entry for the same file, so a hard link inside the folder pointing at a file outside it
  resolves to a path that is genuinely inside the root and passes the check above. There is
  no portable way to ask "where are this file's other entries?", so a file with more than one
  directory entry (``st_nlink > 1``) is skipped and reported rather than read. Files are also
  de-duplicated on ``(st_dev, st_ino)`` as well as on resolved path, so one file reachable by
  two names is one document.
* **What it could not read, it says.** :attr:`FolderConnector.skipped` carries one
  ``(uri, reason)`` for every entry the walk declined -- unreadable, over the size limit, a
  hard link, outside the root -- and :attr:`FolderConnector.discovery_complete` says whether
  the walk saw the whole tree. Both are read by the ingest pipeline: the first so a dropped
  file is counted and printed instead of vanishing from every total, and the second because a
  refresh may only conclude that a document was *deleted* from a walk that actually finished.
  A directory that could not be listed makes its contents look deleted, and acting on that
  would delete the chunks of documents that are still there.

Both path checks work on resolved paths, which is the only form that catches every case. On
Windows a *directory junction* is a link the filesystem follows but ``os.path.islink``
reports as ``False``, so a guard written in terms of links would walk straight through one;
resolving the path catches junctions, symlinks and ``..`` segments alike.

Known limitations:

* The size limit is on one file, not on the walk: a folder of a million small files is still
  a million documents.
* The exclusion list is by exact name. A build directory called ``dist`` or ``target`` is
  walked like any other, and only the extension list keeps most of it out.
"""

from __future__ import annotations

import hashlib
import logging
import os
from collections.abc import Collection, Iterator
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

#: The largest file the connector will read, in bytes.
#:
#: There was no limit at all, and the whole file is held in memory twice -- once as bytes
#: here and again as text after extraction -- so a 126 MB ``.txt`` dropped in a documents
#: folder was read whole, twice, with nothing said about it. 64 MiB is chosen to sit past
#: anything a handbook contains (a long scanned PDF is tens of megabytes; a policy document
#: is kilobytes) and far short of the size that hurts. An over-size file is *skipped and
#: reported*, never fatal: one outsized file in a folder of thousands must not end the run.
#:
#: It is enforced on the read and not only on a ``stat`` -- see :meth:`_Walk.read` for why a
#: size taken from a path is not a bound on the bytes that arrive.
MAX_FILE_BYTES = 64 * 1024 * 1024

#: Entry names never walked into or read, matched on the name exactly as the directory lists
#: it -- not on the resolved name, so a junction called ``.git`` is excluded too.
#:
#: Nothing was excluded by name before, and the cost was immediate rather than theoretical: a
#: Markdown file placed under ``.git/`` was indexed and searchable after one
#: ``mcpify refresh``. A repository's internals, a dependency tree and a bytecode cache are
#: not documents anybody asked to have searched, and in ``.git`` they are specifically *old
#: versions of* documents, which is worse than noise.
EXCLUDED_NAMES = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".bzr",
        "node_modules",
        "__pycache__",
        ".venv",
        ".tox",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
    }
)


class FolderConnector:
    """Discovers documents in a directory on this machine.

    ``max_file_bytes`` and ``excluded_names`` are constructor arguments so an operator or a
    future config key can raise the limit or extend the exclusions without editing this
    module. ``get_connector`` builds one with the defaults above.
    """

    type_name = "folder"

    def __init__(
        self,
        *,
        max_file_bytes: int = MAX_FILE_BYTES,
        excluded_names: Collection[str] = EXCLUDED_NAMES,
    ) -> None:
        self._max_file_bytes = max_file_bytes
        self._excluded_names = frozenset(excluded_names)
        #: One ``(uri, reason)`` per entry this walk declined. Appended to as the walk runs,
        #: so it is complete only once ``discover``'s iterator is exhausted.
        self.skipped: list[tuple[str, str]] = []
        #: Whether the last walk saw the whole tree. ``False`` until a walk finishes, and
        #: ``False`` afterwards if any directory could not be listed. A caller may read "not
        #: discovered" as "deleted" only when this is ``True`` -- see the module docstring.
        self.discovery_complete = False

    def validate(self, config: dict[str, Any]) -> None:
        _root_of(config)

    def discover(self, config: dict[str, Any]) -> Iterator[RawDoc]:
        """Every supported document under ``config["path"]``, in a stable order.

        The config is checked before anything is returned, so a mistyped path raises from
        this call rather than from the first document; reading is lazy after that.
        """
        root = _root_of(config)
        self.skipped = []
        self.discovery_complete = False
        return _Discovery(self, root)

    def _documents(self, root: Path) -> Iterator[RawDoc]:
        walk = _Walk(root, self._excluded_names, self._max_file_bytes)
        for path in walk.files():
            payload = walk.read(path)
            if payload is None:
                continue
            yield RawDoc(
                uri=path.as_uri(),
                title=path.stem,
                payload=payload,
                content_type=CONTENT_TYPES[path.suffix.lower()],
                content_hash=hashlib.sha256(payload).hexdigest(),
            )
        # After the loop, not during it. A generator abandoned half way leaves
        # ``discovery_complete`` ``False``, which is the honest answer: the tree was not
        # fully seen, so nothing may be concluded about what is missing from it.
        self.skipped = list(walk.skipped)
        self.discovery_complete = walk.complete


register_connector(FolderConnector)


class _Discovery:
    """The documents under a root, countable *before* they are read.

    ``discover`` used to return a generator, which made the ``Sized`` branch in
    ``mcpify.ingest`` dead code for the only shipped connector, so the progress counter read
    ``N/? documents`` for ever. A counter with no total is close to useless on the run that
    needs it: 400 small Markdown files took 6m48s, and a 5,000-document handbook is about 85
    minutes that look exactly like a hang.

    ``len()`` costs a second pass over the tree -- ``iterdir`` and one ``stat`` per candidate,
    no file contents -- and is cached, so a caller that asks twice pays once. That is the
    price of a real total and it is worth paying; the alternative was to read every document
    into memory first in order to count them.

    The total is a measurement taken a moment earlier, not a promise. A file added or removed
    while the walk runs makes it off by one, which is what a progress total is allowed to be
    -- unlike the counts in ``IngestResult``, which are what actually happened.
    """

    def __init__(self, connector: FolderConnector, root: Path) -> None:
        self._connector = connector
        self._root = root
        self._total: int | None = None

    def __len__(self) -> int:
        if self._total is None:
            # Its own walk, whose skips and completeness are thrown away: counting must not
            # put entries in ``skipped`` that the real walk will report again, and must not
            # leave ``discovery_complete`` set before anything has been discovered.
            counting = _Walk(
                self._root, self._connector._excluded_names, self._connector._max_file_bytes
            )
            self._total = sum(1 for _ in counting.files())
        return self._total

    def __iter__(self) -> Iterator[RawDoc]:
        return self._connector._documents(self._root)


def _uri(path: Path) -> str:
    """``path`` as a file uri, falling back to its text if it has no uri form.

    A skip reason has to be able to name any path that reaches it, and a failure to *report*
    a failure is the worst outcome available here.
    """
    try:
        return path.as_uri()
    except ValueError:  # pragma: no cover - every path here has been resolved
        return str(path)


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
        # "not a directory" was also the message for a path that is not there at all, which
        # sent people looking for the wrong mistake -- a typo reads as a permissions problem.
        if not root.exists():
            raise ConnectorConfigError(f"no such directory: {path}")
        raise ConnectorConfigError(f"not a directory: {path}")
    return root


class _Walk:
    """One traversal of one root, with what it refused and whether it finished.

    A class rather than a generator function because a walk has three results and not one:
    the files, the entries it declined, and whether it saw the whole tree. The second and
    third are what let the pipeline report a dropped file and decide whether "not discovered"
    may be read as "deleted".
    """

    def __init__(
        self, root: Path, excluded_names: Collection[str], max_file_bytes: int
    ) -> None:
        self._root = root
        self._excluded = frozenset(excluded_names)
        self._max_file_bytes = max_file_bytes
        self.skipped: list[tuple[str, str]] = []
        self.complete = True

    def files(self) -> Iterator[Path]:
        """Resolved paths of the supported files under the root, deepest-last, name-ordered.

        Each directory's own files come before its subdirectories. The order is a function of
        the tree alone, so two walks of an unchanged folder agree -- which is what lets a
        refresh compare hashes rather than re-index everything.
        """
        seen: set[Path] = set()
        identities: set[tuple[int, int]] = set()
        stack = [self._root]
        while stack:
            directory = stack.pop().resolve()
            if not self._claim(directory, seen):
                continue
            try:
                entries = sorted(directory.iterdir())
            except OSError as exc:
                # The one case that must not be read as "these documents are gone": what is
                # in here is unknown, so the walk is no longer complete.
                _log.info(
                    "skipping directory that cannot be listed: %s (%s)", directory, exc
                )
                self.skipped.append((_uri(directory), f"directory cannot be listed: {exc}"))
                self.complete = False
                continue
            subdirectories = []
            for entry in entries:
                # On the listed name, before resolving: a junction named ``.git`` is excluded
                # by what it is called here, not by what it points at.
                if entry.name in self._excluded:
                    continue
                real = entry.resolve()
                if real.is_dir():
                    subdirectories.append(real)
                elif (
                    real.suffix.lower() in CONTENT_TYPES
                    and self._claim(real, seen)
                    and self._usable_file(real, identities)
                ):
                    yield real
            # Reversed, because the stack is popped from the end and the names are sorted.
            stack.extend(reversed(subdirectories))

    def read(self, path: Path) -> bytes | None:
        """The file's bytes, or ``None`` with the reason recorded in :attr:`skipped`.

        **The handle is the only thing trusted here.** Checking ``path.stat()`` and then
        calling ``path.read_bytes()`` is two syscalls against a name, so the number checked
        is not the number of bytes read, and the read itself has no ceiling at all. That
        needs no attacker to bite: a file being appended to while the walk runs -- a log, an
        export, a sync in progress -- stats under the cap and reads over it, and the folders
        people point mcpify at are exactly the folders where that happens. A writable share
        gives the adversarial version of the same gap.

        So the file is opened once, ``fstat`` describes *that handle*, and the read is bounded
        at ``limit + 1`` regardless. Both guards are kept and they are independent: the
        ``fstat`` is what puts a real size in the skip reason, and the read ceiling is what
        makes the cap true. A file that grew between the two gets its own wording, because
        "cannot be read" would be a lie about a file that was read perfectly well and was
        simply too big by the time it finished.

        A file that could not be read used to return ``None`` and be logged through
        ``logging.lastResort``, which meant an ACL-denied document left the summary saying
        "indexed 1 documents", ``mcpify list`` saying "ready 1 1", and no trace anywhere a
        user would look. Every decline here goes through :meth:`_skip` instead.
        """
        try:
            with path.open("rb") as handle:
                size = os.fstat(handle.fileno()).st_size
                if size > self._max_file_bytes:
                    return self._skip(
                        path,
                        f"is {size} bytes, over the {self._max_file_bytes}-byte limit for "
                        f"one file",
                    )
                # One byte past the limit, so a file that is exactly at it still reads whole
                # and anything beyond it is detectable without being held in full.
                payload = handle.read(self._max_file_bytes + 1)
        except OSError as exc:
            return self._skip(path, f"cannot be read: {exc}")
        if len(payload) > self._max_file_bytes:
            return self._skip(
                path,
                f"grew past the {self._max_file_bytes}-byte limit for one file while it was "
                f"being read",
            )
        return payload

    def _skip(self, path: Path, reason: str) -> None:
        # INFO and not WARNING: every skip is returned in :attr:`skipped` and printed by the
        # caller, so a warning here is the same sentence twice. The log is for the run an
        # operator is debugging, which is what ``MCPIFY_LOG_LEVEL=INFO`` is for.
        _log.info("skipping %s: %s", path, reason)
        self.skipped.append((_uri(path), reason))
        return None

    def _usable_file(self, real: Path, identities: set[tuple[int, int]]) -> bool:
        """Whether this file may be read, on grounds ``resolve()`` cannot settle.

        ``st_nlink > 1`` means the file has a second directory entry somewhere, and nothing
        portable will say where. Inside the root it is a duplicate; outside it, it is a read
        of a file the operator never pointed mcpify at, through a path that resolves
        perfectly well *inside* the folder -- which is why this is a separate check and not a
        replacement for ``_within_root``. Refusing it is the conservative answer, and it is
        reported, so an operator who meant it can see that it was declined.

        The cost is a false positive that has to be accepted: a *benign* hard link, both of
        whose entries are inside the folder, is also refused -- both of them, and both are
        reported, which is why this check runs before the identity de-duplication below. An
        operator who did that on purpose can see which two paths were declined. The trade is
        deliberate: the only way to tell the benign case from the leak is to enumerate every
        entry of the file, which no portable interface offers.

        The identity check afterwards is for the duplicate ``st_nlink`` cannot see either: on
        Linux the same file exposed under the folder twice through a bind mount has two real
        resolved paths and a link count of one, so neither the ``seen`` set nor ``st_nlink``
        catches it, and the document would be indexed twice.
        """
        try:
            st = real.stat()
        except OSError as exc:
            return bool(self._skip(real, f"cannot be read: {exc}"))
        if st.st_nlink > 1:
            return bool(
                self._skip(
                    real,
                    "has more than one directory entry (a hard link); mcpify cannot show "
                    "that every entry is inside the source folder, so it is not read",
                )
            )
        identity = (st.st_dev, st.st_ino)
        if identity != (0, 0):
            if identity in identities:
                return False
            identities.add(identity)
        return True

    def _claim(self, real: Path, seen: set[Path]) -> bool:
        """Record ``real`` as visited and say whether to use it.

        ``False`` when it has been visited already -- which is what ends a cycle -- or when
        it resolves outside the root, which is what stops a link out of the folder being read.
        """
        if real in seen:
            return False
        seen.add(real)
        if not _within_root(real, self._root):
            _log.info(
                "skipping %s: it resolves outside the source folder %s", real, self._root
            )
            self.skipped.append(
                (_uri(real), f"resolves outside the source folder {self._root}")
            )
            return False
        return True


def _within_root(path: Path, root: Path) -> bool:
    """Whether ``path`` is ``root`` or lies inside it, judged on both resolved paths.

    Resolving is the point: a symlink, a Windows junction and a ``..`` segment are all
    invisible until the path is resolved. The comparison is by path component -- ``parents``,
    never a string prefix -- so ``/data/docs-backup`` is correctly outside ``/data/docs``.

    What it cannot see is a hard link, whose resolved path really is inside the root. That is
    ``_Walk._usable_file``'s job, and this one is unchanged by its arrival.
    """
    real, real_root = path.resolve(), root.resolve()
    return real == real_root or real_root in real.parents
