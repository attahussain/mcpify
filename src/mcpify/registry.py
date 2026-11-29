"""mcpify's record of the sources it serves, in a SQLite database.

Two tables. ``sources`` holds one row per configured source, keyed on a generated UUID hex
string; ``config`` is whatever the source's connector needs, stored as JSON because its shape
is the connector's business and not the registry's. ``documents`` holds one row per document
the ingest pipeline has indexed, keyed on ``(source_id, uri)``, recording the content hash of
the revision that was indexed *and the version of the pipeline that indexed it* -- which is
what lets a refresh skip a document that has not changed and re-chunk one whose chunks an
older pipeline wrote. Both live here because a chunk record's fields are fixed and include
neither, and because this is the only store mcpify writes to.

This is the only thing in the product that is written rather than read: a source itself is
never modified. The state here is mcpify's own.

Design notes that matter to callers:

* The schema is created with ``IF NOT EXISTS`` on every open, so opening an existing registry
  adds whatever is missing and keeps every row: a file written before ``documents`` existed
  gains the table, and one written before ``pipeline_version`` existed gains the column
  (``_add_missing_columns`` -- ``IF NOT EXISTS`` cannot add a column to a table that is
  already there). That is the whole of the migration story, and it is additive: nothing is
  dropped, renamed or rewritten, so an older build can still open a newer file.
* Each call opens its own short-lived connection. That costs a file open per call, which is
  nothing against a table of this size, and buys two things worth more: a ``Registry`` can be
  shared across threads without the thread affinity a long-lived ``sqlite3`` connection
  carries, and no caller can hold a transaction open across requests.
* The database is in WAL mode, which SQLite stores in the file itself. Readers therefore do
  not block the writer and the writer does not block readers, so Task 12's serving process can
  read the registry while an ingest updates it. Writers still serialise against each other;
  a writer that finds the database locked waits up to ``_BUSY_TIMEOUT`` seconds rather than
  failing immediately. Two processes opening the registry at once is safe; two processes
  *ingesting the same source* at once is not prevented here and would interleave their status
  updates.
* ``last_refresh_at`` is stored as an ISO 8601 string in UTC. ``datetime`` objects are never
  handed to ``sqlite3``: its implicit adapters for them are deprecated, and the stored form
  should be readable by anything that opens the file.
* Values are always bound as parameters. The only SQL ever built by string interpolation is
  the ``SET`` clause in :meth:`_update`, whose text comes from this module and never from a
  caller.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, get_args

from mcpify.config import Settings
from mcpify.models import Source

#: The statuses :class:`~mcpify.models.Source` allows, taken from the model so the two cannot
#: drift apart.
STATUSES: tuple[str, ...] = get_args(Source.model_fields["status"].annotation)

#: How long a write waits for another process's write to finish before giving up.
_BUSY_TIMEOUT = 30.0

#: What :meth:`Registry.reset_stale_indexing` leaves on a source whose run never finished.
#: It is read by a person in ``mcpify list`` and by a model through ``list_sources``, so it
#: says what happened and what to do rather than naming an internal state.
INTERRUPTED = "indexing was interrupted before it finished; refresh this source again"

_COLUMNS = (
    "id",
    "name",
    "type",
    "config",
    "status",
    "last_refresh_at",
    "last_error",
    "doc_count",
    "chunk_count",
)

_SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS sources (
        id              TEXT PRIMARY KEY,
        name            TEXT NOT NULL,
        type            TEXT NOT NULL,
        config          TEXT NOT NULL,
        status          TEXT NOT NULL,
        last_refresh_at TEXT,
        last_error      TEXT,
        doc_count       INTEGER NOT NULL DEFAULT 0,
        chunk_count     INTEGER NOT NULL DEFAULT 0
    )
    """,
    # One row per indexed document. The primary key is the pair, so re-indexing a document
    # replaces its row rather than adding one, and ``uri`` is the source's own identifier for
    # the document -- the same string that ends up on every one of its chunks.
    #
    # ``pipeline_version`` is the other half of the key a refresh compares against. A content
    # hash alone says the *file* has not changed, which is not the question: the question is
    # whether this document is in the index as the current pipeline would write it. See
    # ``mcpify.ingest.PIPELINE_VERSION``. It defaults to the empty string so that a row
    # written before the column existed reads as "some earlier pipeline" and is re-indexed.
    """
    CREATE TABLE IF NOT EXISTS documents (
        source_id        TEXT NOT NULL,
        uri              TEXT NOT NULL,
        content_hash     TEXT NOT NULL,
        indexed_at       TEXT NOT NULL,
        pipeline_version TEXT NOT NULL DEFAULT '',
        PRIMARY KEY (source_id, uri)
    )
    """,
)

#: Columns added to ``documents`` after it shipped, as ``(name, definition)``. ``CREATE TABLE
#: IF NOT EXISTS`` cannot add a column to a table that already exists, and an existing
#: registry is the normal case -- it is the one this exists for. Each is added with its
#: default, so the rows an earlier build wrote keep their content hashes and gain a version
#: that no current pipeline matches.
_DOCUMENT_COLUMNS_ADDED = (("pipeline_version", "TEXT NOT NULL DEFAULT ''"),)


class Registry:
    """The configured sources and the state of each one."""

    def __init__(self, db_path: Path | str) -> None:
        self._path = Path(db_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            for statement in _SCHEMA:
                conn.execute(statement)
            _add_missing_columns(conn)

    @classmethod
    def from_settings(cls, settings: Settings) -> Registry:
        return cls(settings.db_path)

    @property
    def data_dir(self) -> Path:
        """The directory this registry lives in, which is mcpify's data directory.

        The one place that knows where mcpify's own state is and is passed to everything
        that writes it, so it is where the ingest lock goes (``mcpify.ingest``). Nothing
        here uses it.
        """
        return self._path.parent

    # ---- writes ----

    def add(self, name: str, type: str, config: dict[str, Any]) -> Source:  # noqa: A002
        """Register a new source, with status ``new`` and no counts, and return it."""
        source = Source(id=uuid.uuid4().hex, name=name, type=type, config=config)
        placeholders = ", ".join(["?"] * len(_COLUMNS))
        with self._connect() as conn:
            conn.execute(
                f"INSERT INTO sources ({', '.join(_COLUMNS)}) VALUES ({placeholders})",
                _to_row(source),
            )
        return source

    def remove(self, source_id: str) -> None:
        """Forget a source, and with it the record of which of its documents were indexed.

        Removing one that is not there is a no-op. The source's chunks live in the index and
        are removed through ``DocumentIndex.delete_source``; nothing is ever deleted from the
        source itself. The ``documents`` rows go with the source because they only mean
        anything alongside its chunks: leaving them would make a later source over the same
        folder skip every document as already indexed while the index held none of them.
        """
        with self._connect() as conn:
            conn.execute("DELETE FROM documents WHERE source_id = ?", (source_id,))
            conn.execute("DELETE FROM sources WHERE id = ?", (source_id,))

    def set_status(self, source_id: str, status: str, *, error: str | None = None) -> None:
        """Set a source's status, and with it the error message that explains the status.

        ``error`` always replaces whatever was stored, so moving out of ``error`` without
        passing one clears it: a stale message under a healthy status reads as a live fault.
        """
        if status not in STATUSES:
            raise ValueError(f"unknown status {status!r}; expected one of {STATUSES}")
        self._update("status = ?, last_error = ?", (status, error), source_id)

    def reset_stale_indexing(self, reason: str = INTERRUPTED) -> list[str]:
        """Move every source still stuck at ``indexing`` to ``error``, and say which.

        Nothing else ever clears ``indexing``. A normal run leaves ``ready`` and a failing
        one leaves ``error``, but a killed process, a power loss or the deliberately
        pass-through ``KeyboardInterrupt`` leaves the row exactly as it was -- for ever. The
        serving process's ``index_incomplete`` is a *global* flag, so one such row makes a
        client caveat every answer about every source indefinitely, and nothing in the
        product says so or offers a way out: ``mcpify list`` shows "indexing", which is what
        a working refresh looks like.

        ``error`` with a reason is the recovery. It is honest (the source is partly indexed
        and nobody is indexing it), it is visible, it says what to do, and a successful
        refresh clears it. The flag stays raised, which is correct -- the index really is
        incomplete -- but it is now attached to something a user can act on.

        **The caller must hold the ingest lock.** That is what makes "still indexing" mean
        "nobody is indexing it": while the lock is held no run is in progress. ``Ingestor``
        calls this under the lock at the start of every run, so any refresh of any source
        recovers every wedged source. It is also the primitive an operator-facing reset
        command would call, with the lock held for the same reason.
        """
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id FROM sources WHERE status = ?", ("indexing",)
            ).fetchall()
            if rows:
                conn.execute(
                    "UPDATE sources SET status = ?, last_error = ? WHERE status = ?",
                    ("error", reason, "indexing"),
                )
        return [row["id"] for row in rows]

    def set_counts(self, source_id: str, doc_count: int, chunk_count: int) -> None:
        """Record how many documents and chunks a source currently has in the index."""
        self._update("doc_count = ?, chunk_count = ?", (doc_count, chunk_count), source_id)

    def mark_refreshed(self, source_id: str) -> None:
        """Record that a source has just been refreshed, as of now, in UTC."""
        self._update("last_refresh_at = ?", (datetime.now(UTC).isoformat(),), source_id)

    def record_indexed(
        self, source_id: str, uri: str, content_hash: str, pipeline_version: str = ""
    ) -> None:
        """Record that one document, at this content hash and pipeline, is now in the index.

        Called *after* the document's chunks have been written, never before: a row written
        first and a crash second would mark a document indexed that is not in the index, and
        every later refresh would skip it. In the other order a crash merely loses the row,
        and the next refresh indexes the document again.

        Re-recording the same document replaces its hash, so a document that has been edited
        several times holds one row, not a history. Nothing checks that ``source_id`` names a
        live source: the only caller has just read it, and ``remove`` clears these rows.

        ``pipeline_version`` defaults to the empty string -- "no pipeline in particular" --
        so a caller that does not care about the upgrade path (a test, a future tool) is not
        made to invent one. The ingest pipeline always passes its own.
        """
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO documents"
                " (source_id, uri, content_hash, indexed_at, pipeline_version)"
                " VALUES (?, ?, ?, ?, ?)"
                " ON CONFLICT(source_id, uri) DO UPDATE SET"
                " content_hash = excluded.content_hash, indexed_at = excluded.indexed_at,"
                " pipeline_version = excluded.pipeline_version",
                (
                    source_id,
                    uri,
                    content_hash,
                    datetime.now(UTC).isoformat(),
                    pipeline_version,
                ),
            )

    # ---- reads ----

    def get(self, source_id: str) -> Source | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sources WHERE id = ?", (source_id,)
            ).fetchone()
        return _to_source(row) if row is not None else None

    def list(self) -> list[Source]:
        """Every source, ordered by name then id, so the order is the same on every call."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM sources ORDER BY name, id").fetchall()
        return [_to_source(row) for row in rows]

    def indexed_revision(self, source_id: str, uri: str) -> tuple[str, str] | None:
        """``(content_hash, pipeline_version)`` this document was last indexed at.

        ``None`` if it never was, which is one of the two answers a refresh acts on: an
        unrecorded document is indexed, and so is one whose pair differs from the pair the
        current run would write. The version is in the pair because the hash answers the
        wrong question on its own -- it says the file has not changed, when what a refresh
        needs to know is whether the index holds this document as the pipeline would write
        it *now*. See ``mcpify.ingest.PIPELINE_VERSION``.
        """
        with self._connect() as conn:
            row = conn.execute(
                "SELECT content_hash, pipeline_version FROM documents"
                " WHERE source_id = ? AND uri = ?",
                (source_id, uri),
            ).fetchone()
        return (row["content_hash"], row["pipeline_version"]) if row is not None else None

    def indexed_hash(self, source_id: str, uri: str) -> str | None:
        """The content hash this document was last indexed at, or ``None`` if it never was.

        The content half of :meth:`indexed_revision`, which is what a caller asking "is this
        the revision of the file we indexed?" wants. A refresh asks the other question and
        calls that method instead.
        """
        revision = self.indexed_revision(source_id, uri)
        return revision[0] if revision is not None else None

    def document_uris(self, source_id: str) -> list[str]:
        """Every uri this source has recorded as indexed, in a stable order.

        What the index holds *for this source*, as far as the registry knows. A refresh needs
        it to answer the one question a connector cannot: which documents the index holds
        that the source no longer offers. Nothing enumerates the LanceDB table, so this is
        the only list of them that exists.
        """
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT uri FROM documents WHERE source_id = ? ORDER BY uri", (source_id,)
            ).fetchall()
        return [row["uri"] for row in rows]

    def forget_document(self, source_id: str, uri: str) -> None:
        """Forget that one document was indexed. One that was never recorded is a no-op.

        Called *after* its chunks have been deleted, which is :meth:`record_indexed`'s
        ordering in the other direction and for the same reason: this row is the only thing
        that names the chunks. Forgetting it first and then failing would leave chunks in the
        index that nothing would ever find in order to delete them; in this order a failure
        leaves a recorded document whose chunks are gone, and the next refresh re-indexes it.
        """
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM documents WHERE source_id = ? AND uri = ?", (source_id, uri)
            )

    def document_count(self, source_id: str) -> int:
        """How many of a source's documents are recorded as indexed."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM documents WHERE source_id = ?", (source_id,)
            ).fetchone()
        return int(row["n"])

    # ---- helpers ----

    def _update(self, assignments: str, values: tuple[Any, ...], source_id: str) -> None:
        """Apply a ``SET`` clause to one source, or raise ``KeyError`` if it does not exist.

        ``assignments`` is SQL text from this module; every value is bound. An unknown id
        raises rather than quietly updating nothing -- a silent no-op would leave a source
        stuck in whatever state it was in, with nothing to say why.
        """
        with self._connect() as conn:
            changed = conn.execute(
                f"UPDATE sources SET {assignments} WHERE id = ?", (*values, source_id)
            ).rowcount
        if changed == 0:
            raise KeyError(source_id)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """A connection for one operation: commits on success, rolls back on an exception."""
        conn = sqlite3.connect(self._path, timeout=_BUSY_TIMEOUT)
        try:
            conn.row_factory = sqlite3.Row
            # Before any statement that would open a transaction -- WAL cannot be set inside
            # one. It is a property of the file, so this is a no-op after the first time.
            conn.execute("PRAGMA journal_mode=WAL")
            with conn:
                yield conn
        finally:
            conn.close()


def _add_missing_columns(conn: sqlite3.Connection) -> None:
    """Add any ``documents`` column this build expects and the open file does not have.

    The only migration step in the product, and it exists because the alternative is worse:
    without it a registry written by an earlier build keeps a ``documents`` table with no
    ``pipeline_version``, every read of that column raises, and the fix for that would be to
    drop the table -- throwing away the record of what is indexed, which makes the next
    refresh re-index a whole corpus for a column rename. Adding the column keeps the rows.

    ``PRAGMA table_info`` rather than catching the error, so this says what it is doing, and
    only for a table the schema above has just guaranteed exists.
    """
    present = {row["name"] for row in conn.execute("PRAGMA table_info(documents)")}
    for name, definition in _DOCUMENT_COLUMNS_ADDED:
        if name not in present:
            conn.execute(f"ALTER TABLE documents ADD COLUMN {name} {definition}")


def _to_row(source: Source) -> tuple[Any, ...]:
    stamp = source.last_refresh_at
    return (
        source.id,
        source.name,
        source.type,
        json.dumps(source.config),
        source.status,
        stamp.isoformat() if stamp is not None else None,
        source.last_error,
        source.doc_count,
        source.chunk_count,
    )


def _to_source(row: sqlite3.Row) -> Source:
    """Build a ``Source`` from a row, validating it on the way out of the database.

    A status the model does not allow, or ``config`` that is not a JSON object, raises here
    rather than being passed on as if the registry had agreed to it.
    """
    return Source(
        id=row["id"],
        name=row["name"],
        type=row["type"],
        config=json.loads(row["config"]),
        status=row["status"],
        last_refresh_at=row["last_refresh_at"],
        last_error=row["last_error"],
        doc_count=row["doc_count"],
        chunk_count=row["chunk_count"],
    )
