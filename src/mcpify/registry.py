"""mcpify's record of the sources it serves, in a SQLite table.

One table, ``sources``, one row per configured source, keyed on a generated UUID hex string.
``config`` is whatever the source's connector needs, stored as JSON because its shape is the
connector's business and not the registry's.

This is the only thing in the product that is written rather than read: a source itself is
never modified. The state here is mcpify's own.

Design notes that matter to callers:

* The schema is created with ``IF NOT EXISTS`` on every open, so opening an existing registry
  is a no-op -- no migration step, no duplicated rows, no failure.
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

_SCHEMA = """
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
"""


class Registry:
    """The configured sources and the state of each one."""

    def __init__(self, db_path: Path | str) -> None:
        self._path = Path(db_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(_SCHEMA)

    @classmethod
    def from_settings(cls, settings: Settings) -> Registry:
        return cls(settings.db_path)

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
        """Forget a source. Removing one that is not there is a no-op.

        This deletes the registry row only. The source's chunks live in the index and are
        removed through ``DocumentIndex.delete_source``; nothing is ever deleted from the
        source itself.
        """
        with self._connect() as conn:
            conn.execute("DELETE FROM sources WHERE id = ?", (source_id,))

    def set_status(self, source_id: str, status: str, *, error: str | None = None) -> None:
        """Set a source's status, and with it the error message that explains the status.

        ``error`` always replaces whatever was stored, so moving out of ``error`` without
        passing one clears it: a stale message under a healthy status reads as a live fault.
        """
        if status not in STATUSES:
            raise ValueError(f"unknown status {status!r}; expected one of {STATUSES}")
        self._update("status = ?, last_error = ?", (status, error), source_id)

    def set_counts(self, source_id: str, doc_count: int, chunk_count: int) -> None:
        """Record how many documents and chunks a source currently has in the index."""
        self._update("doc_count = ?, chunk_count = ?", (doc_count, chunk_count), source_id)

    def mark_refreshed(self, source_id: str) -> None:
        """Record that a source has just been refreshed, as of now, in UTC."""
        self._update("last_refresh_at = ?", (datetime.now(UTC).isoformat(),), source_id)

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
