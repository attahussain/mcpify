"""LanceDB-backed chunk index with independent BM25 and vector search.

One table, ``chunks``, keyed on ``chunk_id``. Each row carries the chunk fields, a 384-d
embedding (``vector``) and the raw ``text``, which has a full-text (BM25) index.

Design notes that matter to callers:

* ``upsert_chunks`` is a merge-insert on ``chunk_id``: re-indexing a document replaces rows in
  place (new text, new vector) and never duplicates them.
* **Every read brings the handle up to date first.** A LanceDB table handle pins a dataset
  version, so a handle opened once and kept -- which is exactly what a serving process does --
  answers from the index as it was when it opened: it quotes text that has since been replaced
  and cannot see documents that have since been added, with nothing to say so. Each read
  therefore starts with ``_current_table``, which calls ``checkout_latest()`` on an open
  handle and *opens* the table when there was none yet, because a process that started before
  the first ingest has no handle to bring up to date. ``checkout_latest()`` is a read: it
  moves this handle's view forward and writes no new table version.
* Nothing is created until the first upsert. Before that, reads return empty results -- but
  "before that" is re-checked on every read, not decided once at construction.
* **A read never writes, and that includes never tidying up.** An index is *created* on the
  write path (``upsert_chunks``), because LanceDB refuses a full-text query against a column
  with no inverted index rather than scanning; it is brought *up to date* only by
  ``refresh_indices``, which an ingest run calls once at the end. An index that does not yet
  cover the newest rows still answers correctly on lancedb 0.41 -- the version this is tested
  against -- and that is the behaviour the deferral rests on, so it has a test of its own
  rather than a comment. Opening a table, even a stale one, publishes no version.
* ``chunk_id`` and ``doc_id`` carry scalar (BTree) indices, so ``fetch``'s lookups are index
  queries rather than table scans. They are created and refreshed exactly like the full-text
  index, and a lookup still finds rows they do not cover yet.
* Every predicate is built with LanceDB's expression API (values are bound as literals), never
  by splicing ids into SQL text. ``lancedb>=0.41`` is the tested floor; ``lancedb.expr``
  (``col``, ``lit``, ``isin``) is newer API and untested below it.

Known limitations:

* Vector search is a flat scan with no ANN index: results are exact, and this is expected to
  matter only around 100k+ chunks.
* Every upsert adds table versions; there is no cleanup tuning.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import lancedb
import pyarrow as pa
from lancedb.expr import Expr, col, lit
from lancedb.index import FTS, BTree

from mcpify.config import Settings
from mcpify.embeddings import Embedder
from mcpify.models import Chunk

_log = logging.getLogger(__name__)

_TABLE = "chunks"
_WRITE_BATCH = 64
_FIELDS = ("chunk_id", "doc_id", "source_id", "title", "section", "text", "uri", "position")

#: The column BM25 searches, and the one the full-text index is built on.
_FTS_COLUMN = "text"

#: What each search leg reads back. ``_to_chunk`` uses only ``_FIELDS``, so without an
#: explicit projection LanceDB also materialises the 384-float ``vector`` of every candidate
#: row as Python floats -- measured at 75% of the BM25 leg at 3,000 candidates. The score
#: column has to be named: lancedb 0.41 auto-projects it and warns that it will stop.
_BM25_COLUMNS = [*_FIELDS, "_score"]
_VECTOR_COLUMNS = [*_FIELDS, "_distance"]

#: The columns ``fetch`` looks a row up by. Each gets a scalar (BTree) index, because
#: without one every lookup scans the table: measured 6.5 -> 45.5 ms by chunk_id and
#: 10.5 -> 84.6 ms by doc_id going from 421 to 40,002 chunks, with a not-found paying for
#: both. ``fetch`` is interactive -- it is the call that reads the passage a model is about
#: to quote -- so this is the cheapest latency fix in the retrieval path.
_SCALAR_COLUMNS = ("chunk_id", "doc_id")

#: How many times a write that lost a commit race is tried again, and how long the first
#: pause is (it lengthens with each attempt). LanceDB raises "Retryable commit conflict" and
#: nothing retried it, so a second writer simply died. Runs against one data directory are
#: serialised by a lock (``mcpify.ingest``), which makes this the second line of defence
#: rather than the first: a writer outside mcpify, or a future path that does not lock.
_WRITE_ATTEMPTS = 4
_RETRY_PAUSE = 0.2

#: What LanceDB's retryable conflict says. Matched on the message because the exception type
#: is a plain ``RuntimeError`` raised from Rust, carrying no code to switch on.
_RETRYABLE = "retryable commit conflict"

#: What ``create_table`` says when another writer created it first. Not a failure: that
#: table is as good as the one this process was about to make, so it is opened instead.
_ALREADY_EXISTS = "already exists"


def _schema(dimension: int) -> pa.Schema:
    return pa.schema(
        [
            pa.field("chunk_id", pa.string()),
            pa.field("doc_id", pa.string()),
            pa.field("source_id", pa.string()),
            pa.field("title", pa.string()),
            pa.field("section", pa.string()),
            pa.field("text", pa.string()),
            pa.field("uri", pa.string()),
            pa.field("position", pa.int64()),
            pa.field("vector", pa.list_(pa.float32(), dimension)),
        ]
    )


def _batches(items: Sequence[Chunk], size: int) -> Iterator[Sequence[Chunk]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _to_chunk(row: dict[str, Any]) -> Chunk:
    return Chunk(**{name: row[name] for name in _FIELDS})


class DocumentIndex:
    """Stores chunks and answers keyword (BM25) and vector queries over them."""

    def __init__(self, settings: Settings, embedder: Embedder) -> None:
        self._embedder = embedder
        self._db = lancedb.connect(str(settings.index_dir))
        self._table: Any = None
        # Opening the table is all that happens here. Nothing is created, nothing is
        # optimized and no new version is published: see the module docstring on why a
        # serving process constructing this must write nothing at all.
        self._current_table()

    def _current_table(self) -> Any | None:
        """This process's handle on the table, up to date, or ``None`` if there is no table.

        Called at the top of every read and every write. Two things happen here and both are
        load-bearing:

        * An **open handle is moved forward** with ``checkout_latest()``. The handle pins a
          dataset version; without this a long-lived reader never sees another process's
          writes. It is a read -- it publishes no new version, so a serving process that only
          ever calls this still writes nothing -- and it costs about 0.2 ms.
        * A handle that is still ``None`` **re-checks whether the table exists**, because a
          process that opened this directory before the first ingest has nothing to bring up
          to date. ``checkout_latest()`` alone would leave such a process answering every
          query with an empty result for the rest of its life.
        """
        if self._table is None:
            if _TABLE not in self._db.list_tables().tables:
                return None
            self._table = self._db.open_table(_TABLE)
        else:
            self._table.checkout_latest()
        return self._table

    # ---- writes ----

    def upsert_chunks(self, chunks: list[Chunk]) -> None:
        """Insert chunks, replacing any existing row with the same ``chunk_id``."""
        # Last occurrence wins; merge-insert rejects ambiguous duplicate keys in one batch.
        unique = list({c.chunk_id: c for c in chunks}.values())
        if not unique:
            return
        for batch in _batches(unique, _WRITE_BATCH):
            vectors = self._embedder.embed_texts([c.text for c in batch])
            rows = [
                {**c.model_dump(), "vector": vector}
                for c, vector in zip(batch, vectors, strict=True)
            ]
            self._retrying(lambda rows=rows: self._write(rows))
        # The indices are *created* here if they are missing, because a full-text query
        # against a column with no inverted index does not degrade -- LanceDB refuses it
        # outright. Bringing them *up to date* is deliberately not done here: see
        # ``refresh_indices``.
        self._ensure_indices_exist()

    def delete_document(self, doc_id: str) -> None:
        """Remove every chunk of one document, e.g. before re-indexing a document that shrank."""
        table = self._current_table()
        if table is None:
            return
        table.delete(col("doc_id") == lit(doc_id))

    def delete_source(self, source_id: str) -> None:
        """Remove every chunk of one source. A no-op if nothing matches."""
        table = self._current_table()
        if table is None:
            return
        table.delete(col("source_id") == lit(source_id))

    def _retrying(self, write: Callable[[], None]) -> None:
        """Run one write, retrying the conflict LanceDB itself calls retryable.

        The handle is brought up to date between attempts, because losing the race means
        somebody else's version is now the current one and this write has to be applied on
        top of it. Anything that is not that conflict is raised immediately: a retry loop
        around a disk that is full only delays the report.
        """
        for attempt in range(1, _WRITE_ATTEMPTS + 1):
            try:
                write()
                return
            except Exception as exc:
                if attempt == _WRITE_ATTEMPTS or _RETRYABLE not in str(exc).lower():
                    raise
                _log.warning("write lost a commit race (attempt %d), retrying: %s", attempt, exc)
                time.sleep(_RETRY_PAUSE * attempt)
                self._current_table()

    def _write(self, rows: list[dict[str, Any]]) -> None:
        table = self._current_table()
        if table is None:
            try:
                self._table = self._db.create_table(
                    _TABLE, data=rows, schema=_schema(self._embedder.dimension)
                )
                return
            except Exception as exc:
                # Another writer created the table between the check and here. Its table is
                # the same table; open it and merge into it rather than failing the run,
                # which is what used to happen ("Table 'chunks' already exists").
                if _ALREADY_EXISTS not in str(exc).lower():
                    raise
                _log.warning("another writer created %r first; using it", _TABLE)
                table = self._table = self._db.open_table(_TABLE)
        (
            table.merge_insert("chunk_id")
            .when_matched_update_all()
            .when_not_matched_insert_all()
            .execute(rows)
        )

    def refresh_indices(self) -> None:
        """Make every index cover every row. Called once at the end of an ingest run.

        This is a **write**, and an expensive one: ``optimize()`` runs over the whole table
        and its cost rises as the table grows. Calling it per document made ingest
        super-linear -- measured at 86.5% of wall time at 200 documents, 94.2% at 800, with
        the per-call cost climbing from 444 ms to 2,787 ms *within* a single 800-document
        run. One call per run instead took 800 documents from 1,384.2 s to 116.4 s (11.9x),
        and the factor grows with corpus size.

        Deferring it is safe because lancedb scans rows an index does not yet cover, so a
        query is answered correctly either way -- verified on 0.41.0, the version this is
        tested against, and ``test_a_row_the_search_index_does_not_cover_is_still_found``
        is the test that will say so if an upgrade changes it. The refresh is still done at
        the end of every run so the index is never left stale between runs, and it is never
        called from a read: a serving process writes nothing.
        """
        table = self._current_table()
        if table is None:
            return
        self._ensure_indices_exist()
        if any(info.num_unindexed_rows > 0 for info in table.list_indices()):
            self._retrying(table.optimize)

    def _ensure_indices_exist(self) -> None:
        """Create any index the table does not have yet, and refresh none of them."""
        covered = {tuple(info.columns) for info in self._table.list_indices()}
        if (_FTS_COLUMN,) not in covered:
            self._retrying(
                lambda: self._table.create_index(_FTS_COLUMN, config=FTS(), replace=True)
            )
        for column in _SCALAR_COLUMNS:
            if (column,) not in covered:
                self._retrying(
                    lambda column=column: self._table.create_index(
                        column, config=BTree(), replace=True
                    )
                )

    # ---- reads ----

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        rows = self._select(col("chunk_id") == lit(chunk_id))
        return rows[0] if rows else None

    def get_document_chunks(self, doc_id: str) -> list[Chunk]:
        return sorted(self._select(col("doc_id") == lit(doc_id)), key=lambda c: c.position)

    def count(self, source_id: str | None = None) -> int:
        table = self._current_table()
        if table is None:
            return 0
        if source_id is None:
            return int(table.count_rows())
        # count_rows() only accepts a SQL string, not an expression, so fetch the matching ids
        # through the bound-literal predicate rather than splicing source_id into SQL.
        rows = self._select(col("source_id") == lit(source_id), columns=["chunk_id"], as_chunks=False)
        return len(rows)

    def bm25(
        self, query: str, limit: int, sources: list[str] | None
    ) -> list[tuple[Chunk, float]]:
        """Keyword search. Scores are BM25 relevance, higher is better.

        Empty when the table has no full-text index at all, which LanceDB refuses to search
        rather than scanning. That is reachable: a process killed between ``create_table``
        and the index creation leaves exactly such a table, and a read-only serving process
        must neither raise on every query nor repair it. The vector leg is unaffected, so a
        hybrid search still answers, and the next ingest run creates the index.
        """
        table = self._current_table()
        if table is None or limit <= 0 or not query.strip():
            return []
        predicate = self._sources_predicate(sources)
        if predicate is False:
            return []
        builder = table.search(query, query_type="fts")
        if predicate is not None:
            builder = builder.where(predicate)
        try:
            rows = builder.limit(limit).select(_BM25_COLUMNS).to_arrow().to_pylist()
        except ValueError as exc:
            if "full text search" not in str(exc).lower():
                raise
            _log.warning("no full-text index on %r; keyword search is unavailable", _FTS_COLUMN)
            return []
        return [(_to_chunk(r), float(r["_score"])) for r in rows]

    def vector(
        self, query: str, limit: int, sources: list[str] | None
    ) -> list[tuple[Chunk, float]]:
        """Semantic search. Scores are cosine similarity, higher is better."""
        table = self._current_table()
        if table is None or limit <= 0:
            return []
        predicate = self._sources_predicate(sources)
        if predicate is False:
            return []
        builder = table.search(self._embedder.embed_query(query)).distance_type("cosine")
        if predicate is not None:
            builder = builder.where(predicate)
        rows = builder.limit(limit).select(_VECTOR_COLUMNS).to_arrow().to_pylist()
        return [(_to_chunk(r), 1.0 - float(r["_distance"])) for r in rows]

    def texts_containing(
        self, substring: str, sources: list[str] | None, limit: int
    ) -> list[str]:
        """Up to ``limit`` chunk texts that contain ``substring``, ignoring case.

        A **substring** match on the ``text`` column, pushed down as a bound-literal
        predicate, and deliberately not a full-text query. The full-text index tokenises
        ``VC-2026-9999`` into ``vc``/``2026``/``9999``, every one of which occurs in a corpus
        holding ``VC-2026-0700``, so BM25 reports a reference the corpus does not contain as
        present. This is what the relevance floor (``mcpify.retriever``) asks when it has to
        be right rather than fast; the word-boundary decision is the caller's, over the texts
        this returns.

        Scoped by the same ``sources`` filter a search used: ``None`` searches everything, a
        list restricts, and an empty list matches nothing. ``limit`` bounds how much text one
        call can pull into memory -- a token that is a substring of most of the corpus would
        otherwise materialise most of the corpus -- so a caller must treat a full result as
        "at least this many" and not as "all of them".

        A read, like every other method in this section: no index is created, nothing is
        optimized, and no table version is published.
        """
        table = self._current_table()
        if table is None or limit <= 0 or not substring:
            return []
        predicate = col(_FTS_COLUMN).lower().contains(lit(substring.lower()))
        scope = self._sources_predicate(sources)
        if scope is False:
            return []
        if scope is not None:
            predicate = scope & predicate
        rows = (
            table.search()
            .where(predicate)
            .select([_FTS_COLUMN])
            .limit(limit)
            .to_arrow()
            .to_pylist()
        )
        return [row[_FTS_COLUMN] for row in rows]

    # ---- helpers ----

    @staticmethod
    def _sources_predicate(sources: list[str] | None) -> Expr | bool | None:
        """``None``: no filter. ``False``: matches nothing. Otherwise a bound-literal predicate."""
        if sources is None:
            return None
        if not sources:
            return False
        return col("source_id").isin(list(sources))

    def _select(
        self, predicate: Expr, *, columns: list[str] | None = None, as_chunks: bool = True
    ) -> list[Any]:
        table = self._current_table()
        if table is None:
            return []
        rows = table.search().where(predicate).select(columns or list(_FIELDS)).to_arrow()
        rows = rows.to_pylist()
        return [_to_chunk(r) for r in rows] if as_chunks else rows
