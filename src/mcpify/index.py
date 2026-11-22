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
* Every predicate is built with LanceDB's expression API (values are bound as literals), never
  by splicing ids into SQL text. ``lancedb>=0.41`` is the tested floor; ``lancedb.expr``
  (``col``, ``lit``, ``isin``) is newer API and untested below it.

Known limitations:

* Vector search is a flat scan with no ANN index: results are exact, and this is expected to
  matter only around 100k+ chunks.
* Every upsert adds table versions; there is no cleanup tuning.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import lancedb
import pyarrow as pa
from lancedb.expr import Expr, col, lit
from lancedb.index import FTS

from mcpify.config import Settings
from mcpify.embeddings import Embedder
from mcpify.models import Chunk

_TABLE = "chunks"
_WRITE_BATCH = 64
_FIELDS = ("chunk_id", "doc_id", "source_id", "title", "section", "text", "uri", "position")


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
        if self._current_table() is not None:
            self._ensure_fts_current()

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
            self._write(rows)
        self._ensure_fts_current()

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

    def _write(self, rows: list[dict[str, Any]]) -> None:
        table = self._current_table()
        if table is None:
            self._table = self._db.create_table(
                _TABLE, data=rows, schema=_schema(self._embedder.dimension)
            )
            return
        (
            table.merge_insert("chunk_id")
            .when_matched_update_all()
            .when_not_matched_insert_all()
            .execute(rows)
        )

    def _ensure_fts_current(self) -> None:
        """Make the full-text index cover every row in the table."""
        fts = next((i for i in self._table.list_indices() if i.index_type == "FTS"), None)
        if fts is None:
            self._table.create_index("text", config=FTS(), replace=True)
        elif fts.num_unindexed_rows > 0:
            self._table.optimize()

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
        """Keyword search. Scores are BM25 relevance, higher is better."""
        table = self._current_table()
        if table is None or limit <= 0 or not query.strip():
            return []
        predicate = self._sources_predicate(sources)
        if predicate is False:
            return []
        builder = table.search(query, query_type="fts")
        if predicate is not None:
            builder = builder.where(predicate)
        rows = builder.limit(limit).to_arrow().to_pylist()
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
        rows = builder.limit(limit).to_arrow().to_pylist()
        return [(_to_chunk(r), 1.0 - float(r["_distance"])) for r in rows]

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
