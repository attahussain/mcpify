"""LanceDB-backed chunk index with independent BM25 and vector search.

One table, ``chunks``, keyed on ``chunk_id``. Each row carries the chunk fields, a 384-d
embedding (``vector``) and the raw ``text``, which has a full-text (BM25) index.

Design notes that matter to callers:

* ``upsert_chunks`` is a merge-insert on ``chunk_id``: re-indexing a document replaces rows in
  place (new text, new vector) and never duplicates them.
* A LanceDB full-text index may not cover rows written after it was built. (On lancedb 0.41,
  the version this was tested against, queries also scan unindexed rows, so results are correct
  either way; the guard is against that behaviour changing.) Every upsert therefore ends by
  bringing the index up to date (``optimize``), but only when it has unindexed rows, so opening
  an already-current table, for example in a read-only serving process, writes nothing.
* Nothing is created until the first upsert. Before that, reads return empty results.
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
        if _TABLE in self._db.list_tables().tables:
            self._table = self._db.open_table(_TABLE)
            self._ensure_fts_current()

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
        if self._table is None:
            return
        self._table.delete(col("doc_id") == lit(doc_id))

    def delete_source(self, source_id: str) -> None:
        """Remove every chunk of one source. A no-op if nothing matches."""
        if self._table is None:
            return
        self._table.delete(col("source_id") == lit(source_id))

    def _write(self, rows: list[dict[str, Any]]) -> None:
        if self._table is None:
            self._table = self._db.create_table(
                _TABLE, data=rows, schema=_schema(self._embedder.dimension)
            )
            return
        (
            self._table.merge_insert("chunk_id")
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
        if self._table is None:
            return 0
        if source_id is None:
            return int(self._table.count_rows())
        # count_rows() only accepts a SQL string, not an expression, so fetch the matching ids
        # through the bound-literal predicate rather than splicing source_id into SQL.
        rows = self._select(col("source_id") == lit(source_id), columns=["chunk_id"], as_chunks=False)
        return len(rows)

    def bm25(
        self, query: str, limit: int, sources: list[str] | None
    ) -> list[tuple[Chunk, float]]:
        """Keyword search. Scores are BM25 relevance, higher is better."""
        if self._table is None or limit <= 0 or not query.strip():
            return []
        predicate = self._sources_predicate(sources)
        if predicate is False:
            return []
        builder = self._table.search(query, query_type="fts")
        if predicate is not None:
            builder = builder.where(predicate)
        rows = builder.limit(limit).to_arrow().to_pylist()
        return [(_to_chunk(r), float(r["_score"])) for r in rows]

    def vector(
        self, query: str, limit: int, sources: list[str] | None
    ) -> list[tuple[Chunk, float]]:
        """Semantic search. Scores are cosine similarity, higher is better."""
        if self._table is None or limit <= 0:
            return []
        predicate = self._sources_predicate(sources)
        if predicate is False:
            return []
        builder = self._table.search(self._embedder.embed_query(query)).distance_type("cosine")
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
        if self._table is None:
            return []
        rows = self._table.search().where(predicate).select(columns or list(_FIELDS)).to_arrow()
        rows = rows.to_pylist()
        return [_to_chunk(r) for r in rows] if as_chunks else rows
