"""The pipeline that walks a source and puts it in the index.

One document at a time: discover, extract, chunk, write. Nothing here reads a source
directly -- that is the connector's job -- and nothing here writes to a source at all.

Two orderings in :meth:`Ingestor.run` are load-bearing, and both are there because the
process can stop between any two statements.

**Delete before upsert.** ``delete_document`` then ``upsert_chunks``, in that order, for
every document that is being written. The upsert alone would merge the new chunks over the
old ones by ``chunk_id``, which leaves the trailing chunks of a document that has got shorter
stranded in the index: nothing will ever update them, because the position they were written
at no longer exists, and a search would keep returning the removed text. The pair is **not**
atomic and is not made so. A crash between the two leaves the document absent from the index
until the next refresh, which is a tolerable state because it is self-correcting: the content
hash is not recorded either, so the next run indexes the document again.

**Upsert before recording the hash.** The registry row that says "this document, at this
hash, is indexed" is written only after the chunks are in the index. The other order is the
one unrecoverable failure available here: record the hash, crash before writing the chunks,
and every later refresh skips a document that is not in the index and never will be.

A document whose extraction fails is counted in ``skipped`` and the walk continues --
``ExtractionError`` is the *only* exception treated that way. A connector that cannot read
the source, a chunker bug, an index that cannot be written: all propagate, after the source
has been marked ``error`` with the reason. One unreadable file in a folder of thousands must
not abort the run; a fault in mcpify itself must not be filed away as a bad document.

Known limitations, each deliberate and none of them fixed here:

* **A document deleted from the source keeps its chunks.** Nothing enumerates the index, so a
  refresh cannot tell "this document is gone" from "this document was not discovered". Its
  chunks, its ``documents`` row and its share of both counts all survive until the source is
  removed (``Registry.remove`` plus ``DocumentIndex.delete_source``) and re-added. An edited
  document is handled; a deleted one is not.
* **Two ingests of one source at once would interleave.** Nothing locks a source. The registry
  does not prevent it and neither does this module.
* **The whole document is held in memory**, by the connector and again as text. There is no
  size limit anywhere in the path.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable, Sized
from dataclasses import dataclass, field

from mcpify.chunker import chunk_document
from mcpify.connectors import get_connector
from mcpify.extract import ExtractionError, extract
from mcpify.index import DocumentIndex
from mcpify.models import ExtractedDoc, RawDoc
from mcpify.registry import Registry

__all__ = ["IngestProgress", "IngestResult", "Ingestor", "document_id"]

_log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class IngestProgress:
    """How far a run has got, handed to the caller's callback once per document.

    ``done`` counts every document the connector has yielded so far, whether it was indexed,
    skipped as unchanged, or skipped because it could not be extracted -- it measures the walk,
    not the work. ``total`` is the number of documents the connector said it had, and is
    ``None`` when it streams them and does not know; a made-up total is worse than none.
    """

    done: int
    total: int | None = None


@dataclass(frozen=True, slots=True)
class IngestResult:
    """What one run did.

    ``documents`` and ``chunks`` count what this run *wrote*, so a refresh that found nothing
    changed reports zero and zero. What the source holds in total is on the ``Source`` record,
    in ``doc_count`` and ``chunk_count``.

    ``skipped`` is one ``(uri, reason)`` per document whose extraction failed. A document
    skipped because it had not changed is not in here -- it is not a problem, and it is
    already visible in ``documents`` not rising.
    """

    documents: int = 0
    chunks: int = 0
    skipped: list[tuple[str, str]] = field(default_factory=list)


def document_id(source_id: str, uri: str) -> str:
    """The index's id for one document: a pure function of its source and its uri.

    Keyed on the uri rather than on the content, so the id survives an edit and
    ``delete_document`` can replace a document's chunks with its new ones. Namespaced by
    source, so two sources configured over the same folder hold separate copies and
    re-indexing one cannot delete the other's chunks.
    """
    return hashlib.sha256(f"{source_id}\x00{uri}".encode()).hexdigest()[:32]


class Ingestor:
    """Indexes a configured source, one document at a time."""

    def __init__(self, registry: Registry, index: DocumentIndex) -> None:
        self._registry = registry
        self._index = index

    def run(
        self,
        source_id: str,
        *,
        progress: Callable[[IngestProgress], None] | None = None,
    ) -> IngestResult:
        """Index everything in one source that is not already indexed at its current content.

        The source is marked ``indexing`` for the duration, then ``ready`` with fresh counts
        and a refresh timestamp. Any failure other than a document's own extraction marks it
        ``error``, records the reason on it, and re-raises: the caller decides what a failed
        source means, and ``list_sources`` can say the index is stale rather than let a model
        answer from old material.

        ``KeyError`` if ``source_id`` is not registered. That is raised before anything is
        touched, because there is no source row to record a status on.
        """
        source = self._registry.get(source_id)
        if source is None:
            raise KeyError(source_id)
        try:
            return self._ingest(source.id, source.type, source.config, progress)
        except Exception as exc:
            # Broad on purpose, and it re-raises: the only thing this handler does is leave a
            # reason on the source instead of a row stuck at "indexing" with nothing to
            # explain it. Nothing is swallowed here -- the one exception that is *handled*,
            # rather than recorded, is ExtractionError, and that is handled per document
            # inside the loop. A BaseException (a Ctrl-C) deliberately passes straight
            # through: the run is being abandoned, not failing.
            self._registry.set_status(source.id, "error", error=_reason(exc))
            raise

    def _ingest(
        self,
        source_id: str,
        source_type: str,
        config: dict[str, object],
        progress: Callable[[IngestProgress], None] | None,
    ) -> IngestResult:
        self._registry.set_status(source_id, "indexing")
        # Both of these raise for a misconfigured source -- an unregistered type, an
        # unusable config -- before any document is read, so such a failure is reported
        # against the source and not against a document.
        connector = get_connector(source_type)
        discovered = connector.discover(dict(config))
        total = len(discovered) if isinstance(discovered, Sized) else None

        documents = chunks = done = 0
        skipped: list[tuple[str, str]] = []
        for raw in discovered:
            done += 1
            written = self._ingest_document(source_id, raw, skipped)
            if written is not None:
                documents += 1
                chunks += written
            if progress is not None:
                progress(IngestProgress(done=done, total=total))

        # Once, here, and never once per document. Bringing the search indices up to date is
        # an ``optimize()`` over the whole table whose cost rises as the table grows, so
        # doing it per document made a run super-linear: 94.2% of wall time at 800
        # documents, 1,384 s against 116 s for the same corpus. It still runs on every run
        # that wrote something, so the index is never left stale between runs, and this is
        # the only caller -- a serving process never writes. See
        # ``DocumentIndex.refresh_indices``.
        if documents:
            self._index.refresh_indices()

        self._registry.set_counts(
            source_id,
            self._registry.document_count(source_id),
            self._index.count(source_id),
        )
        self._registry.mark_refreshed(source_id)
        self._registry.set_status(source_id, "ready")
        return IngestResult(documents=documents, chunks=chunks, skipped=skipped)

    def _ingest_document(
        self, source_id: str, raw: RawDoc, skipped: list[tuple[str, str]]
    ) -> int | None:
        """Index one document and return how many chunks it wrote.

        ``None`` means nothing was written: either the document is already indexed at this
        content, or it could not be extracted and has been appended to ``skipped``.
        """
        if self._registry.indexed_hash(source_id, raw.uri) == raw.content_hash:
            return None
        try:
            extracted = extract(raw)
        except ExtractionError as exc:
            # A bad document, not a bad run. Its hash is deliberately not recorded, so a file
            # that is repaired or replaced is picked up by the next refresh.
            _log.warning("skipping document that could not be extracted: %s (%s)", raw.uri, exc)
            skipped.append((raw.uri, str(exc)))
            return None

        doc_id = document_id(source_id, raw.uri)
        new = chunk_document(
            _titled(extracted, raw), doc_id=doc_id, source_id=source_id, uri=raw.uri
        )
        # The two orderings the module docstring explains. Neither is an accident.
        self._index.delete_document(doc_id)
        self._index.upsert_chunks(new)
        self._registry.record_indexed(source_id, raw.uri, raw.content_hash)
        return len(new)


def _titled(extracted: ExtractedDoc, raw: RawDoc) -> ExtractedDoc:
    """``extracted``, falling back to the connector's title when the document carries none.

    Plain text and Markdown have no title to extract, and this is the only place that holds
    both the extracted document and the ``RawDoc`` the connector built -- where, for a folder,
    the title is the file's name. Without the fallback every Markdown chunk is titled "",
    which is the title a search result shows.
    """
    if extracted.title or not raw.title:
        return extracted
    return extracted.model_copy(update={"title": raw.title})


def _reason(exc: Exception) -> str:
    """A message for ``Source.last_error``: the exception's text, or its type if it has none.

    ``KeyError("x")`` stringifies to ``"'x'"`` and a bare ``RuntimeError()`` to ``""``, and an
    empty ``last_error`` under an ``error`` status says nothing at all to whoever has to fix it.
    """
    return str(exc) or type(exc).__name__
