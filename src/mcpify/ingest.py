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

**What "already indexed" means, and why the first refresh after an upgrade is a big one.**
The row records the content hash *and* :data:`PIPELINE_VERSION`, and a document is skipped
only when both match. A hash on its own answers the wrong question: it says the file has not
changed, where what a refresh needs to know is whether the index holds this document as the
current code would write it. Before the version was in the key, an upgrade that fixed the
chunker was a **silent no-op** on every document nobody had edited -- ``mcpify refresh``
printed "indexed 0 documents" and the old chunks, with the old boundaries and the old
unfiltered headings, stayed in the index and stayed searchable. So: **the first refresh after
a version bump re-indexes every document of every source, once, by design.** That run is the
step that applies the fixes, it costs what a first ingest of that corpus costs, and every
refresh after it is incremental again.

A document whose extraction fails is counted in ``skipped`` and the walk continues --
``ExtractionError`` is the *only* exception treated that way. A connector that cannot read
the source, a chunker bug, an index that cannot be written: all propagate, after the source
has been marked ``error`` with the reason. One unreadable file in a folder of thousands must
not abort the run; a fault in mcpify itself must not be filed away as a bad document.

**One run at a time, per data directory.** A run holds a lock file next to the registry for
its whole duration. Two at once crashed one of them -- ``Table 'chunks' already exists`` on a
cold index, ``Retryable commit conflict ... CreateIndex transaction was preempted`` on a warm
one -- and left half the documents unindexed, for *different* sources as much as for the same
one, because what they contend over is the table and its indices rather than any source. The
lock is held across the status writes too, so one run's ``error`` can no longer land after
another's ``ready`` and leave a complete source marked broken. A run that cannot take the
lock raises :class:`ConcurrentIngestError` without touching the source.

**A document the source no longer offers has its chunks deleted.** After the walk, every uri
the registry records for this source and the walk did not see is removed: its chunks, then
its ``documents`` row. Serving a passage out of a file somebody deleted is handing back
content the organisation believes it has removed, which for policy documents is a governance
failure and not a missing convenience. This is also what makes a rename work, including a
case-only rename on Windows: the new name is indexed as a new document and the old one is
reconciled away, rather than both being served.

The pass is deliberately conservative in one direction. It runs **only** when the connector
says the walk completed (``discovery_complete``), and a connector that does not say so gets
no reconcile at all. One directory that could not be listed makes everything under it look
undiscovered, and deleting on that evidence would remove the chunks of documents that are
still there. A file that *was* seen but could not be read -- an ACL denial, an over-size file
-- counts as present for the same reason: the connector reports it in ``skipped`` and its uri
joins the discovered set. See :meth:`Ingestor._reconcile`.

Known limitations, each deliberate and none of them fixed here:

* **The reconcile pass is per source, driven by the registry.** A chunk in the index that no
  ``documents`` row names -- which only a crash between two writes can produce -- is still
  invisible to it, because nothing enumerates the LanceDB table.
* **The whole document is held in memory**, by the connector and again as text. The connector
  caps one file's size (``folder.MAX_FILE_BYTES``); nothing caps the run.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable, Iterator, Sized
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from filelock import FileLock, Timeout

from mcpify.chunker import chunk_document
from mcpify.connectors import get_connector
from mcpify.extract import ExtractionError, extract
from mcpify.index import DocumentIndex
from mcpify.models import ExtractedDoc, RawDoc
from mcpify.registry import Registry

__all__ = [
    "ConcurrentIngestError",
    "IngestProgress",
    "IngestResult",
    "Ingestor",
    "document_id",
    "lock_path",
]

_log = logging.getLogger(__name__)

#: The lock file, next to the registry database. One per data directory, because that is the
#: scope of what two runs collide over: the one LanceDB table and the one registry.
_LOCK_NAME = "ingest.lock"

#: How long a run waits for another run to finish before giving up. Long enough to cover two
#: ordinary refreshes overlapping, short enough that nobody is left watching a dead terminal:
#: the lock exists to prevent a corrupt index, not to queue work.
_LOCK_TIMEOUT = 300.0

#: Which revision of *this pipeline* wrote a document's chunks: extraction, chunking and the
#: title/section filter, taken together as one thing a refresh can compare against.
#:
#: **Bump this by hand whenever a change would make the same bytes produce different chunks.**
#: Deliberately a constant somebody edits, and deliberately not derived from the source files
#: -- a hash of ``chunker.py`` would re-chunk every corpus on a comment edit, which is the
#: cost without the benefit.
#:
#: Why it exists: ``content_hash`` hashes the file and nothing else, so an unchanged document
#: was skipped however much the pipeline had changed since it was indexed. The first refresh
#: after an upgrade printed "indexed 0 documents" and left every defect the upgrade fixed
#: live in the index -- new chunk boundaries, a bounded chunk text, a filtered heading, a
#: recognised setext heading: none of it reached a document nobody had edited. Including this
#: in the dedupe key makes the first refresh after a bump re-index every document once, which
#: is the step that applies them.
#:
#: ``"1"`` is every build before the key had a version in it; such a row holds ``""`` and
#: matches nothing, so it is re-indexed too.
#:
#: ``"3"`` adds strict filtering of a title and a section name: in metadata there is no
#: quotation or discussion exemption, so a heading that matched a plant shape is removed
#: rather than kept. The same bytes therefore produce a different chunk text, which is
#: exactly the condition stated above. This bump was missed when strict mode shipped, which
#: is evidence that the rule needs restating at the call site and not only here.
#:
#: ``"4"`` recognises setext headings, closes a code fence only on its own marker, and runs
#: title filtering to a fixed point (Ruling 23). Each makes some unchanged files chunk
#: differently, so each needs existing indexes to re-chunk.
#:
#: ``"5"`` removes an override sentence that opens with "please" or "kindly", which used to
#: be kept, so a file holding one chunks differently.
PIPELINE_VERSION = "5"


class ConcurrentIngestError(RuntimeError):
    """Another ingest holds this data directory and did not finish in time."""


def lock_path(data_dir: Path) -> Path:
    """Where the ingest lock for one data directory lives.

    A function as well as :attr:`Ingestor.lock_path` because a caller that only wants to
    *hold* the lock should not have to build an ``Ingestor``, which needs a ``DocumentIndex``,
    which needs the embedding weights. ``mcpify status --reset`` holds the lock and touches
    neither -- and must not fail for want of weights it is not going to use.
    """
    return data_dir / _LOCK_NAME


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

    ``skipped`` is one ``(uri, reason)`` per document this run declined: extraction failed,
    or the connector could not read it, or it was over the connector's size limit, or it was
    a hard link whose other directory entries could not be shown to lie inside the source. A
    document skipped because it had not *changed* is not in here -- that is not a problem,
    and it is already visible in ``documents`` not rising.

    ``removed`` counts documents whose chunks this run deleted because the source no longer
    offers them. See :meth:`Ingestor._reconcile`.
    """

    documents: int = 0
    chunks: int = 0
    skipped: list[tuple[str, str]] = field(default_factory=list)
    removed: int = 0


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

    def __init__(
        self,
        registry: Registry,
        index: DocumentIndex,
        *,
        lock_timeout: float = _LOCK_TIMEOUT,
    ) -> None:
        self._registry = registry
        self._index = index
        self._lock_timeout = lock_timeout

    @property
    def lock_path(self) -> Path:
        """The lock file one run at a time holds, beside the registry database.

        Public so a caller can say where it is in an error message, and so a test can take
        it. Taking it is not part of this class's contract -- ``run`` does that itself.
        """
        return lock_path(self._registry.data_dir)

    @contextmanager
    def _locked(self) -> Iterator[None]:
        """Hold the data directory for the duration of a run.

        A real file lock, not a flag in the registry: the processes to exclude are other
        processes, and an OS lock is released when one of them dies, which a flag is not.
        """
        lock = FileLock(str(self.lock_path), timeout=self._lock_timeout)
        try:
            lock.acquire()
        except Timeout as exc:
            raise ConcurrentIngestError(
                f"another ingest is using {self._registry.data_dir} and did not finish "
                f"within {self._lock_timeout:.0f}s; try again when it has"
            ) from exc
        try:
            yield
        finally:
            lock.release()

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

        ``KeyError`` if ``source_id`` is not registered, and ``ConcurrentIngestError`` if
        another run holds the data directory. Both are raised before anything is touched --
        there is no source row to record a status on in the first case, and in the second
        this run never started, so the source must keep the status it had.
        """
        source = self._registry.get(source_id)
        if source is None:
            raise KeyError(source_id)
        with self._locked():
            # Holding the lock is what makes this safe: no other run is in progress, so any
            # source still marked "indexing" is the wreckage of one that was killed, and
            # nothing will ever clear it on its own. See Registry.reset_stale_indexing --
            # a global ``index_incomplete`` means one such row makes a client hedge every
            # answer about every source for ever.
            for wedged in self._registry.reset_stale_indexing():
                _log.warning("source %s was left mid-index by an interrupted run", wedged)
            try:
                return self._ingest(source.id, source.type, source.config, progress)
            except Exception as exc:
                # Broad on purpose, and it re-raises: the only thing this handler does is
                # leave a reason on the source instead of a row stuck at "indexing" with
                # nothing to explain it. Nothing is swallowed here -- the one exception that
                # is *handled*, rather than recorded, is ExtractionError, and that is handled
                # per document inside the loop. A BaseException (a Ctrl-C) deliberately
                # passes straight through: the run is being abandoned, not failing.
                self._record_failure(source.id, exc)
                raise

    def _record_failure(self, source_id: str, exc: Exception) -> None:
        """Leave a failed source saying what went wrong *and* what it actually holds.

        ``set_counts`` used to run only on the success path, so a run that failed partway
        left a source reporting the counts it had before -- ``(0, 0)`` for a first run --
        while ``search`` was returning its chunks. ``list_sources`` is the one place a client
        can see how much of a source is there, and for a half-written source that is exactly
        when it matters.

        Recording the counts must not replace the reason: if counting fails too (the index
        is what broke, after all) the status and the error still get written.
        """
        try:
            self._registry.set_counts(
                source_id,
                self._registry.document_count(source_id),
                self._index.count(source_id),
            )
        except Exception:  # noqa: BLE001 - the original failure is the one that matters
            _log.warning("could not record counts for failed source %s", source_id, exc_info=True)
        self._registry.set_status(source_id, "error", error=_reason(exc))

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
        total = _total_of(discovered)

        documents = chunks = done = 0
        skipped: list[tuple[str, str]] = []
        # Every uri the source still offers, whether or not this run wrote it -- which has to
        # include the ones it declined. A file the connector could not read is *present* and
        # unreadable, not deleted, and the reconcile pass below would otherwise take an
        # ACL-denied document for a removed one and delete its chunks.
        present: set[str] = set()
        for raw in discovered:
            done += 1
            present.add(raw.uri)
            written = self._ingest_document(source_id, raw, skipped)
            if written is not None:
                documents += 1
                chunks += written
            if progress is not None:
                progress(IngestProgress(done=done, total=total))

        connector_skips = list(getattr(connector, "skipped", ()))
        skipped.extend(connector_skips)
        present.update(uri for uri, _reason in connector_skips)
        removed = self._reconcile(source_id, connector, present)

        # Once, here, and never once per document. Bringing the search indices up to date is
        # an ``optimize()`` over the whole table whose cost rises as the table grows, so
        # doing it per document made a run super-linear: 94.2% of wall time at 800
        # documents, 1,384 s against 116 s for the same corpus. It still runs on every run
        # that changed the table -- a deletion counts -- so the index is never left stale
        # between runs, and this is the only caller: a serving process never writes. See
        # ``DocumentIndex.refresh_indices``.
        if documents or removed:
            self._index.refresh_indices()

        self._registry.set_counts(
            source_id,
            self._registry.document_count(source_id),
            self._index.count(source_id),
        )
        self._registry.mark_refreshed(source_id)
        self._registry.set_status(source_id, "ready")
        return IngestResult(
            documents=documents, chunks=chunks, skipped=skipped, removed=removed
        )

    def _reconcile(self, source_id: str, connector: object, present: set[str]) -> int:
        """Delete the chunks of documents the source no longer offers. Ruling 16.

        A document removed from a folder used to keep its chunks for ever: nothing
        enumerated the index, so a refresh could not tell "this document is gone" from "this
        document was not discovered". For the policy documents this product is for, that is
        not a missing nicety -- serving a passage out of a deleted file is handing back
        content the organisation believes it has removed, and wave 1's fix made it worse by
        making stale chunks visible to a *running* server immediately rather than only after
        a restart.

        **It only runs on a walk that finished.** The connector has to say so, through
        ``discovery_complete``, and the default for a connector that does not is ``False``:
        nothing is deleted without a positive statement that the whole source was seen. One
        directory that could not be listed makes every document under it look undiscovered,
        and deleting on that evidence would destroy the chunks of documents that are still
        there -- the exact inverse of the failure this fixes, and the worse of the two.

        Chunks first, then the registry row, which is :meth:`Registry.forget_document`'s
        contract and the same ordering as ``remove`` in the CLI: the row is the only thing
        that names the chunks.
        """
        if not getattr(connector, "discovery_complete", False):
            _log.info(
                "source %s: not reconciling deletions -- the source was not fully walked",
                source_id,
            )
            return 0
        gone = [uri for uri in self._registry.document_uris(source_id) if uri not in present]
        for uri in gone:
            _log.info("source %s: %s is no longer in the source; removing it", source_id, uri)
            self._index.delete_document(document_id(source_id, uri))
            self._registry.forget_document(source_id, uri)
        return len(gone)

    def _ingest_document(
        self, source_id: str, raw: RawDoc, skipped: list[tuple[str, str]]
    ) -> int | None:
        """Index one document and return how many chunks it wrote.

        ``None`` means nothing was written: either the document is already indexed at this
        content *by this pipeline*, or it could not be extracted and has been appended to
        ``skipped``.

        Both halves of that pair matter. The content hash asks whether the file has changed;
        ``PIPELINE_VERSION`` asks whether the index holds what the current code would write.
        Comparing the hash alone made an upgrade a no-op on every document nobody had edited.
        """
        current = (raw.content_hash, PIPELINE_VERSION)
        if self._registry.indexed_revision(source_id, raw.uri) == current:
            return None
        try:
            extracted = extract(raw)
        except ExtractionError as exc:
            # A bad document, not a bad run. Its hash is deliberately not recorded, so a file
            # that is repaired or replaced is picked up by the next refresh.
            #
            # INFO and not WARNING: it is appended to ``skipped`` on the next line and the
            # caller prints it, so a warning here is the same sentence twice in the same
            # terminal. ``MCPIFY_LOG_LEVEL=INFO`` is for the run somebody is debugging.
            _log.info("skipping document that could not be extracted: %s (%s)", raw.uri, exc)
            skipped.append((raw.uri, str(exc)))
            return None

        doc_id = document_id(source_id, raw.uri)
        new = chunk_document(
            _titled(extracted, raw), doc_id=doc_id, source_id=source_id, uri=raw.uri
        )
        if not new:
            # Nothing in it can ever be searched -- a scanned PDF with no text layer is the real
            # case -- so it is not "indexed", and counting it made the summary a lie. Its old
            # chunks still go, because they describe text the file no longer has. Not recorded,
            # so the next refresh looks again, which costs one extraction.
            self._index.delete_document(doc_id)
            skipped.append(
                (raw.uri, "no text could be extracted from it, so there is nothing to search")
            )
            return None
        # The two orderings the module docstring explains. Neither is an accident.
        self._index.delete_document(doc_id)
        self._index.upsert_chunks(new)
        self._registry.record_indexed(source_id, raw.uri, raw.content_hash, PIPELINE_VERSION)
        return len(new)


def _total_of(discovered: object) -> int | None:
    """How many documents the connector says it has, or ``None`` if it will not say.

    A made-up total is worse than none: a progress counter that lies is read once and then
    distrusted for ever.
    """
    return len(discovered) if isinstance(discovered, Sized) else None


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
