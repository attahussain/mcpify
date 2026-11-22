"""Tests for the ingest pipeline: connector -> extract -> chunk -> index.

Three properties get more attention than the counting:

* **A bad document is not a bad run.** One file whose extraction fails is recorded and the
  walk continues. Anything else -- a connector that cannot read the source, an index that
  cannot be written -- propagates, after the source has been marked ``error``.
* **The two write orders.** ``delete_document`` runs before ``upsert_chunks`` for a document,
  so re-indexing replaces rather than merges; and the content hash is recorded in the registry
  only *after* the chunks are in the index, so a crash cannot leave a document marked indexed
  that was never indexed.
* **A second run does nothing.** An unchanged document is recognised by its content hash and
  neither extracted nor written again.

Chunk ids are hash-derived and no test chooses one. A document is identified by its ``uri``,
and its ``doc_id`` by ``document_id(source_id, uri)`` -- the same pure function the pipeline
uses, so a test can address a document without knowing how the digest is built.

All fixture documents are fictional.
"""

import hashlib
from pathlib import Path

import pytest

import mcpify.ingest as ingest_module
from mcpify.config import Settings
from mcpify.connectors import ConnectorConfigError, register_connector
from mcpify.extract import ExtractionError
from mcpify.index import DocumentIndex
from mcpify.ingest import IngestProgress, IngestResult, Ingestor, document_id
from mcpify.models import RawDoc
from mcpify.registry import Registry

# ---- fictional corpus -------------------------------------------------------------------

HEAT = """# Heat policy

Outdoor work at the Northgate depot stops when the measured heat index rises above
thirty-eight degrees Celsius, and the shift supervisor logs the time the crews came off
the yard.

## Rest breaks

Below that threshold crews take a shaded rest break of fifteen minutes in every hour and
drinking water is stationed at both gate houses.
"""

SCAFFOLD = """# Scaffolding

Every scaffold tower is inspected by a competent person before the first shift of the day
and after any alteration, with the inspection tag initialled at the access ladder.
"""

MEALS = """# Meals

The Northgate canteen serves a cooked meal from eleven thirty and keeps a vegetarian
option on the counter until the end of the late shift.
"""

CORRUPT_PDF = b"%PDF-1.4 this file claims to be a PDF and is not one"

# A fictional revision of HEAT. The words that change are whole tokens that appear nowhere
# else in the corpus ("Celsius" only in the original, "posted" only in the revision), so a
# keyword query for either one is a direct question about which revision is in the index.
# A revision differing only in "thirty-eight" vs "thirty-five" would not do: BM25 splits on
# the hyphen and "thirty" then matches both.
HEAT_REVISED = HEAT.replace("thirty-eight degrees Celsius", "the posted site maximum")


# ---- fixtures ---------------------------------------------------------------------------


@pytest.fixture
def settings(tmp_path, model_dir):
    return Settings(data_dir=tmp_path / "data", embedding_model_path=model_dir)


@pytest.fixture
def registry(settings):
    return Registry.from_settings(settings)


@pytest.fixture
def index(settings, embedder):
    return DocumentIndex(settings, embedder)


@pytest.fixture
def ingestor(registry, index):
    return Ingestor(registry, index)


def _write(folder: Path, **files: str | bytes) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for name, body in files.items():
        path = folder / name.replace("__", ".")
        if isinstance(body, bytes):
            path.write_bytes(body)
        else:
            path.write_text(body, encoding="utf-8")
    return folder


@pytest.fixture
def folder(tmp_path):
    """Three readable documents, named so the walk order is a_, b_, c_."""
    return _write(
        tmp_path / "handbook",
        a_heat__md=HEAT,
        b_scaffolding__md=SCAFFOLD,
        c_meals__md=MEALS,
    )


@pytest.fixture
def folder_source(registry, folder):
    return registry.add(name="handbook", type="folder", config={"path": str(folder)})


@pytest.fixture
def folder_with_corrupt_pdf(tmp_path):
    """Two readable documents with an unreadable PDF *between* them in walk order.

    Between, not last: a pipeline that aborted on the first failure would still index the
    first document, so a trailing bad file would not discriminate.
    """
    return _write(
        tmp_path / "mixed",
        a_heat__md=HEAT,
        b_broken__pdf=CORRUPT_PDF,
        c_meals__md=MEALS,
    )


@pytest.fixture
def folder_source_with_corrupt_pdf(registry, folder_with_corrupt_pdf):
    return registry.add(
        name="mixed", type="folder", config={"path": str(folder_with_corrupt_pdf)}
    )


@pytest.fixture
def broken_source(registry, tmp_path):
    """A folder source whose configured path is not a directory.

    ``FolderConnector.discover`` validates the config before yielding anything, so this is a
    connector-level failure: it is raised by the pipeline's own call, not by a document.
    """
    return registry.add(
        name="gone", type="folder", config={"path": str(tmp_path / "no-such-folder")}
    )


@pytest.fixture
def empty_source(registry, tmp_path):
    return registry.add(
        name="empty", type="folder", config={"path": str(_write(tmp_path / "empty"))}
    )


# ---- helpers ----------------------------------------------------------------------------


def uri_of(folder: Path, name: str) -> str:
    """The uri the folder connector will yield for one file, built the same way it does."""
    return (folder / name).resolve().as_uri()


def uris_of(folder: Path) -> list[str]:
    return sorted(path.resolve().as_uri() for path in folder.iterdir())


def chunks_for(index, source_id: str, folder: Path, name: str):
    return index.get_document_chunks(document_id(source_id, uri_of(folder, name)))


def text_of(index, source_id: str, folder: Path, name: str) -> str:
    return "\n".join(c.text for c in chunks_for(index, source_id, folder, name))


def spy_on(monkeypatch, index, calls: list[tuple[str, str]]):
    """Wrap the index's two write calls so the order they are made in is recorded.

    Each entry is ``(method, doc_id)``: both orders under test are about *which document* a
    call was for, so recording the method name alone would not discriminate.
    """
    delete, upsert = index.delete_document, index.upsert_chunks

    def record_delete(doc_id):
        calls.append(("delete_document", doc_id))
        return delete(doc_id)

    def record_upsert(chunks):
        calls.append(("upsert_chunks", chunks[0].doc_id if chunks else ""))
        return upsert(chunks)

    monkeypatch.setattr(index, "delete_document", record_delete)
    monkeypatch.setattr(index, "upsert_chunks", record_upsert)


# ---- the seven tests from the task brief ------------------------------------------------


def test_run_indexes_all_documents(ingestor, folder_source):
    result = ingestor.run(folder_source.id)
    assert result.documents == 3 and result.chunks > 0


def test_source_status_is_ready_after_successful_run(ingestor, registry, folder_source):
    ingestor.run(folder_source.id)
    assert registry.get(folder_source.id).status == "ready"


def test_status_is_indexing_during_run(ingestor, registry, folder_source):
    seen = []
    ingestor.run(
        folder_source.id,
        progress=lambda p: seen.append(registry.get(folder_source.id).status),
    )
    assert "indexing" in seen


def test_corrupt_file_is_skipped_and_run_completes(ingestor, folder_source_with_corrupt_pdf):
    result = ingestor.run(folder_source_with_corrupt_pdf.id)
    assert result.documents >= 1 and len(result.skipped) == 1


def test_skipped_document_records_uri_and_reason(ingestor, folder_source_with_corrupt_pdf):
    uri, reason = ingestor.run(folder_source_with_corrupt_pdf.id).skipped[0]
    assert uri.endswith(".pdf") and reason


def test_unchanged_documents_are_not_reindexed_on_second_run(ingestor, folder_source):
    ingestor.run(folder_source.id)
    assert ingestor.run(folder_source.id).documents == 0


def test_connector_failure_sets_source_status_error(ingestor, registry, broken_source):
    with pytest.raises(Exception):  # noqa: B017,PT011 -- narrowed in the test below
        ingestor.run(broken_source.id)
    assert registry.get(broken_source.id).status == "error"


# ---- what actually reached the index ----------------------------------------------------
#
# ``result.documents == 3`` is satisfied by a pipeline that counts documents and indexes
# nothing, so the counting tests above do not discriminate on their own.


def test_every_discovered_document_has_its_chunks_in_the_index(ingestor, index, folder_source, folder):
    ingestor.run(folder_source.id)
    for name in ("a_heat.md", "b_scaffolding.md", "c_meals.md"):
        assert chunks_for(index, folder_source.id, folder, name) != []


def test_indexed_chunk_text_is_the_document_text(ingestor, index, folder_source, folder):
    ingestor.run(folder_source.id)
    assert "thirty-eight degrees Celsius" in text_of(index, folder_source.id, folder, "a_heat.md")


def test_chunks_carry_the_source_and_the_document_uri(ingestor, index, folder_source, folder):
    ingestor.run(folder_source.id)
    chunk = chunks_for(index, folder_source.id, folder, "c_meals.md")[0]
    assert chunk.source_id == folder_source.id
    assert chunk.uri == uri_of(folder, "c_meals.md")


def test_a_heading_becomes_a_section(ingestor, index, folder_source, folder):
    ingestor.run(folder_source.id)
    sections = [c.section for c in chunks_for(index, folder_source.id, folder, "a_heat.md")]
    assert sections == ["Heat policy", "Rest breaks"]


def test_a_document_with_no_extracted_title_is_titled_from_the_connector(
    ingestor, index, folder_source, folder
):
    # Markdown carries no title, so the connector's title (the file stem) is the only one
    # there is. Mutation this catches: dropping the fallback, which leaves every Markdown
    # chunk with an empty title -- the field Task 12's search results show.
    ingestor.run(folder_source.id)
    titles = {c.title for c in chunks_for(index, folder_source.id, folder, "a_heat.md")}
    assert titles == {"a_heat"}


def test_reported_chunk_count_is_the_number_of_chunks_indexed(
    ingestor, index, folder_source
):
    result = ingestor.run(folder_source.id)
    assert result.chunks == index.count(folder_source.id) > 3


def test_documents_of_one_source_are_not_visible_as_another_source(
    ingestor, registry, index, folder, tmp_path
):
    # Two sources over the *same* folder. doc_id is namespaced by source, so neither
    # source's re-index can delete the other's chunks.
    first = registry.add(name="one", type="folder", config={"path": str(folder)})
    second = registry.add(name="two", type="folder", config={"path": str(folder)})
    ingestor.run(first.id)
    ingestor.run(second.id)
    assert index.count(first.id) == index.count(second.id) > 0
    assert {c.source_id for c in chunks_for(index, first.id, folder, "a_heat.md")} == {first.id}


# ---- a failed extraction is skipped, not fatal (Review Focus 1) -------------------------


def test_documents_after_a_failed_extraction_are_still_indexed(
    ingestor, index, folder_source_with_corrupt_pdf, folder_with_corrupt_pdf
):
    # The unreadable PDF sits between the two readable files. Mutation this catches: letting
    # ExtractionError out of the loop, which would index a_heat.md and never reach c_meals.md.
    ingestor.run(folder_source_with_corrupt_pdf.id)
    source_id = folder_source_with_corrupt_pdf.id
    assert chunks_for(index, source_id, folder_with_corrupt_pdf, "a_heat.md") != []
    assert chunks_for(index, source_id, folder_with_corrupt_pdf, "c_meals.md") != []


def test_a_skipped_document_is_not_counted_as_indexed(
    ingestor, folder_source_with_corrupt_pdf
):
    result = ingestor.run(folder_source_with_corrupt_pdf.id)
    assert result.documents == 2


def test_the_skipped_entry_names_the_document_that_failed(
    ingestor, folder_source_with_corrupt_pdf, folder_with_corrupt_pdf
):
    skipped = ingestor.run(folder_source_with_corrupt_pdf.id).skipped
    assert [uri for uri, _ in skipped] == [uri_of(folder_with_corrupt_pdf, "b_broken.pdf")]
    # The reason has to name the document and say what went wrong: an operator reads this to
    # decide whether to repair the file or leave it out.
    assert "b_broken.pdf" in skipped[0][1]


def test_a_source_with_a_failed_document_still_ends_ready(
    ingestor, registry, folder_source_with_corrupt_pdf
):
    ingestor.run(folder_source_with_corrupt_pdf.id)
    stored = registry.get(folder_source_with_corrupt_pdf.id)
    assert stored.status == "ready" and stored.last_error is None


def test_a_failed_document_leaves_no_chunks_behind(
    ingestor, index, folder_source_with_corrupt_pdf, folder_with_corrupt_pdf
):
    ingestor.run(folder_source_with_corrupt_pdf.id)
    assert chunks_for(
        index, folder_source_with_corrupt_pdf.id, folder_with_corrupt_pdf, "b_broken.pdf"
    ) == []


def test_a_failed_document_is_retried_rather_than_remembered_as_done(
    ingestor, folder_source_with_corrupt_pdf, folder_with_corrupt_pdf
):
    # Its hash must not be recorded: a document that failed today may extract cleanly after
    # the file is replaced, and a recorded hash would skip it for ever.
    ingestor.run(folder_source_with_corrupt_pdf.id)
    (folder_with_corrupt_pdf / "b_broken.pdf").unlink()
    (folder_with_corrupt_pdf / "b_broken.md").write_text(SCAFFOLD, encoding="utf-8")
    second = ingestor.run(folder_source_with_corrupt_pdf.id)
    assert second.documents == 1 and second.skipped == []


def test_only_extraction_failures_are_tolerated(ingestor, folder_source, monkeypatch):
    # A blanket ``except Exception`` around the per-document work would turn a bug anywhere
    # in chunking or indexing into a silently skipped document.
    def boom(raw):
        raise RuntimeError("not an extraction problem")

    monkeypatch.setattr(ingest_module, "extract", boom)
    with pytest.raises(RuntimeError):
        ingestor.run(folder_source.id)


def test_an_extraction_failure_is_not_an_index_failure(ingestor, index, folder_source, monkeypatch):
    def boom(raw):
        raise ExtractionError("unreadable")

    monkeypatch.setattr(ingest_module, "extract", boom)
    result = ingestor.run(folder_source.id)
    assert (result.documents, result.chunks) == (0, 0)
    assert len(result.skipped) == 3
    assert index.count(folder_source.id) == 0


# ---- incremental refresh ----------------------------------------------------------------


def test_a_second_run_writes_nothing_to_the_index(
    ingestor, index, folder_source, monkeypatch
):
    ingestor.run(folder_source.id)
    calls: list[tuple[str, str]] = []
    spy_on(monkeypatch, index, calls)
    assert ingestor.run(folder_source.id) == IngestResult(documents=0, chunks=0, skipped=[])
    assert calls == []


def test_a_second_run_does_not_re_extract(ingestor, folder_source, monkeypatch):
    # Skipping the *write* but still extracting would make a refresh cost as much as the
    # first index, which is the whole point of the content hash.
    ingestor.run(folder_source.id)
    monkeypatch.setattr(
        ingest_module, "extract", lambda raw: pytest.fail(f"re-extracted {raw.uri}")
    )
    assert ingestor.run(folder_source.id).documents == 0


def test_an_edited_document_is_reindexed(ingestor, index, folder_source, folder):
    ingestor.run(folder_source.id)
    (folder / "a_heat.md").write_text(HEAT_REVISED, encoding="utf-8")
    assert ingestor.run(folder_source.id).documents == 1
    assert "posted site maximum" in text_of(index, folder_source.id, folder, "a_heat.md")


def test_an_edited_document_leaves_no_stale_revision_anywhere_in_the_index(
    ingestor, index, folder_source, folder
):
    # Asked of the whole source with a keyword query, not of the document's own chunk rows:
    # a doc_id derived from the content writes the new revision under a *different* doc_id,
    # so looking the document up by uri would find only the new text and report success
    # while the old revision sat in the index beside it, retrievable, for ever.
    #
    # BM25 and not vector search: a keyword query matches only rows that contain the term,
    # whereas DocumentIndex.vector is a thresholdless flat scan that returns every chunk for
    # any query, so "the old text is not in the index" cannot be asked of it at all.
    ingestor.run(folder_source.id)
    (folder / "a_heat.md").write_text(HEAT_REVISED, encoding="utf-8")
    ingestor.run(folder_source.id)
    assert index.bm25("Celsius", limit=10, sources=[folder_source.id]) == []
    assert index.bm25("posted", limit=10, sources=[folder_source.id]) != []


def test_a_shortened_document_loses_its_removed_chunks(ingestor, index, folder_source, folder):
    # Without ``delete_document`` the merge-insert would update the surviving chunk rows and
    # leave the trailing ones, which no upsert can reach because their position is gone.
    ingestor.run(folder_source.id)
    before = len(chunks_for(index, folder_source.id, folder, "a_heat.md"))
    (folder / "a_heat.md").write_text("# Heat policy\n\nWork stops in the heat.\n", encoding="utf-8")
    ingestor.run(folder_source.id)
    assert 1 == len(chunks_for(index, folder_source.id, folder, "a_heat.md")) < before


def test_a_document_added_after_the_first_run_is_indexed(ingestor, index, folder_source, folder):
    ingestor.run(folder_source.id)
    (folder / "d_lighting.md").write_text(
        "# Lighting\n\nThe eastern haul road is surveyed each quarter.\n", encoding="utf-8"
    )
    assert ingestor.run(folder_source.id).documents == 1
    assert chunks_for(index, folder_source.id, folder, "d_lighting.md") != []


# ---- the two write orders ---------------------------------------------------------------


def test_a_document_is_deleted_from_the_index_before_its_chunks_are_written(
    ingestor, index, folder_source, folder, monkeypatch
):
    calls: list[tuple[str, str]] = []
    spy_on(monkeypatch, index, calls)
    ingestor.run(folder_source.id)
    expected = [
        (method, document_id(folder_source.id, uri))
        for uri in uris_of(folder)
        for method in ("delete_document", "upsert_chunks")
    ]
    # Mutation this catches: upserting before deleting, which deletes the rows just written.
    assert calls == expected


def test_the_content_hash_is_recorded_only_after_the_chunks_are_written(
    ingestor, registry, index, folder_source, folder, monkeypatch
):
    # Mutation this catches: recording the hash before the upsert. The run below fails after
    # the hash is written, and the document is then marked indexed for ever without ever
    # having been indexed -- silent, permanent loss of one document.
    def boom(chunks):
        raise RuntimeError("index unavailable")

    monkeypatch.setattr(index, "upsert_chunks", boom)
    with pytest.raises(RuntimeError):
        ingestor.run(folder_source.id)
    assert [registry.indexed_hash(folder_source.id, uri) for uri in uris_of(folder)] == [
        None,
        None,
        None,
    ]


def test_a_document_whose_indexing_failed_is_indexed_on_the_next_run(
    ingestor, index, folder_source, folder, monkeypatch
):
    real = index.upsert_chunks
    monkeypatch.setattr(
        index, "upsert_chunks", lambda chunks: (_ for _ in ()).throw(RuntimeError("full"))
    )
    with pytest.raises(RuntimeError):
        ingestor.run(folder_source.id)
    monkeypatch.setattr(index, "upsert_chunks", real)
    assert ingestor.run(folder_source.id).documents == 3
    assert chunks_for(index, folder_source.id, folder, "a_heat.md") != []


# ---- failures that are not a document's fault -------------------------------------------


def test_a_connector_config_failure_propagates_as_itself(ingestor, broken_source):
    with pytest.raises(ConnectorConfigError):
        ingestor.run(broken_source.id)


def test_a_connector_failure_records_the_reason(ingestor, registry, broken_source):
    with pytest.raises(ConnectorConfigError):
        ingestor.run(broken_source.id)
    assert "no-such-folder" in registry.get(broken_source.id).last_error


def test_an_unknown_source_type_fails_the_source_rather_than_the_process(ingestor, registry):
    unknown = registry.add(name="odd", type="telepathy", config={})
    with pytest.raises(KeyError):
        ingestor.run(unknown.id)
    assert registry.get(unknown.id).status == "error"


def test_an_index_failure_propagates_and_marks_the_source_error(
    ingestor, registry, index, folder_source, monkeypatch
):
    monkeypatch.setattr(
        index, "upsert_chunks", lambda chunks: (_ for _ in ()).throw(RuntimeError("disk full"))
    )
    with pytest.raises(RuntimeError):
        ingestor.run(folder_source.id)
    stored = registry.get(folder_source.id)
    assert stored.status == "error" and "disk full" in stored.last_error


def test_a_failed_run_does_not_leave_the_source_indexing(ingestor, registry, broken_source):
    with pytest.raises(Exception):  # noqa: B017,PT011 -- the type is asserted above
        ingestor.run(broken_source.id)
    assert registry.get(broken_source.id).status != "indexing"


def test_a_successful_run_clears_an_earlier_error(ingestor, registry, folder_source):
    registry.set_status(folder_source.id, "error", error="a previous failure")
    ingestor.run(folder_source.id)
    assert registry.get(folder_source.id).last_error is None


def test_running_an_unknown_source_raises_before_touching_the_index(ingestor, index):
    with pytest.raises(KeyError):
        ingestor.run("not-a-source-id")
    assert index.count() == 0


# ---- the search index is refreshed once per run, not once per document ------------------


def _count_optimize(monkeypatch):
    """Every ``optimize()`` call made from here on, as a list that grows."""
    from lancedb.table import LanceTable

    calls: list[int] = []
    real = LanceTable.optimize
    monkeypatch.setattr(
        LanceTable, "optimize", lambda self, *a, **k: calls.append(1) or real(self, *a, **k)
    )
    return calls


def test_a_run_refreshes_the_search_index_once_however_many_documents_it_wrote(
    ingestor, index, folder_source, monkeypatch
):
    """Mutation this catches: moving the refresh back inside ``upsert_chunks``, which is what
    made ingest super-linear -- ``optimize()`` was 94.2% of wall time at 800 documents, and
    its per-call cost climbs *within* a run as the table grows (444 ms to 2,787 ms across
    one 800-document run). Measured end to end: 800 documents, 1,384.2 s before, 116.4 s
    after. The invariant is a call count rather than a duration, so it cannot flake on
    slower hardware and it fails for the actual reason.
    """
    calls = _count_optimize(monkeypatch)
    result = ingestor.run(folder_source.id)
    assert result.documents == 3
    assert len(calls) <= 1
    assert all(info.num_unindexed_rows == 0 for info in index._table.list_indices())


def test_a_run_that_wrote_nothing_does_not_optimize_at_all(
    ingestor, index, folder_source, monkeypatch
):
    ingestor.run(folder_source.id)
    calls = _count_optimize(monkeypatch)
    assert ingestor.run(folder_source.id).documents == 0
    assert calls == []


def test_every_document_of_a_run_is_searchable_by_keyword_when_the_run_ends(
    ingestor, index, folder_source, folder
):
    """What the deferred refresh has to keep true: a term that appears in only one document
    of the run finds that document, whichever position in the walk it was written at."""
    ingestor.run(folder_source.id)
    for term, name in (("Celsius", "a_heat.md"), ("scaffold", "b_scaffolding.md"), ("canteen", "c_meals.md")):
        hits = index.bm25(term, limit=10, sources=[folder_source.id])
        assert name in {c.uri.rsplit("/", 1)[-1] for c, _ in hits}, term


# ---- what the registry is left saying ---------------------------------------------------


def test_counts_are_recorded_on_the_source(ingestor, registry, index, folder_source):
    ingestor.run(folder_source.id)
    stored = registry.get(folder_source.id)
    assert stored.doc_count == 3
    assert stored.chunk_count == index.count(folder_source.id) > 3


def test_counts_describe_the_index_not_the_run(ingestor, registry, index, folder_source):
    # Mutation this catches: recording the run's own deltas, which a second run resets to
    # zero -- a source that is fully indexed would then report holding nothing.
    ingestor.run(folder_source.id)
    ingestor.run(folder_source.id)
    stored = registry.get(folder_source.id)
    assert stored.doc_count == 3 and stored.chunk_count == index.count(folder_source.id)


def test_a_failed_document_is_not_counted_on_the_source(
    ingestor, registry, folder_source_with_corrupt_pdf
):
    ingestor.run(folder_source_with_corrupt_pdf.id)
    assert registry.get(folder_source_with_corrupt_pdf.id).doc_count == 2


def test_the_source_is_marked_refreshed(ingestor, registry, folder_source):
    ingestor.run(folder_source.id)
    assert registry.get(folder_source.id).last_refresh_at is not None


def test_an_empty_source_ends_ready_with_nothing_indexed(ingestor, registry, index, empty_source):
    # Review Focus 5's first half: an empty source is a well-formed empty result, not a
    # traceback, and not a source stuck in "indexing".
    assert ingestor.run(empty_source.id) == IngestResult(documents=0, chunks=0, skipped=[])
    stored = registry.get(empty_source.id)
    assert stored.status == "ready" and (stored.doc_count, stored.chunk_count) == (0, 0)
    assert stored.last_refresh_at is not None
    assert index.count() == 0


# ---- progress reporting -----------------------------------------------------------------


def test_progress_is_reported_once_per_discovered_document(ingestor, folder_source):
    seen: list[IngestProgress] = []
    ingestor.run(folder_source.id, progress=seen.append)
    assert [p.done for p in seen] == [1, 2, 3]


def test_progress_counts_a_document_that_could_not_be_extracted(
    ingestor, folder_source_with_corrupt_pdf
):
    seen: list[IngestProgress] = []
    ingestor.run(folder_source_with_corrupt_pdf.id, progress=seen.append)
    assert [p.done for p in seen] == [1, 2, 3]


def test_progress_counts_a_document_that_was_already_indexed(ingestor, folder_source):
    ingestor.run(folder_source.id)
    seen: list[IngestProgress] = []
    ingestor.run(folder_source.id, progress=seen.append)
    assert [p.done for p in seen] == [1, 2, 3]


def test_a_run_without_a_progress_callback_still_works(ingestor, folder_source):
    assert ingestor.run(folder_source.id).documents == 3


def test_total_is_unknown_for_a_connector_that_streams(ingestor, folder_source):
    # The folder connector yields documents lazily, so there is no count to report. Reporting
    # a made-up total would be worse than reporting none.
    seen: list[IngestProgress] = []
    ingestor.run(folder_source.id, progress=seen.append)
    assert [p.total for p in seen] == [None, None, None]


def test_total_is_reported_when_the_connector_knows_it(ingestor, registry):
    docs = [
        RawDoc(
            uri=f"memo:///{n}",
            title=f"memo {n}",
            payload=body,
            content_type="text/markdown",
            content_hash=hashlib.sha256(body).hexdigest(),
        )
        for n, body in enumerate((HEAT.encode(), MEALS.encode()), start=1)
    ]

    class SizedConnector:
        type_name = "sized-test-connector"

        def validate(self, config):
            return None

        def discover(self, config):
            return list(docs)

    register_connector(SizedConnector)
    source = registry.add(name="sized", type=SizedConnector.type_name, config={})
    seen: list[IngestProgress] = []
    ingestor.run(source.id, progress=seen.append)
    assert [(p.done, p.total) for p in seen] == [(1, 2), (2, 2)]


# ---- document_id ------------------------------------------------------------------------


def test_document_id_is_stable_for_the_same_source_and_uri():
    assert document_id("s1", "file:///a.md") == document_id("s1", "file:///a.md")


def test_document_id_differs_per_uri():
    assert document_id("s1", "file:///a.md") != document_id("s1", "file:///b.md")


def test_document_id_differs_per_source():
    # Mutation this catches: hashing the uri alone. Two sources over the same folder would
    # share a doc_id, and re-indexing one would delete the other's chunks.
    assert document_id("s1", "file:///a.md") != document_id("s2", "file:///a.md")
