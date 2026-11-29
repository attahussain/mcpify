"""Ruling 16: a refresh removes the chunks of documents the source no longer offers.

A document deleted from a folder used to keep its chunks for ever. Nothing enumerates the
index, so a refresh could not tell "this document is gone" from "this document was not
discovered", and the only cure was to remove and re-add the source. For the policy documents
this product is aimed at, serving a passage out of a deleted file is handing back content the
organisation believes it has removed -- a governance failure rather than a missing nicety --
and wave 1 raised the stakes by making stale chunks visible to a *running* server
immediately, not only after a restart.

The pass is conservative in exactly one direction, and that is the half these tests spend
most of their assertions on. Deleting the wrong chunks is worse than keeping the wrong
chunks: a folder that could not be fully walked makes every document in it look deleted, so
the connector has to state that the walk finished before anything is removed, and a connector
that says nothing gets no reconcile at all. ``test_a_partial_walk_removes_nothing`` and
``test_a_connector_that_says_nothing_gets_no_reconcile`` are the tests that matter most here.

bugs-F4 falls out of the same pass: a rename is a deletion and an addition, including a
case-only rename, which on Windows is the trap -- the file is the same file and the uri is a
different string.

All fixture documents are fictional.
"""

import pytest

from mcpify.config import Settings
from mcpify.index import DocumentIndex
from mcpify.ingest import Ingestor, document_id
from mcpify.models import RawDoc
from mcpify.registry import Registry

HEAT = "# Heat policy\n\nWork at the Northgate depot stops above thirty-eight degrees.\n"
SCAFFOLD = "# Scaffolding\n\nEvery tower is inspected before the first shift of the day.\n"
LADDERS = "# Ladders\n\nA ladder is tied at the stile and footed by a second person.\n"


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


@pytest.fixture
def folder(tmp_path):
    root = tmp_path / "handbook"
    root.mkdir()
    (root / "heat.md").write_text(HEAT, encoding="utf-8")
    (root / "scaffolding.md").write_text(SCAFFOLD, encoding="utf-8")
    (root / "ladders.md").write_text(LADDERS, encoding="utf-8")
    return root


@pytest.fixture
def source(registry, folder):
    return registry.add(name="handbook", type="folder", config={"path": str(folder)})


def _uri(path) -> str:
    return path.resolve().as_uri()


def _chunks_for(index, source_id, path) -> int:
    return len(index.get_document_chunks(document_id(source_id, _uri(path))))


# ---- the deletion is reconciled ---------------------------------------------------------


def test_a_deleted_document_loses_its_chunks(ingestor, index, source, folder):
    first = ingestor.run(source.id)
    assert first.documents == 3
    assert _chunks_for(index, source.id, folder / "scaffolding.md") > 0
    before = index.count(source.id)

    (folder / "scaffolding.md").unlink()
    second = ingestor.run(source.id)

    assert second.removed == 1
    assert _chunks_for(index, source.id, folder / "scaffolding.md") == 0
    assert index.count(source.id) < before
    # And the other two are untouched: a reconcile that deleted everything would also pass
    # the assertions above.
    assert _chunks_for(index, source.id, folder / "heat.md") > 0
    assert _chunks_for(index, source.id, folder / "ladders.md") > 0


def test_a_deleted_document_is_not_searchable_afterwards(ingestor, index, source, folder):
    """The reason the pass exists, stated as the user sees it.

    The chunk count going down is a proxy; this is the claim. The search is run before the
    deletion too, so a query that never matched anything cannot pass this test.
    """
    from mcpify.retriever import Retriever

    ingestor.run(source.id)
    found = Retriever(index).search("scaffold tower inspected before the first shift")
    assert any("scaffolding.md" in hit.uri for hit in found)

    (folder / "scaffolding.md").unlink()
    ingestor.run(source.id)

    after = Retriever(index).search("scaffold tower inspected before the first shift")
    assert not any("scaffolding.md" in hit.uri for hit in after)


def test_the_registry_forgets_the_deleted_document(ingestor, registry, source, folder):
    """Otherwise a file restored under the same name is skipped as already indexed."""
    ingestor.run(source.id)
    assert registry.indexed_revision(source.id, _uri(folder / "heat.md")) is not None

    (folder / "heat.md").unlink()
    ingestor.run(source.id)
    assert registry.indexed_revision(source.id, _uri(folder / "heat.md")) is None


def test_a_restored_document_is_indexed_again(ingestor, index, source, folder):
    ingestor.run(source.id)
    (folder / "heat.md").unlink()
    ingestor.run(source.id)

    (folder / "heat.md").write_text(HEAT, encoding="utf-8")
    third = ingestor.run(source.id)
    assert third.documents == 1
    assert _chunks_for(index, source.id, folder / "heat.md") > 0


def test_the_counts_follow_the_deletion(ingestor, registry, index, source, folder):
    ingestor.run(source.id)
    (folder / "scaffolding.md").unlink()
    ingestor.run(source.id)
    refreshed = registry.get(source.id)
    assert refreshed.doc_count == 2
    assert refreshed.chunk_count == index.count(source.id)


def test_an_unchanged_folder_removes_nothing(ingestor, source):
    """The pass must be a no-op on the ordinary case, which is every refresh but the rare one."""
    ingestor.run(source.id)
    second = ingestor.run(source.id)
    assert second.removed == 0
    assert second.documents == 0


def test_emptying_the_folder_removes_every_document(ingestor, index, source, folder):
    ingestor.run(source.id)
    for path in folder.iterdir():
        path.unlink()
    result = ingestor.run(source.id)
    assert result.removed == 3
    assert index.count(source.id) == 0


def test_another_sources_documents_are_not_reconciled_away(
    ingestor, registry, index, folder, tmp_path
):
    """The pass is scoped to one source, and two sources may read the same folder.

    A reconcile keyed on uri rather than on ``(source, uri)`` would delete the other
    source's copy of every document, which is exactly the bug ``document_id``'s source
    namespacing exists to prevent.
    """
    first = registry.add(name="a", type="folder", config={"path": str(folder)})
    other_folder = tmp_path / "other"
    other_folder.mkdir()
    (other_folder / "heat.md").write_text(HEAT, encoding="utf-8")
    second = registry.add(name="b", type="folder", config={"path": str(other_folder)})
    ingestor.run(first.id)
    ingestor.run(second.id)
    assert index.count(second.id) > 0

    for path in folder.iterdir():
        path.unlink()
    ingestor.run(first.id)

    assert index.count(first.id) == 0
    assert index.count(second.id) > 0
    assert registry.document_uris(second.id) == [_uri(other_folder / "heat.md")]


# ---- the conservative half: what must NOT be removed ------------------------------------


class _Connector:
    """A connector that yields what it is told and says what it is told to say."""

    type_name = "stub"

    def __init__(self, docs, *, skipped=(), complete=True, declare=True) -> None:
        self._docs = docs
        self._complete = complete
        self._declare = declare
        self.skipped = list(skipped)
        if declare:
            self.discovery_complete = False

    def validate(self, config):
        return None

    def discover(self, config):
        def walk():
            yield from self._docs
            if self._declare:
                self.discovery_complete = self._complete

        return walk()


def _raw(name: str, body: str) -> RawDoc:
    import hashlib

    payload = body.encode()
    return RawDoc(
        uri=f"file:///stub/{name}",
        title=name,
        payload=payload,
        content_type="text/markdown",
        content_hash=hashlib.sha256(payload).hexdigest(),
    )


@pytest.fixture
def stub_source(registry, monkeypatch):
    """A source backed by a connector a test controls, registered under its own type."""
    holder: dict[str, object] = {}

    def install(connector):
        holder["connector"] = connector
        monkeypatch.setattr(
            "mcpify.ingest.get_connector", lambda type_name: holder["connector"]
        )
        return registry.add(name="stub", type="stub", config={})

    return install


def test_a_partial_walk_removes_nothing(ingestor, index, registry, stub_source):
    """The failure that would be worse than the one being fixed.

    A directory that could not be listed makes everything under it look undiscovered.
    Acting on that would delete the chunks of documents that are still sitting there, and a
    *running* server would then answer out of a corpus with holes in it and say nothing about
    them. A later refresh does re-index what it can reach, so the damage is not permanent --
    but it is silent, and it is inflicted on exactly the documents the walk could not see,
    which are the ones nobody is watching. The rule is therefore: conclude nothing about what
    is missing from a walk that did not finish.
    """
    both = [_raw("heat", HEAT), _raw("scaffolding", SCAFFOLD)]
    source = stub_source(_Connector(both))
    ingestor.run(source.id)
    assert index.count(source.id) > 0
    before = index.count(source.id)

    # Second run: one document, and the walk admits it did not see the whole source.
    holder = _Connector([_raw("heat", HEAT)], complete=False)
    import mcpify.ingest as ingest_module

    original = ingest_module.get_connector
    try:
        ingest_module.get_connector = lambda type_name: holder
        result = ingestor.run(source.id)
    finally:
        ingest_module.get_connector = original

    assert result.removed == 0
    assert index.count(source.id) == before
    assert len(registry.document_uris(source.id)) == 2


def test_a_connector_that_says_nothing_gets_no_reconcile(ingestor, index, stub_source):
    """``discovery_complete`` absent is read as ``False``: no word, no deletion.

    A new connector author who has not thought about this must not get deletions by
    default. The default is the safe direction even though it means the feature is off.
    """
    both = [_raw("heat", HEAT), _raw("scaffolding", SCAFFOLD)]
    source = stub_source(_Connector(both, declare=False))
    ingestor.run(source.id)
    before = index.count(source.id)

    holder = _Connector([_raw("heat", HEAT)], declare=False)
    import mcpify.ingest as ingest_module

    original = ingest_module.get_connector
    try:
        ingest_module.get_connector = lambda type_name: holder
        result = ingestor.run(source.id)
    finally:
        ingest_module.get_connector = original

    assert result.removed == 0
    assert index.count(source.id) == before


def test_a_file_that_could_not_be_read_is_present_not_deleted(
    ingestor, index, source, folder, monkeypatch
):
    """An ACL denial is not a deletion, and the two are one bit apart in the index.

    This is why the skipped plumbing and the reconcile pass had to land together: without
    the connector reporting the uri it declined, an unreadable file is simply undiscovered,
    and the reconcile would delete a document that is still sitting in the folder.
    """
    from pathlib import Path

    ingestor.run(source.id)
    assert _chunks_for(index, source.id, folder / "heat.md") > 0
    real_open = Path.open

    def opener(self, *args, **kwargs):
        if self.name == "heat.md":
            raise PermissionError(13, "Permission denied")
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", opener)
    result = ingestor.run(source.id)

    assert result.removed == 0
    assert any(uri.endswith("heat.md") for uri, _reason in result.skipped)
    assert _chunks_for(index, source.id, folder / "heat.md") > 0


def test_a_document_that_cannot_be_extracted_is_present_not_deleted(
    ingestor, index, source, folder
):
    """Extraction failure is the other kind of "seen but not written"."""
    ingestor.run(source.id)
    before = index.count(source.id)
    (folder / "broken.docx").write_bytes(b"this is not a docx")
    result = ingestor.run(source.id)
    assert result.removed == 0
    assert any(uri.endswith("broken.docx") for uri, _reason in result.skipped)

    again = ingestor.run(source.id)
    assert again.removed == 0
    assert index.count(source.id) == before


def test_a_failing_run_removes_nothing(ingestor, index, registry, source, folder, monkeypatch):
    """The reconcile runs after the walk, so a walk that raises never reaches it."""
    ingestor.run(source.id)
    before = index.count(source.id)
    uris = registry.document_uris(source.id)

    from pathlib import Path

    real_iterdir = Path.iterdir

    def iterdir(self):
        real_iterdir(self)
        raise RuntimeError("the index broke mid-walk")

    monkeypatch.setattr(Path, "iterdir", iterdir)
    with pytest.raises(RuntimeError):
        ingestor.run(source.id)

    monkeypatch.setattr(Path, "iterdir", real_iterdir)
    assert index.count(source.id) == before
    assert registry.document_uris(source.id) == uris


# ---- bugs-F4: renames, including case-only ----------------------------------------------


def test_a_renamed_document_is_not_served_under_both_names(ingestor, index, source, folder):
    ingestor.run(source.id)
    (folder / "heat.md").rename(folder / "heat-policy.md")
    result = ingestor.run(source.id)

    assert result.documents == 1
    assert result.removed == 1
    assert _chunks_for(index, source.id, folder / "heat.md") == 0
    assert _chunks_for(index, source.id, folder / "heat-policy.md") > 0
    # The content exists once, not twice. Counted on the body, because the two uris differ
    # and a count of documents would not notice the duplicate.
    assert index.count(source.id) == 3


def test_a_case_only_rename_is_handled(ingestor, index, source, folder):
    """On Windows this is the trap: the same file, a different uri string.

    A case-insensitive filesystem happily renames ``heat.md`` to ``HEAT.md`` in place. The
    walk then reports the new name, ``document_id`` hashes a different uri, and without the
    reconcile pass the index holds the document twice under two names -- so a search returns
    the same passage twice and ``limit 10`` yields five distinct passages.
    """
    ingestor.run(source.id)
    before = index.count(source.id)
    (folder / "heat.md").rename(folder / "HEAT.md")

    result = ingestor.run(source.id)

    assert index.count(source.id) == before, "the document must not be in the index twice"
    assert result.removed == 1
    assert _chunks_for(index, source.id, folder / "HEAT.md") > 0


def test_a_case_only_rename_leaves_one_registry_row(ingestor, registry, source, folder):
    ingestor.run(source.id)
    (folder / "heat.md").rename(folder / "HEAT.md")
    ingestor.run(source.id)
    heat_rows = [u for u in registry.document_uris(source.id) if u.lower().endswith("heat.md")]
    assert len(heat_rows) == 1
    assert heat_rows[0].endswith("HEAT.md")


def test_a_move_into_a_subfolder_is_handled(ingestor, index, source, folder):
    ingestor.run(source.id)
    before = index.count(source.id)
    sub = folder / "site-rules"
    sub.mkdir()
    (folder / "ladders.md").rename(sub / "ladders.md")

    result = ingestor.run(source.id)
    assert result.removed == 1
    assert result.documents == 1
    assert index.count(source.id) == before
    assert _chunks_for(index, source.id, sub / "ladders.md") > 0
