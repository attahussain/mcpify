"""Tests for the SQLite source registry.

The registry is mcpify's own state, not a source: it is the one thing in the product that is
written rather than read. Two properties therefore get more attention than the round-trips:
opening an existing registry must change nothing, and a second process opening it while an
ingest writes must see a consistent picture -- Task 12's server serves from this file while an
ingest may be updating it.

Source ids are generated UUIDs, so no test asserts one literally; a test that needs an id
takes it from the ``Source`` that ``add`` returned.
"""

import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

from mcpify.config import Settings
from mcpify.registry import Registry

SRC = str(Path(__file__).resolve().parents[1] / "src")


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "state" / "mcpify.db"


@pytest.fixture
def registry(db_path):
    return Registry(db_path)


@pytest.fixture
def source(registry):
    return registry.add(name="docs", type="folder", config={"path": "/data/docs"})


# ---- the five tests from the task brief ----


def test_add_then_get_round_trips(registry):
    s = registry.add(name="docs", type="folder", config={"path": "/data"})
    assert registry.get(s.id).config["path"] == "/data"


def test_new_source_starts_with_status_new(registry):
    assert registry.add(name="d", type="folder", config={}).status == "new"


def test_set_status_error_records_message(registry, source):
    registry.set_status(source.id, "error", error="boom")
    assert registry.get(source.id).last_error == "boom"


def test_mark_refreshed_sets_timestamp(registry, source):
    registry.mark_refreshed(source.id)
    assert registry.get(source.id).last_refresh_at is not None


def test_registry_persists_across_instances(tmp_path):
    s = Registry(tmp_path / "db.sqlite").add(name="d", type="folder", config={})
    assert Registry(tmp_path / "db.sqlite").get(s.id) is not None


# ---- round-tripping every field ----


def test_add_returns_the_stored_record(registry):
    added = registry.add(name="handbook", type="folder", config={"path": "/data", "depth": 2})
    assert registry.get(added.id) == added


def test_nested_config_survives_the_json_round_trip(registry):
    config = {"path": "/data", "include": ["*.md", "*.pdf"], "limits": {"max_mb": 20}}
    s = registry.add(name="docs", type="folder", config=config)
    assert registry.get(s.id).config == config


def test_a_new_source_has_zero_counts_and_no_error_or_refresh(registry, source):
    stored = registry.get(source.id)
    assert (stored.doc_count, stored.chunk_count) == (0, 0)
    assert stored.last_error is None and stored.last_refresh_at is None


def test_ids_are_distinct_per_source(registry):
    ids = {registry.add(name="d", type="folder", config={}).id for _ in range(5)}
    assert len(ids) == 5


def test_get_unknown_id_returns_none(registry, source):
    assert registry.get("not-an-id") is None


# ---- status, counts, refresh ----


@pytest.mark.parametrize("status", ["new", "indexing", "ready", "error"])
def test_every_declared_status_round_trips(registry, source, status):
    registry.set_status(source.id, status)
    assert registry.get(source.id).status == status


def test_set_status_rejects_a_status_outside_the_model(registry, source):
    with pytest.raises(ValueError):
        registry.set_status(source.id, "finished")
    assert registry.get(source.id).status == "new"


def test_leaving_the_error_state_clears_the_message(registry, source):
    registry.set_status(source.id, "error", error="boom")
    registry.set_status(source.id, "ready")
    assert registry.get(source.id).last_error is None


def test_set_counts_records_both_counts(registry, source):
    registry.set_counts(source.id, 12, 340)
    stored = registry.get(source.id)
    assert (stored.doc_count, stored.chunk_count) == (12, 340)


def test_mark_refreshed_records_an_aware_utc_timestamp(registry, source):
    before = datetime.now(timezone.utc)
    registry.mark_refreshed(source.id)
    stamp = registry.get(source.id).last_refresh_at
    # Aware, not naive: a naive stamp read back in another timezone is off by hours and the
    # comparison below would be a TypeError.
    assert stamp.tzinfo is not None
    assert before <= stamp <= datetime.now(timezone.utc)


@pytest.mark.parametrize(
    "call",
    [
        lambda r: r.set_status("missing", "ready"),
        lambda r: r.set_counts("missing", 1, 1),
        lambda r: r.mark_refreshed("missing"),
    ],
)
def test_updating_an_unknown_source_raises_rather_than_doing_nothing(registry, source, call):
    # Silence here would turn a mistaken id in Task 11's ingest into a source that never
    # leaves "indexing", with nothing anywhere to say why.
    with pytest.raises(KeyError):
        call(registry)


# ---- list and remove ----


def test_list_returns_every_source_in_a_stable_order(registry):
    for name in ("handbook", "archive", "policies"):
        registry.add(name=name, type="folder", config={})
    assert [s.name for s in registry.list()] == ["archive", "handbook", "policies"]
    assert [s.name for s in registry.list()] == ["archive", "handbook", "policies"]


def test_list_is_empty_on_a_fresh_registry(registry):
    assert registry.list() == []


def test_remove_deletes_only_the_named_source(registry):
    kept = registry.add(name="kept", type="folder", config={})
    doomed = registry.add(name="doomed", type="folder", config={})
    registry.remove(doomed.id)
    assert registry.get(doomed.id) is None
    assert [s.id for s in registry.list()] == [kept.id]


def test_remove_of_an_unknown_source_is_a_no_op(registry, source):
    registry.remove("never-existed")
    assert registry.get(source.id) is not None


# ---- opening an existing registry ----


def test_opening_an_existing_registry_preserves_its_rows(db_path):
    first = Registry(db_path)
    s = first.add(name="docs", type="folder", config={"path": "/data"})
    reopened = Registry(db_path)
    # Mutation this catches: a schema step that drops or recreates the table on open.
    assert [r.id for r in reopened.list()] == [s.id]
    assert reopened.get(s.id).config == {"path": "/data"}


def test_opening_the_same_registry_repeatedly_neither_fails_nor_duplicates(db_path):
    source = Registry(db_path).add(name="docs", type="folder", config={})
    for _ in range(3):
        Registry(db_path)
    assert [s.id for s in Registry(db_path).list()] == [source.id]


def test_a_missing_parent_directory_is_created(tmp_path):
    assert Registry(tmp_path / "a" / "b" / "mcpify.db").list() == []


def test_from_settings_uses_the_configured_db_path(tmp_path, model_dir):
    settings = Settings(data_dir=tmp_path / "data", embedding_model_path=model_dir)
    added = Registry.from_settings(settings).add(name="d", type="folder", config={})
    assert settings.db_path.is_file()
    assert Registry(settings.db_path).get(added.id) is not None


# ---- two openers at once ----


def test_a_second_instance_sees_what_the_first_wrote(db_path):
    reader = Registry(db_path)
    writer = Registry(db_path)
    added = writer.add(name="docs", type="folder", config={})
    writer.set_counts(added.id, 3, 9)
    # The reader was opened first and must not be serving a cached snapshot: Task 12's server
    # is long-lived and an ingest writes underneath it.
    assert reader.get(added.id).doc_count == 3


def test_the_registry_is_in_wal_mode_so_a_reader_does_not_block_the_writer(db_path):
    Registry(db_path)
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


def test_a_second_process_can_write_while_this_one_holds_the_registry_open(db_path):
    reader = Registry(db_path)
    mine = reader.add(name="mine", type="folder", config={})
    code = (
        f"import sys; sys.path.insert(0, {SRC!r})\n"
        "from mcpify.registry import Registry\n"
        f"Registry({str(db_path)!r}).add(name='theirs', type='folder', config={{}})\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, timeout=60)
    assert sorted(s.name for s in reader.list()) == ["mine", "theirs"]
    assert reader.get(mine.id) is not None


# ---- indexed documents (the content hashes an incremental refresh compares against) ----
#
# Added for Task 11: the ingest pipeline needs a per-document record of what it last indexed,
# and the chunk record's fields are fixed by the plan, so the hash cannot live in the index.


def test_recording_a_document_then_reading_its_hash_round_trips(registry, source):
    registry.record_indexed(source.id, "file:///data/docs/heat.md", "abc123")
    assert registry.indexed_hash(source.id, "file:///data/docs/heat.md") == "abc123"


def test_the_hash_of_a_document_that_was_never_indexed_is_none(registry, source):
    assert registry.indexed_hash(source.id, "file:///data/docs/heat.md") is None


def test_recording_the_same_document_again_replaces_its_hash(registry, source):
    registry.record_indexed(source.id, "file:///a.md", "before")
    registry.record_indexed(source.id, "file:///a.md", "after")
    # Mutation this catches: a plain INSERT, which either fails on the second call or leaves
    # two rows -- and then a refresh compares against whichever row it happens to read.
    assert registry.indexed_hash(source.id, "file:///a.md") == "after"
    assert registry.document_count(source.id) == 1


def test_document_hashes_are_scoped_to_their_source(registry):
    first = registry.add(name="one", type="folder", config={})
    second = registry.add(name="two", type="folder", config={})
    registry.record_indexed(first.id, "file:///a.md", "hash-one")
    registry.record_indexed(second.id, "file:///a.md", "hash-two")
    assert registry.indexed_hash(first.id, "file:///a.md") == "hash-one"
    assert registry.indexed_hash(second.id, "file:///a.md") == "hash-two"


def test_document_count_counts_only_the_named_source(registry):
    first = registry.add(name="one", type="folder", config={})
    second = registry.add(name="two", type="folder", config={})
    for uri in ("file:///a.md", "file:///b.md", "file:///c.md"):
        registry.record_indexed(first.id, uri, "h")
    registry.record_indexed(second.id, "file:///a.md", "h")
    assert (registry.document_count(first.id), registry.document_count(second.id)) == (3, 1)


def test_document_count_is_zero_for_a_source_with_nothing_indexed(registry, source):
    assert registry.document_count(source.id) == 0


def test_removing_a_source_forgets_which_of_its_documents_were_indexed(registry):
    kept = registry.add(name="kept", type="folder", config={})
    doomed = registry.add(name="doomed", type="folder", config={})
    registry.record_indexed(kept.id, "file:///a.md", "h")
    registry.record_indexed(doomed.id, "file:///a.md", "h")
    registry.remove(doomed.id)
    # Mutation this catches: deleting only the sources row. Re-adding the same folder would
    # then skip every document as already indexed while the index held none of them.
    assert registry.document_count(doomed.id) == 0
    assert registry.indexed_hash(kept.id, "file:///a.md") == "h"


def test_recorded_documents_survive_reopening_the_registry(db_path):
    first = Registry(db_path)
    s = first.add(name="docs", type="folder", config={})
    first.record_indexed(s.id, "file:///a.md", "h")
    assert Registry(db_path).indexed_hash(s.id, "file:///a.md") == "h"


# ---- ruling 19: the pipeline version stored beside the content hash --------------------
#
# A content hash says the file has not changed. It does not say the index holds the document
# as the current pipeline would write it, which is the question a refresh has to answer: the
# first refresh after an upgrade used to report "indexed 0 documents" and leave every defect
# the upgrade fixed live in the index. See ``mcpify.ingest.PIPELINE_VERSION``.


def test_a_recorded_document_round_trips_its_pipeline_version(registry, source):
    registry.record_indexed(source.id, "file:///a.md", "abc123", "7")
    assert registry.indexed_revision(source.id, "file:///a.md") == ("abc123", "7")


def test_the_revision_of_a_document_that_was_never_indexed_is_none(registry, source):
    assert registry.indexed_revision(source.id, "file:///a.md") is None


def test_a_document_recorded_without_a_version_reads_as_no_pipeline_in_particular(
    registry, source
):
    # The default is what a caller that does not care about the upgrade path gets, and what
    # a row written before the column existed reads as. It must match no real version.
    registry.record_indexed(source.id, "file:///a.md", "abc123")
    assert registry.indexed_revision(source.id, "file:///a.md") == ("abc123", "")


def test_re_recording_a_document_replaces_its_pipeline_version(registry, source):
    # Mutation this catches: leaving pipeline_version out of the ON CONFLICT update, which
    # pins every re-indexed document at the version it was first written by -- so the bump
    # re-chunks the corpus once and then every later bump is a no-op again.
    registry.record_indexed(source.id, "file:///a.md", "h", "1")
    registry.record_indexed(source.id, "file:///a.md", "h", "2")
    assert registry.indexed_revision(source.id, "file:///a.md") == ("h", "2")


def test_opening_a_registry_whose_documents_table_predates_the_version_column(tmp_path):
    """The migration that matters, because an existing registry is the normal case.

    The rows must survive: dropping the table instead would throw away the record of what is
    indexed and make the next refresh re-index a whole corpus to recover a column it could
    have added. The recovered version is the empty string, so each of those documents is
    re-indexed exactly once by the first refresh after the upgrade.
    """
    db_path = tmp_path / "old.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "CREATE TABLE documents (source_id TEXT NOT NULL, uri TEXT NOT NULL,"
            " content_hash TEXT NOT NULL, indexed_at TEXT NOT NULL,"
            " PRIMARY KEY (source_id, uri))"
        )
        conn.execute(
            "INSERT INTO documents VALUES ('s1', 'file:///a.md', 'kept', '2026-01-01T00:00:00')"
        )
    reopened = Registry(db_path)
    assert reopened.indexed_revision("s1", "file:///a.md") == ("kept", "")
    # And the migrated table is writable, not just readable.
    reopened.record_indexed("s1", "file:///a.md", "kept", "2")
    assert reopened.indexed_revision("s1", "file:///a.md") == ("kept", "2")


def test_opening_a_registry_written_before_the_documents_table_existed(tmp_path):
    """A registry file created by an earlier build has no ``documents`` table.

    Opening it must add the table and keep the rows, not fail and not start over: the schema
    is created with ``IF NOT EXISTS`` on every open and there is no migration step.
    """
    db_path = tmp_path / "old.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "CREATE TABLE sources (id TEXT PRIMARY KEY, name TEXT NOT NULL, type TEXT NOT NULL,"
            " config TEXT NOT NULL, status TEXT NOT NULL, last_refresh_at TEXT, last_error TEXT,"
            " doc_count INTEGER NOT NULL DEFAULT 0, chunk_count INTEGER NOT NULL DEFAULT 0)"
        )
        conn.execute(
            "INSERT INTO sources VALUES ('s1', 'legacy', 'folder', '{}', 'ready', NULL, NULL, 0, 0)"
        )
    reopened = Registry(db_path)
    assert [s.name for s in reopened.list()] == ["legacy"]
    assert reopened.indexed_hash("s1", "file:///a.md") is None


# ---- a run that was killed mid-index -----------------------------------------------------


def test_reset_stale_indexing_moves_a_wedged_source_to_error_with_a_reason(registry):
    """Nothing else ever clears ``indexing``: a killed process, a power loss or the
    deliberately pass-through KeyboardInterrupt leaves the row there for ever, and the
    serving process's ``index_incomplete`` is global, so one such row makes a client caveat
    every answer about every source until somebody completes a full refresh.
    """
    wedged = registry.add(name="killed", type="folder", config={})
    registry.set_status(wedged.id, "indexing")

    assert registry.reset_stale_indexing() == [wedged.id]

    stored = registry.get(wedged.id)
    assert stored.status == "error"
    assert "interrupted" in stored.last_error
    assert "refresh" in stored.last_error  # it says what to do, not just what happened


def test_reset_stale_indexing_leaves_every_other_status_alone(registry):
    sources = {}
    for status in ("new", "ready", "error"):
        source = registry.add(name=status, type="folder", config={})
        registry.set_status(source.id, status, error="original reason" if status == "error" else None)
        sources[status] = source

    assert registry.reset_stale_indexing() == []

    assert registry.get(sources["new"].id).status == "new"
    assert registry.get(sources["ready"].id).status == "ready"
    assert registry.get(sources["error"].id).last_error == "original reason"


def test_reset_stale_indexing_reports_every_wedged_source(registry):
    wedged = []
    for name in ("a", "b", "c"):
        source = registry.add(name=name, type="folder", config={})
        registry.set_status(source.id, "indexing")
        wedged.append(source.id)
    fine = registry.add(name="d", type="folder", config={})
    registry.set_status(fine.id, "ready")

    assert sorted(registry.reset_stale_indexing()) == sorted(wedged)
    assert registry.reset_stale_indexing() == []  # nothing left to reset
    assert registry.get(fine.id).status == "ready"


def test_a_successful_refresh_clears_an_interrupted_reason(registry):
    source = registry.add(name="killed", type="folder", config={})
    registry.set_status(source.id, "indexing")
    registry.reset_stale_indexing()
    registry.set_status(source.id, "ready")
    assert registry.get(source.id).last_error is None


def test_the_data_dir_is_where_the_registry_lives(tmp_path):
    registry = Registry(tmp_path / "state" / "mcpify.db")
    assert registry.data_dir == tmp_path / "state"
