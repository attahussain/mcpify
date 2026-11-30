import pytest

from mcpify.config import Settings
from mcpify.index import _FIELDS, DocumentIndex
from mcpify.models import Chunk


def make_chunk(doc_id, position, text, *, source_id="s1", title="Site Report", section="Notes"):
    return Chunk.make(
        doc_id=doc_id,
        source_id=source_id,
        title=title,
        section=section,
        text=text,
        uri=f"file:///reports/{doc_id}.md",
        position=position,
    )


def raw_table(index):
    """The one place tests reach into LanceDB internals; a LanceDB upgrade breaks only this."""
    return index._table


def fts_indices(index):
    return [i for i in raw_table(index).list_indices() if i.index_type == "FTS"]


def table_version(index):
    return raw_table(index).version


def lookup_plan(index, column, value):
    """LanceDB's own query plan for a lookup on ``column``.

    The one assertion that can tell "used an index" from "scanned the table" without timing
    anything: the plan names a ``ScalarIndexQuery`` or it names a filter LanceRead applies
    to every fragment.
    """
    from lancedb.expr import col, lit

    return (
        raw_table(index).search().where(col(column) == lit(value)).select(["chunk_id"])
    ).explain_plan(True)


@pytest.fixture
def settings(tmp_path, model_dir):
    return Settings(data_dir=tmp_path / "data", embedding_model_path=model_dir)


@pytest.fixture
def index(settings, embedder):
    return DocumentIndex(settings, embedder)


@pytest.fixture
def chunk():
    return make_chunk(
        "report-1", 0, "Inspection INS-1007 found a cracked weld on the north crane boom."
    )


@pytest.fixture
def chunks_fixture():
    """Fictional site-maintenance report chunks."""
    return [
        make_chunk(
            "report-1",
            0,
            "Inspection INS-1007 found a cracked weld on the north crane boom. Repair is scheduled.",
            section="Findings",
        ),
        make_chunk(
            "report-1",
            1,
            "Outdoor work is suspended when the heat index exceeds 38 degrees Celsius.",
            section="Heat policy",
        ),
        make_chunk(
            "report-1",
            2,
            "Scaffolding must be inspected by a competent person before every shift.",
            section="Scaffolding",
        ),
        make_chunk(
            "report-2",
            0,
            "The cafeteria menu rotates weekly and includes a vegetarian option.",
            title="Staff Handbook",
            section="Meals",
        ),
    ]


@pytest.fixture
def chunks_two_sources():
    return [
        make_chunk("doc-a", 0, "alpha station pump maintenance schedule", source_id="s1"),
        make_chunk("doc-a", 1, "alpha station valve replacement log", source_id="s1"),
        make_chunk("doc-b", 0, "alpha depot forklift charging rules", source_id="s2"),
        make_chunk("doc-b", 1, "beta depot pallet storage limits", source_id="s2"),
    ]


# ---- the six tests from the task brief (verbatim) ----


def test_upsert_then_get_chunk_round_trips(index, chunk):
    index.upsert_chunks([chunk])
    assert index.get_chunk(chunk.chunk_id).text == chunk.text


def test_upsert_is_idempotent_on_chunk_id(index, chunk):
    index.upsert_chunks([chunk])
    index.upsert_chunks([chunk])
    assert index.count() == 1


def test_bm25_finds_exact_term(index, chunks_fixture):
    index.upsert_chunks(chunks_fixture)
    assert any("INS-1007" in c.text for c, _ in index.bm25("INS-1007", limit=5, sources=None))


def test_vector_finds_paraphrase(index, chunks_fixture):
    index.upsert_chunks(chunks_fixture)
    assert index.vector("how hot before work stops", limit=5, sources=None)


def test_sources_filter_excludes_other_sources(index, chunks_two_sources):
    index.upsert_chunks(chunks_two_sources)
    hits = index.bm25("alpha", limit=10, sources=["s1"])
    assert all(c.source_id == "s1" for c, _ in hits)


def test_delete_source_removes_only_that_source(index, chunks_two_sources):
    index.upsert_chunks(chunks_two_sources)
    index.delete_source("s1")
    assert index.count("s1") == 0 and index.count("s2") > 0


# ---- round trip and retrieval quality ----


def test_round_trip_preserves_every_field(index, chunk):
    index.upsert_chunks([chunk])
    assert index.get_chunk(chunk.chunk_id) == chunk


def test_get_chunk_unknown_id_returns_none(index, chunk):
    index.upsert_chunks([chunk])
    assert index.get_chunk("0" * 32) is None


def test_bm25_returns_chunks_with_positive_float_scores_best_first(index, chunks_fixture):
    index.upsert_chunks(chunks_fixture)
    hits = index.bm25("inspected", limit=5, sources=None)
    assert hits
    scores = [score for _, score in hits]
    assert all(type(s) is float and s > 0 for s in scores)
    assert scores == sorted(scores, reverse=True)
    assert all(isinstance(c, Chunk) for c, _ in hits)


def test_bm25_ranks_the_matching_chunk_first(index, chunks_fixture):
    index.upsert_chunks(chunks_fixture)
    top, _ = index.bm25("INS-1007", limit=5, sources=None)[0]
    assert "INS-1007" in top.text


def test_bm25_without_match_returns_empty(index, chunks_fixture):
    index.upsert_chunks(chunks_fixture)
    assert index.bm25("zzzzqqqq", limit=5, sources=None) == []


@pytest.mark.parametrize("query", ["", "   ", '"(', "AND *", "x' OR '1'='1"])
def test_bm25_odd_queries_never_raise(index, chunks_fixture, query):
    index.upsert_chunks(chunks_fixture)
    assert isinstance(index.bm25(query, limit=5, sources=None), list)


def test_vector_ranks_the_paraphrase_first(index, chunks_fixture):
    index.upsert_chunks(chunks_fixture)
    top, _ = index.vector("how hot before work stops", limit=5, sources=None)[0]
    assert "heat index" in top.text


def test_vector_scores_are_floats_best_first(index, chunks_fixture):
    index.upsert_chunks(chunks_fixture)
    hits = index.vector("how hot before work stops", limit=5, sources=None)
    scores = [score for _, score in hits]
    assert all(type(s) is float for s in scores)
    assert scores == sorted(scores, reverse=True)


@pytest.mark.parametrize("method", ["bm25", "vector"])
def test_limit_is_respected(index, chunks_fixture, method):
    index.upsert_chunks(chunks_fixture)
    hits = getattr(index, method)("inspection weld scaffolding heat", limit=2, sources=None)
    assert len(hits) == 2


@pytest.mark.parametrize("method", ["bm25", "vector"])
def test_nonpositive_limit_returns_empty(index, chunks_fixture, method):
    index.upsert_chunks(chunks_fixture)
    assert getattr(index, method)("inspection", limit=0, sources=None) == []


def test_get_document_chunks_returns_one_document_in_position_order(index, chunks_fixture):
    index.upsert_chunks(list(reversed(chunks_fixture)))
    got = index.get_document_chunks("report-1")
    assert [c.position for c in got] == [0, 1, 2]
    assert {c.doc_id for c in got} == {"report-1"}


def test_get_document_chunks_unknown_doc_is_empty(index, chunks_fixture):
    index.upsert_chunks(chunks_fixture)
    assert index.get_document_chunks("nope") == []


def test_count_by_source_and_total(index, chunks_two_sources):
    index.upsert_chunks(chunks_two_sources)
    assert index.count() == 4
    assert index.count("s1") == 2
    assert index.count("s2") == 2
    assert index.count("nope") == 0


def test_data_persists_across_instances(settings, embedder, chunk):
    DocumentIndex(settings, embedder).upsert_chunks([chunk])
    reopened = DocumentIndex(settings, embedder)
    assert reopened.get_chunk(chunk.chunk_id) == chunk
    assert reopened.bm25("INS-1007", limit=3, sources=None)
    assert reopened.vector("cracked weld", limit=3, sources=None)


def test_upsert_of_nothing_is_a_noop(index):
    index.upsert_chunks([])
    assert index.count() == 0


def test_upsert_spanning_several_write_batches(index):
    many = [make_chunk("big", i, f"entry number {i} about turbine bearing wear") for i in range(150)]
    index.upsert_chunks(many)
    assert index.count() == 150
    assert index.count("s1") == 150  # a filtered count must not be capped by a default limit
    assert [c.position for c in index.get_document_chunks("big")] == list(range(150))


def test_duplicate_chunk_ids_in_one_batch_keep_the_last(index):
    first = make_chunk("dup", 0, "first draft text")
    last = make_chunk("dup", 0, "final draft text")
    index.upsert_chunks([first, last])
    assert index.count() == 1
    assert index.get_chunk(first.chunk_id).text == "final draft text"


# ---- idempotency / refresh ----


def test_reupsert_with_changed_text_leaves_one_row_with_new_text(index):
    old = make_chunk("doc", 0, "the pump runs at low pressure")
    new = make_chunk("doc", 0, "the compressor runs at high temperature")
    assert old.chunk_id == new.chunk_id
    index.upsert_chunks([old])
    index.upsert_chunks([new])
    assert index.count() == 1
    assert index.get_chunk(old.chunk_id).text == new.text
    assert index.get_document_chunks("doc") == [new]


def test_changed_text_is_searchable_by_new_text_and_not_by_old(index):
    old = make_chunk("doc", 0, "the pump runs at low pressure")
    new = make_chunk("doc", 0, "the compressor runs at high temperature")
    index.upsert_chunks([old])
    index.upsert_chunks([new])
    assert [c.text for c, _ in index.bm25("compressor", limit=5, sources=None)] == [new.text]
    assert index.bm25("pump", limit=5, sources=None) == []
    top, _ = index.vector("compressor temperature", limit=5, sources=None)[0]
    assert top.text == new.text


def test_reindexing_a_document_with_revised_text_leaves_no_duplicates(index):
    index.upsert_chunks([make_chunk("doc", i, f"section {i} text") for i in range(3)])
    index.upsert_chunks([make_chunk("doc", i, f"section {i} text revised") for i in range(3)])
    assert index.count() == 3


def test_bm25_sees_rows_written_after_earlier_queries(index, chunks_fixture):
    """An FTS index that goes stale after the first write would hide the second batch."""
    index.upsert_chunks(chunks_fixture[:2])
    assert index.bm25("INS-1007", limit=5, sources=None)
    assert index.bm25("scaffolding", limit=5, sources=None) == []

    index.upsert_chunks(chunks_fixture[2:])
    hits = index.bm25("scaffolding", limit=5, sources=None)
    assert [c.chunk_id for c, _ in hits] == [chunks_fixture[2].chunk_id]
    assert index.bm25("cafeteria", limit=5, sources=None)
    assert index.bm25("INS-1007", limit=5, sources=None)


def test_vector_sees_rows_written_after_earlier_queries(index, chunks_fixture):
    index.upsert_chunks(chunks_fixture[:1])
    assert index.vector("heat", limit=5, sources=None)
    index.upsert_chunks(chunks_fixture[1:])
    top, _ = index.vector("how hot before work stops", limit=5, sources=None)[0]
    assert "heat index" in top.text


def test_a_search_index_exists_after_the_very_first_upsert(index, chunks_fixture):
    """Creating the index is on the write path and is not deferred: LanceDB cannot run a
    full-text search at all until an inverted index exists on the column, so a cold table
    whose first upsert skipped the creation would make every BM25 query raise."""
    index.upsert_chunks(chunks_fixture[:1])
    assert len(fts_indices(index)) == 1
    assert index.bm25("INS-1007", limit=5, sources=None)


def test_upsert_leaves_the_search_index_stale_and_refresh_indices_brings_it_current(
    index, chunks_fixture
):
    """Bringing the index up to date costs an ``optimize()`` over the whole table, and the
    cost rises as the table grows: doing it per upsert is 94% of ingest wall time at 800
    documents (measured 1,384 s against 116 s). It is therefore deferred to the end of a
    run -- which is only safe because an unindexed row is still found (the test below), and
    that is lancedb-version-dependent behaviour.
    """
    index.upsert_chunks(chunks_fixture[:2])
    index.refresh_indices()
    assert fts_indices(index)[0].num_unindexed_rows == 0

    index.upsert_chunks(chunks_fixture[2:])
    assert fts_indices(index)[0].num_unindexed_rows > 0  # deferred, not done per upsert

    index.refresh_indices()
    assert fts_indices(index)[0].num_unindexed_rows == 0


def test_a_row_the_search_index_does_not_cover_is_still_found(index, chunks_fixture):
    """The whole correctness argument for deferring the refresh, pinned to a term that
    exists only in a row written after the index was built. If a lancedb upgrade stops
    scanning unindexed rows, this is the test that says so.
    """
    index.upsert_chunks(chunks_fixture[:1])
    index.refresh_indices()
    late = make_chunk("report-3", 0, "The zygomorphic orchid bed is watered on Tuesdays.")
    index.upsert_chunks([late])
    assert fts_indices(index)[0].num_unindexed_rows > 0

    hits = index.bm25("zygomorphic", limit=5, sources=None)
    assert [c.chunk_id for c, _ in hits] == [late.chunk_id]


def test_fts_index_is_recreated_if_missing_on_reopen(settings, embedder, chunks_fixture):
    first = DocumentIndex(settings, embedder)
    first.upsert_chunks(chunks_fixture[:2])
    for info in raw_table(first).list_indices():
        raw_table(first).drop_index(info.name)
    second = DocumentIndex(settings, embedder)
    second.upsert_chunks(chunks_fixture[2:])
    assert second.bm25("INS-1007", limit=5, sources=None)
    assert second.bm25("cafeteria", limit=5, sources=None)


# ---- cold / empty state ----


def test_cold_index_returns_empty_everywhere_and_creates_nothing(index, settings):
    assert index.bm25("anything", limit=5, sources=None) == []
    assert index.vector("anything", limit=5, sources=None) == []
    assert index.bm25("anything", limit=5, sources=["s1"]) == []
    assert index.vector("anything", limit=5, sources=["s1"]) == []
    assert index.get_chunk("0" * 32) is None
    assert index.get_document_chunks("doc") == []
    assert index.count() == 0
    assert index.count("s1") == 0
    index.delete_source("s1")  # no-op, must not raise
    assert not settings.index_dir.exists() or not any(settings.index_dir.iterdir())


def test_index_is_usable_after_cold_calls(index, chunk):
    index.bm25("x", limit=5, sources=None)
    index.count()
    index.upsert_chunks([chunk])
    assert index.count() == 1
    assert index.bm25("INS-1007", limit=5, sources=None)


def test_emptied_index_still_answers_without_raising(index, chunks_two_sources):
    index.upsert_chunks(chunks_two_sources)
    index.delete_source("s1")
    index.delete_source("s2")
    assert index.count() == 0
    assert index.bm25("alpha", limit=5, sources=None) == []
    assert index.vector("alpha", limit=5, sources=None) == []
    index.upsert_chunks(chunks_two_sources[:1])
    assert index.bm25("alpha", limit=5, sources=None)


# ---- sources filter ----


@pytest.mark.parametrize("method", ["bm25", "vector"])
def test_sources_filter_includes_only_listed_sources(index, chunks_two_sources, method):
    index.upsert_chunks(chunks_two_sources)
    hits = getattr(index, method)("alpha", limit=10, sources=["s2"])
    assert hits and {c.source_id for c, _ in hits} == {"s2"}
    both = getattr(index, method)("alpha", limit=10, sources=["s1", "s2"])
    assert {c.source_id for c, _ in both} == {"s1", "s2"}


@pytest.mark.parametrize("method", ["bm25", "vector"])
def test_empty_sources_list_matches_nothing(index, chunks_two_sources, method):
    index.upsert_chunks(chunks_two_sources)
    assert getattr(index, method)("alpha", limit=10, sources=[]) == []


@pytest.mark.parametrize("method", ["bm25", "vector"])
def test_unknown_source_matches_nothing(index, chunks_two_sources, method):
    index.upsert_chunks(chunks_two_sources)
    assert getattr(index, method)("alpha", limit=10, sources=["nope"]) == []


HOSTILE_SOURCE_IDS = [
    "s1' OR '1'='1",
    "s1'; " + "DROP" + " TABLE chunks; --",
    "s1\\",
]


@pytest.mark.parametrize("method", ["bm25", "vector"])
@pytest.mark.parametrize("hostile", HOSTILE_SOURCE_IDS)
def test_hostile_source_id_cannot_alter_the_filter(index, chunks_two_sources, method, hostile):
    index.upsert_chunks(chunks_two_sources)
    assert getattr(index, method)("alpha", limit=10, sources=[hostile]) == []
    # mixed with a real source id: only the real source's chunks come back
    hits = getattr(index, method)("alpha", limit=10, sources=["s1", hostile])
    assert hits and {c.source_id for c, _ in hits} == {"s1"}


@pytest.mark.parametrize("hostile", HOSTILE_SOURCE_IDS)
def test_hostile_source_id_cannot_alter_count_or_delete(index, chunks_two_sources, hostile):
    index.upsert_chunks(chunks_two_sources)
    assert index.count(hostile) == 0
    index.delete_source(hostile)
    assert index.count() == 4


def test_source_id_that_is_itself_hostile_is_stored_and_filtered_exactly(index):
    weird = "s1' OR '1'='1"
    index.upsert_chunks(
        [
            make_chunk("d1", 0, "alpha record one", source_id=weird),
            make_chunk("d2", 0, "alpha record two", source_id="s2"),
        ]
    )
    hits = index.bm25("alpha", limit=10, sources=[weird])
    assert [c.source_id for c, _ in hits] == [weird]
    assert index.count(weird) == 1
    index.delete_source(weird)
    assert index.count(weird) == 0 and index.count("s2") == 1


def test_chunk_id_and_doc_id_lookups_are_parameterised_too(index, chunk):
    index.upsert_chunks([chunk])
    assert index.get_chunk("x' OR '1'='1") is None
    assert index.get_document_chunks("x' OR '1'='1") == []


# ---- prefilter (not postfilter) ----


def test_bm25_applies_the_source_filter_before_the_limit(index):
    """The target row ranks last globally; a postfilter with limit=1 would return nothing."""
    index.upsert_chunks(
        [make_chunk(f"hot-{i}", 0, "turbine turbine turbine", source_id="hot") for i in range(3)]
        + [
            make_chunk(
                "cold",
                0,
                "the east yard log mentions one turbine among many unrelated notes about "
                "fencing, drainage, signage, gravel, lighting and parking markings",
                source_id="cold",
            )
        ]
    )
    assert index.bm25("turbine", limit=1, sources=None)[0][0].source_id == "hot"
    hits = index.bm25("turbine", limit=1, sources=["cold"])
    assert [c.source_id for c, _ in hits] == ["cold"]


def test_vector_applies_the_source_filter_before_the_limit(index):
    index.upsert_chunks(
        [
            make_chunk("hot-0", 0, "Outdoor work stops when the heat index is too high.", source_id="hot"),
            make_chunk("hot-1", 0, "Heat stress breaks are mandatory in hot weather.", source_id="hot"),
            make_chunk("cold", 0, "The cafeteria menu rotates weekly.", source_id="cold"),
        ]
    )
    query = "how hot before work stops"
    assert index.vector(query, limit=1, sources=None)[0][0].source_id == "hot"
    hits = index.vector(query, limit=1, sources=["cold"])
    assert [c.source_id for c, _ in hits] == ["cold"]


# ---- what a search actually reads off disk ----


def record_columns(monkeypatch, builder_class):
    """What queries of ``builder_class`` *ask* for and what they *return*, as two lists.

    Both, because they are different facts. lancedb 0.41 auto-projects the score column
    whether or not a projection names it, and warns that it will stop doing so -- so an
    assertion on the returned columns alone cannot tell a projection that names the score
    column from one that forgot it, and would not notice the upgrade that breaks the second.
    """
    from lancedb import query as lancedb_query

    cls = getattr(lancedb_query, builder_class)
    real_select, real_to_arrow = cls.select, cls.to_arrow
    asked: list[list[str]] = []
    returned: list[list[str]] = []

    def recording_select(self, columns):
        asked.append(list(columns))
        return real_select(self, columns)

    def recording_to_arrow(self, *args, **kwargs):
        table = real_to_arrow(self, *args, **kwargs)
        returned.append(list(table.column_names))
        return table

    monkeypatch.setattr(cls, "select", recording_select)
    monkeypatch.setattr(cls, "to_arrow", recording_to_arrow)
    return asked, returned


@pytest.mark.parametrize(
    ("method", "builder_class", "score_column"),
    [
        ("bm25", "LanceFtsQueryBuilder", "_score"),
        ("vector", "LanceVectorQueryBuilder", "_distance"),
    ],
)
def test_a_search_does_not_materialise_the_embedding_column(
    index, chunks_fixture, monkeypatch, method, builder_class, score_column
):
    """Both legs ended ``to_arrow().to_pylist()`` with no projection, so the 384-float
    ``vector`` of every candidate row was converted into Python floats although ``_to_chunk``
    never looks at it. Measured at 3,000 candidates: the BM25 leg 94.7 -> 24.0 ms (75%) and
    the vector leg 199.1 -> 123.4 ms (38%). Small at ``limit=10``; it multiplies every large
    limit by 4-5x, which is why it belongs with the limit ceiling.
    """
    index.upsert_chunks(chunks_fixture)
    index.refresh_indices()
    asked, returned = record_columns(monkeypatch, builder_class)

    assert getattr(index, method)("INS-1007 heat", limit=5, sources=None)

    assert asked, "the leg asked for no projection at all, so it reads every column"
    for names in asked:
        assert "vector" not in names, names
        # Naming the score column is not optional: lancedb 0.41 auto-projects it and warns
        # that it will stop, so a projection that omits it breaks on a later version -- and
        # the symptom would be a KeyError on every search, not a slow one.
        assert score_column in names, names
        assert set(_FIELDS) <= set(names), names
    for names in returned:
        assert "vector" not in names, names


# ---- lookups by id are index queries, not table scans ----


def test_a_lookup_by_chunk_id_or_doc_id_uses_a_scalar_index(index, chunks_fixture):
    """``fetch`` is on the interactive path -- it is the call a model makes after ``search``
    to read the passage it is about to quote -- and with no scalar index every lookup scans
    the whole table: measured 6.5 -> 45.5 ms by chunk_id and 10.5 -> 84.6 ms by doc_id going
    from 421 to 40,002 chunks, extrapolating to about a second at 400k.
    """
    index.upsert_chunks(chunks_fixture)
    index.refresh_indices()
    for column in ("chunk_id", "doc_id"):
        plan = lookup_plan(index, column, "no-such-id")
        assert "ScalarIndexQuery" in plan, f"{column} lookup scans the table:\n{plan}"


def test_a_row_no_scalar_index_covers_yet_is_still_found(index, chunks_fixture):
    """The scalar indices are created on the write path and refreshed once per run like the
    full-text one, so between the two a lookup has to find rows the index does not cover.
    """
    index.upsert_chunks(chunks_fixture[:1])
    index.refresh_indices()
    late = make_chunk("report-4", 0, "The gantry rail was regreased on the north side.")
    index.upsert_chunks([late])
    assert any(info.num_unindexed_rows > 0 for info in raw_table(index).list_indices())

    assert index.get_chunk(late.chunk_id) == late
    assert index.get_document_chunks("report-4") == [late]
    assert index.count("s1") == 2


def test_refresh_indices_brings_every_index_up_to_date_not_just_the_full_text_one(
    index, chunks_fixture
):
    index.upsert_chunks(chunks_fixture[:2])
    index.refresh_indices()
    index.upsert_chunks(chunks_fixture[2:])
    index.refresh_indices()
    covered = {tuple(i.columns): i.num_unindexed_rows for i in raw_table(index).list_indices()}
    assert covered == {("text",): 0, ("chunk_id",): 0, ("doc_id",): 0}


# ---- a second handle over the same directory (a concurrent ingest) ----
#
# Every test in this block writes through one ``DocumentIndex`` and reads through another,
# constructed *before* the write. That is the shape of the real failure: ``mcpify serve``
# opens the table once and an ingest in another process writes to it afterwards. A LanceDB
# table handle pins a dataset version, so a reader that does not bring its handle up to date
# answers from the index as it was when it opened -- quoting text that has been replaced and
# unable to see documents that have been added, with nothing to say so.


def test_a_reader_sees_rows_a_second_instance_wrote_after_it_opened(settings, embedder, chunk):
    writer = DocumentIndex(settings, embedder)
    writer.upsert_chunks([chunk])
    reader = DocumentIndex(settings, embedder)  # opened while the table held one chunk
    assert reader.count() == 1

    added = make_chunk("report-9", 0, "The quokka enclosure gate is locked at dusk.")
    writer.upsert_chunks([added])

    assert reader.count() == 2
    assert reader.count("s1") == 2
    assert reader.get_chunk(added.chunk_id) == added
    assert reader.get_document_chunks("report-9") == [added]
    assert [c.chunk_id for c, _ in reader.bm25("quokka", limit=5, sources=None)] == [
        added.chunk_id
    ]
    assert added.chunk_id in {c.chunk_id for c, _ in reader.vector("quokka", limit=5, sources=None)}


def test_a_reader_stops_returning_text_a_second_instance_has_replaced(settings, embedder):
    """The worst form of the defect: the old text is quoted back as current."""
    old = make_chunk("doc", 0, "the pump runs at low pressure")
    new = make_chunk("doc", 0, "the compressor runs at high temperature")
    writer = DocumentIndex(settings, embedder)
    writer.upsert_chunks([old])
    reader = DocumentIndex(settings, embedder)
    assert reader.get_chunk(old.chunk_id).text == old.text

    writer.upsert_chunks([new])

    assert reader.get_chunk(old.chunk_id).text == new.text
    assert reader.bm25("pump", limit=5, sources=None) == []
    assert [c.text for c, _ in reader.bm25("compressor", limit=5, sources=None)] == [new.text]


def test_a_reader_sees_a_delete_a_second_instance_made(settings, embedder, chunks_two_sources):
    writer = DocumentIndex(settings, embedder)
    writer.upsert_chunks(chunks_two_sources)
    reader = DocumentIndex(settings, embedder)
    assert reader.count() == 4

    writer.delete_source("s1")

    assert reader.count() == 4 - 2
    assert {c.source_id for c, _ in reader.bm25("alpha", limit=10, sources=None)} == {"s2"}
    writer.delete_document("doc-b")
    assert reader.count() == 0
    assert reader.get_document_chunks("doc-b") == []


def test_a_cold_write_adopts_a_table_another_writer_created_in_between(
    settings, embedder, chunk, monkeypatch
):
    """Two writers both finding no table, one of them losing the create.

    An ingest run holds a lock, but the lock is around ``Ingestor.run`` and not around this
    class, so two objects writing straight to the index -- a test, an eval harness, a second
    tool over the same directory -- can still collide here. It used to end the run with
    ``ValueError: Table 'chunks' already exists`` and half the documents indexed. The race is
    forced rather than run, because a window of microseconds is not something to assert on.
    """
    first = DocumentIndex(settings, embedder)
    first.upsert_chunks([chunk])
    second = DocumentIndex(settings, embedder)
    # As the loser sees it: no table when it looked, a table by the time it created one.
    monkeypatch.setattr(second, "_current_table", lambda: None)

    added = make_chunk("report-7", 0, "The west gate barrier was replaced on Monday.")
    second.upsert_chunks([added])

    monkeypatch.undo()
    assert second.count() == 2
    assert second.get_chunk(chunk.chunk_id) == chunk
    assert second.get_chunk(added.chunk_id) == added


def test_a_reader_opened_before_the_first_write_sees_the_table_when_it_appears(
    settings, embedder, chunk
):
    """``serve`` started before the first ``refresh``: there is no table at all when the
    reader opens, and a handle that is only ever brought *up to date* is never opened."""
    reader = DocumentIndex(settings, embedder)
    assert reader.count() == 0
    assert reader.bm25("INS-1007", limit=3, sources=None) == []

    DocumentIndex(settings, embedder).upsert_chunks([chunk])

    assert reader.count() == 1
    assert reader.count("s1") == 1
    assert reader.get_chunk(chunk.chunk_id) == chunk
    assert reader.get_document_chunks(chunk.doc_id) == [chunk]
    assert reader.bm25("INS-1007", limit=3, sources=None)
    assert reader.vector("cracked weld", limit=3, sources=None)


# ---- index currency and read-only opening ----


def test_opening_a_current_table_writes_no_new_version(settings, embedder, chunks_fixture):
    first = DocumentIndex(settings, embedder)
    first.upsert_chunks(chunks_fixture)
    version = table_version(first)
    assert fts_indices(first)[0].num_unindexed_rows == 0

    reopened = DocumentIndex(settings, embedder)
    assert table_version(reopened) == version
    assert reopened.bm25("INS-1007", limit=3, sources=None)
    assert reopened.count() == len(chunks_fixture)
    assert table_version(reopened) == version


def test_opening_a_table_whose_search_index_is_stale_writes_nothing(
    settings, embedder, chunks_fixture
):
    """A serving process must not write, and that includes not tidying up after an ingest.

    ``__init__`` used to bring the full-text index up to date, which is an ``optimize()`` --
    a write, against the module's own promise, and one that a ``serve`` started mid-ingest
    would pay at startup over the whole table. The stale index is left alone: an unindexed
    row is still found (see above), and the next ingest run refreshes it.
    """
    first = DocumentIndex(settings, embedder)
    first.upsert_chunks(chunks_fixture[:2])
    first.refresh_indices()
    # simulate another writer that added rows without refreshing the index
    extra = chunks_fixture[2]
    raw_table(first).add([{**extra.model_dump(), "vector": embedder.embed_texts([extra.text])[0]}])
    assert fts_indices(first)[0].num_unindexed_rows == 1
    version = table_version(first)

    reopened = DocumentIndex(settings, embedder)

    assert fts_indices(reopened)[0].num_unindexed_rows == 1
    assert table_version(reopened) == version
    assert reopened.bm25("scaffolding", limit=5, sources=None)  # and it still answers
    assert table_version(reopened) == version


# ---- delete_document ----


def test_reindexing_a_shrunk_document_after_delete_document_leaves_no_orphans(index):
    index.upsert_chunks([make_chunk("doc", i, f"original passage number {i}") for i in range(5)])
    index.delete_document("doc")
    index.upsert_chunks([make_chunk("doc", i, f"revised passage number {i}") for i in range(3)])
    got = index.get_document_chunks("doc")
    assert [c.position for c in got] == [0, 1, 2]
    assert all("revised" in c.text for c in got)
    assert index.count() == 3
    assert index.bm25("original", limit=10, sources=None) == []


def test_shrunk_document_without_delete_leaves_orphans(index):
    """Documents why delete_document exists: upsert alone cannot remove positions 3 and 4."""
    index.upsert_chunks([make_chunk("doc", i, f"original passage number {i}") for i in range(5)])
    index.upsert_chunks([make_chunk("doc", i, f"revised passage number {i}") for i in range(3)])
    assert [c.position for c in index.get_document_chunks("doc")] == [0, 1, 2, 3, 4]


def test_delete_document_removes_only_that_document(index, chunks_fixture):
    index.upsert_chunks(chunks_fixture)
    index.delete_document("report-1")
    assert index.get_document_chunks("report-1") == []
    assert len(index.get_document_chunks("report-2")) == 1
    assert index.count() == 1


def test_delete_document_on_cold_or_unknown_doc_is_a_noop(index, chunk):
    index.delete_document("nope")
    assert index.count() == 0
    index.upsert_chunks([chunk])
    index.delete_document("nope")
    assert index.count() == 1


def test_delete_document_with_hostile_doc_id_deletes_nothing_else(index, chunks_fixture):
    index.upsert_chunks(chunks_fixture)
    index.delete_document("x' OR '1'='1")
    assert index.count() == len(chunks_fixture)


def test_opening_a_current_table_does_not_even_attempt_optimize(
    settings, embedder, chunks_fixture, monkeypatch
):
    """optimize() is a no-op on a current index in lancedb 0.41, but a serving process must not
    depend on that: opening an up-to-date table must not call it at all."""
    from lancedb.table import LanceTable

    DocumentIndex(settings, embedder).upsert_chunks(chunks_fixture)
    calls = []
    real = LanceTable.optimize
    monkeypatch.setattr(LanceTable, "optimize", lambda self, *a, **k: calls.append(1) or real(self, *a, **k))
    DocumentIndex(settings, embedder)
    assert calls == []


def test_upsert_does_not_optimize_and_refresh_indices_does(index, chunks_fixture, monkeypatch):
    """Mutation this catches: putting ``optimize()`` back on the per-upsert path, which is
    the super-linear ingest -- 11.9x at 800 documents, and the factor grows with the corpus.
    """
    from lancedb.table import LanceTable

    index.upsert_chunks(chunks_fixture[:2])
    index.refresh_indices()
    calls = []
    real = LanceTable.optimize
    monkeypatch.setattr(LanceTable, "optimize", lambda self, *a, **k: calls.append(1) or real(self, *a, **k))

    index.upsert_chunks(chunks_fixture[2:3])
    index.upsert_chunks(chunks_fixture[3:])
    assert calls == []

    index.refresh_indices()
    assert len(calls) == 1
    assert fts_indices(index)[0].num_unindexed_rows == 0


def test_refresh_indices_on_a_current_table_does_not_even_attempt_optimize(
    index, chunks_fixture, monkeypatch
):
    from lancedb.table import LanceTable

    index.upsert_chunks(chunks_fixture)
    index.refresh_indices()
    calls = []
    real = LanceTable.optimize
    monkeypatch.setattr(LanceTable, "optimize", lambda self, *a, **k: calls.append(1) or real(self, *a, **k))
    index.refresh_indices()
    assert calls == []


def test_refresh_indices_on_a_cold_index_is_a_noop(index, settings):
    index.refresh_indices()
    assert index.count() == 0
    assert not settings.index_dir.exists() or not any(settings.index_dir.iterdir())


def test_bm25_answers_empty_rather_than_raising_when_no_search_index_exists(
    settings, embedder, chunks_fixture
):
    """The crash window the deferral opens: a process that died between ``create_table`` and
    the index creation leaves a table LanceDB cannot run a full-text query against at all.
    A serving process must not raise on every search until someone refreshes, and it must
    not repair the table either -- that would be a write.
    """
    first = DocumentIndex(settings, embedder)
    first.upsert_chunks(chunks_fixture)
    for info in raw_table(first).list_indices():
        raw_table(first).drop_index(info.name)
    reader = DocumentIndex(settings, embedder)
    version = table_version(reader)

    assert reader.bm25("INS-1007", limit=5, sources=None) == []
    assert reader.vector("how hot before work stops", limit=5, sources=None)  # unaffected
    assert reader.count() == len(chunks_fixture)
    assert table_version(reader) == version
