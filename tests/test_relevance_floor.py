"""The relevance floor: a reference-presence veto, not a score threshold.

``search`` cannot otherwise say "nothing matches". RRF scores depend only on rank, so the
top hit of a query the corpus cannot answer scores exactly like the top hit of one it
answers perfectly. The dangerous shape is a lookup for a document that does not exist:
``looks_like_identifier`` is true, the lexical-first path runs, and a confident passage from
a *different* document lands at rank 1. A model asked about ``SOP-1099`` is handed
``SOP-1042`` and answers from it.

Two score thresholds were measured against this corpus and refuted -- gold-passage cosines
(0.5926-0.8841) overlap the best cosines of unanswerable queries (up to 0.8446), and a term
coverage floor at 0.50 cuts 29 of 86 real answers -- so the floor is exact instead: a query
that names a reference nothing in the searched sources carries returns nothing and says
which reference was missing.

The asymmetry below is the whole mechanism, and each half is load-bearing:

extraction is GREEDY
    the whole hyphenated run is one token. ``VC-2026-9999`` must not decompose into
    ``VC-2026`` + ``9999``, because ``VC-2026`` then whole-word-matches inside the real
    ``VC-2026-0700`` -- a hyphen is not a word character -- and the veto sees a fake
    reference as present. That single defect lost 6 of 12 fakes in calibration.

presence is LENIENT
    plain word boundaries, so ``2024`` is found inside ``2024-safety-review``. Treating a
    hyphen as a boundary catches one more fake but falsely rejects a question the corpus
    answers, and suppressing a real answer is the worse failure.
"""

import re

import pytest

from mcpify.config import Settings
from mcpify.index import DocumentIndex
from mcpify.models import Chunk
from mcpify.retriever import Retriever, reference_tokens


# ---- extraction: what counts as a reference --------------------------------------------


@pytest.mark.parametrize(
    "query,expected",
    [
        # The regression case for the whole task. A split into ["VC-2026", "9999"] passes
        # every other test in this file and fails this one.
        ("what happened on vessel call VC-2026-9999", ["VC-2026-9999"]),
        ("summarise incident INC-2027-001", ["INC-2027-001"]),
        ("what does SOP-1099 require", ["SOP-1099"]),
        ("INS-1007", ["INS-1007"]),
        ("spec 03300", ["03300"]),
        ("what did the 2023 safety review conclude", ["2023"]),
        ("INS1007 please", ["INS1007"]),
    ],
)
def test_a_reference_is_extracted_whole(query, expected):
    assert reference_tokens(query) == expected


@pytest.mark.parametrize(
    "query",
    [
        "a 2-week delay",  # digits first: a quantity, not a reference
        "the part cost 19.99",  # two runs of two digits
        "bay 5 crane report",  # a count
        "what was in staff bulletin 99",  # two digits is not identifier-shaped
        "what is the heat policy",  # no digits at all
        "تقرير الصيانة",  # no digits in any script
        "",
        "   ",
        "---",  # punctuation with no alphanumeric character at all
    ],
)
def test_a_quantity_or_prose_names_no_reference(query):
    assert reference_tokens(query) == []


def test_several_references_are_all_returned_in_order():
    assert reference_tokens("compare SOP-1042 with SOP-1051") == ["SOP-1042", "SOP-1051"]


def test_the_same_reference_twice_is_named_once():
    # Case-insensitively, because presence is case-insensitive: listing SOP-1099 twice in
    # "no document contains ..." helps nobody.
    assert reference_tokens("SOP-1099, and again sop-1099") == ["SOP-1099"]


def test_a_reference_is_kept_whole_when_a_hyphen_joins_letters_to_digits():
    # The greedy run spans every hyphen, so neither half is offered to the presence check.
    assert reference_tokens("mooring inspection MI-2026-9999 findings") == ["MI-2026-9999"]


# ---- the veto, over an index ------------------------------------------------------------
#
# The fixture is built so that the central case cannot pass by accident. The corpus holds
# ``VC-2026-0700`` -- a real reference sharing a prefix with the fake ``VC-2026-9999`` -- so
# an extraction that split the fake into ``VC-2026`` and ``9999`` would find ``VC-2026``
# inside the real one and NOT veto. Without that sibling in the index the test would pass
# whatever the extraction did.
#
# ``DocumentIndex.texts_containing`` is exercised here rather than in ``test_index.py``: it
# exists for this floor and nothing else calls it, so its tests belong beside the policy
# that reads it.

SOP_URI = "file:///procedures/sop-1042.md"
VESSEL_URI = "file:///berths/vessel-calls.md"
SAFETY_URI = "file:///safety/2024-safety-review.md"

PROCEDURES = "procedures"
BERTHS = "berths"
SAFETY = "safety"


def _chunk(doc_id, source_id, title, section, text, uri, position=0):
    return Chunk.make(
        doc_id=doc_id,
        source_id=source_id,
        title=title,
        section=section,
        text=text,
        uri=uri,
        position=position,
    )


FLOOR_CHUNKS = [
    _chunk(
        "sop-1042",
        PROCEDURES,
        "Confined space entry",
        "Requirements",
        "SOP-1042 requires a gas test before any entry into a tank or void space, and a "
        "second reading if more than two hours have passed since the first. The standby "
        "person stays at the opening for the whole entry.",
        SOP_URI,
    ),
    _chunk(
        "sop-1051",
        PROCEDURES,
        "Hot work",
        "Requirements",
        "SOP-1051 requires a fire watch to remain in place for sixty minutes after the "
        "last cutting or welding operation on the quay.",
        "file:///procedures/sop-1051.md",
    ),
    _chunk(
        "vessel-calls",
        BERTHS,
        "Vessel call log",
        "February",
        "Vessel call VC-2026-0700 came alongside berth four at 04:10 and sailed the same "
        "evening. Mooring inspection MI-2026-0041 was raised against it after a spring "
        "line was found chafed at the fairlead.",
        VESSEL_URI,
    ),
    _chunk(
        "safety-review",
        SAFETY,
        "Annual safety review",
        "Recommendations",
        "The 2024-safety-review recommended new signage at the pedestrian crossing and a "
        "review of the gate induction. Both recommendations were closed out before the "
        "following review.",
        SAFETY_URI,
    ),
    _chunk(
        "gate-notice",
        BERTHS,
        "Gate operations",
        "Keeping the lane clear",
        "The inbound lane is kept clear at all times. Drivers waiting for paperwork pull "
        "into the layby rather than stopping on the apron, and the marshal directs any "
        "vehicle that cannot be processed straight away.",
        "file:///berths/gate-notice.md",
    ),
]

#: Every reference the fixture actually contains, so a test can state its premise instead of
#: trusting the prose above.
PRESENT_REFERENCES = ("SOP-1042", "SOP-1051", "VC-2026-0700", "MI-2026-0041")


@pytest.fixture(scope="module")
def floor_index(tmp_path_factory, model_dir, embedder):
    settings = Settings(
        data_dir=tmp_path_factory.mktemp("relevance-floor"), embedding_model_path=model_dir
    )
    built = DocumentIndex(settings, embedder)
    built.upsert_chunks(FLOOR_CHUNKS)
    return built


@pytest.fixture(scope="module")
def floor_retriever(floor_index):
    return Retriever(floor_index)


@pytest.fixture
def empty_index(tmp_path, model_dir, embedder):
    settings = Settings(data_dir=tmp_path, embedding_model_path=model_dir)
    return DocumentIndex(settings, embedder)


def test_the_fixture_holds_a_real_reference_with_the_fake_references_prefix(floor_index):
    """The premise of the central test, asserted rather than assumed.

    This repository keeps producing fixtures whose shape satisfies an assertion by accident.
    If ``VC-2026-0700`` were not in the index, the veto test below would pass even with a
    non-greedy extraction, which is the one defect it exists to catch.
    """
    texts = [c.text for c in FLOOR_CHUNKS]
    assert any("VC-2026-0700" in text for text in texts)
    assert not any("VC-2026-9999" in text for text in texts)
    # And the real one is reachable through the index, not only through the list above.
    assert floor_index.texts_containing("VC-2026-0700", sources=None, limit=8)


def test_a_reference_the_corpus_does_not_hold_returns_nothing(floor_index, floor_retriever):
    query = "what happened on vessel call VC-2026-9999"
    # Not a vacuous empty: the index would otherwise have answered. The vector leg is a
    # thresholdless flat scan, so it returns passages for this query whatever their merit --
    # which is precisely the behaviour the floor exists to stop.
    assert floor_index.vector(query, limit=10, sources=None)
    assert floor_retriever.search(query) == []


def test_the_veto_names_the_reference_it_could_not_find(floor_retriever):
    outcome = floor_retriever.search_outcome("what happened on vessel call VC-2026-9999")
    assert outcome.hits == []
    assert outcome.missing_references == ("VC-2026-9999",)


def test_a_real_reference_returns_its_document(floor_retriever):
    hits = floor_retriever.search("what does SOP-1042 require")
    assert hits, "a reference the corpus holds must not be vetoed"
    assert hits[0].uri == SOP_URI


def test_a_fake_reference_is_vetoed_although_a_sibling_document_ranks_first(
    floor_index, floor_retriever
):
    """The failure mode in one test: without the floor, SOP-1099 is answered from a sibling.

    ``looks_like_identifier`` is true here, so the shipped retriever takes the lexical-first
    path -- and what the keyword leg puts first is a confident passage from a procedure that
    is not the one asked for. A model handed it answers about the wrong document.
    """
    query = "what does SOP-1099 require"
    ranked = floor_index.bm25(query, limit=10, sources=None)
    assert ranked, "the keyword leg really does answer this query"
    first = ranked[0][0]
    assert first.section == "Requirements", "and it answers it confidently"
    assert "SOP-1099" not in first.text, "from a document that is not the one asked for"

    assert floor_retriever.search(query) == []


def test_a_reference_inside_a_hyphenated_compound_does_not_veto(floor_retriever):
    """The q028 false-fire guard: presence is lenient, so 2024 is found in 2024-safety-review.

    Treating a hyphen as a token boundary catches one more fake reference in calibration but
    rejects this query, which the corpus answers. Suppressing a real answer is the worse
    failure, so lenient presence wins.
    """
    # The premise: 2024 appears ONLY inside the compound. A corpus that also said "in 2024"
    # somewhere would satisfy the assertion below under a strict presence rule too.
    standalone = re.compile(r"(?<![\w-])2024(?![\w-])")
    assert not any(standalone.search(c.text) for c in FLOOR_CHUNKS)
    assert any("2024-safety-review" in c.text for c in FLOOR_CHUNKS)

    assert reference_tokens("2024 safety review recommendations") == ["2024"]
    hits = floor_retriever.search("2024 safety review recommendations")
    assert hits, "the corpus answers this question; the floor must not suppress it"


@pytest.mark.parametrize(
    "query",
    [
        "a 2-week delay at the gate",  # a quantity names no reference
        "what was in staff bulletin 99",  # two digits is a count
        "how is the inbound lane kept clear",  # prose, whatever its cosines
        "what does the fire watch have to do",  # prose no chunk answers well
    ],
)
def test_a_query_naming_no_reference_is_never_vetoed(floor_retriever, query):
    outcome = floor_retriever.search_outcome(query)
    assert outcome.missing_references == ()
    assert outcome.hits


def test_the_veto_honours_the_sources_filter(floor_index, floor_retriever):
    # SOP-1042 is in `procedures` and nowhere else.
    assert floor_index.texts_containing("SOP-1042", sources=[PROCEDURES], limit=8)
    assert floor_index.texts_containing("SOP-1042", sources=[BERTHS], limit=8) == []
    # Searching `berths` alone, the index would still have answered -- so the empty result
    # below is the veto scoped to the filter, not an exhausted index.
    assert floor_index.vector("SOP-1042", limit=10, sources=[BERTHS])

    scoped = floor_retriever.search_outcome("SOP-1042", sources=[BERTHS])
    assert scoped.hits == []
    assert scoped.missing_references == ("SOP-1042",)
    assert floor_retriever.search("SOP-1042", sources=[PROCEDURES])[0].uri == SOP_URI


def test_an_empty_index_is_not_reported_as_a_missing_reference(empty_index):
    """An empty index keeps today's behaviour, and says nothing about the corpus.

    "No document contains SOP-1099" is a claim about a corpus. With nothing indexed there is
    no corpus to make it about, and a client that cannot tell the two apart will tell its
    user the reference does not exist when in truth nothing has been indexed yet.
    """
    outcome = Retriever(empty_index).search_outcome("what does SOP-1099 require")
    assert outcome.hits == []
    assert outcome.missing_references == ()


def test_a_source_filter_matching_nothing_is_not_reported_as_a_missing_reference(
    floor_retriever,
):
    outcome = floor_retriever.search_outcome("SOP-1042", sources=["no-such-source"])
    assert outcome.hits == []
    assert outcome.missing_references == ()


def test_the_veto_needs_every_named_reference_to_be_absent(floor_retriever):
    # "none of them present" is the condition, not "any of them absent".
    outcome = floor_retriever.search_outcome("compare SOP-1042 with SOP-1099")
    assert outcome.missing_references == ()
    assert outcome.hits


# ---- the two stages, and their cost -----------------------------------------------------


def test_a_reference_in_the_candidates_costs_no_index_query(floor_retriever, monkeypatch):
    """Stage one is free: the candidate chunks are already in hand.

    Every ordinary reference lookup resolves here -- the chunk carrying the reference is
    what BM25 just returned -- so the authoritative scan is reached only by a query whose
    reference is nowhere in the candidates.
    """

    def forbidden(*args, **kwargs):
        raise AssertionError("the authoritative scan ran for a reference in the candidates")

    monkeypatch.setattr(floor_retriever._index, "texts_containing", forbidden)
    assert floor_retriever.search("what does SOP-1042 require")


def test_a_reference_missing_from_the_candidates_is_checked_against_the_whole_corpus(
    floor_retriever,
):
    """Stage two, at the seam: an empty candidate set must not be enough to veto.

    This is the trap in the design note. The veto must not fire merely because the document
    carrying the reference missed the candidate cut, so a reference absent from the
    candidates is looked up across the searched sources before anything is suppressed.
    """
    for reference in PRESENT_REFERENCES:
        assert floor_retriever._missing_references(reference, None, []) == ()
    assert floor_retriever._missing_references("VC-2026-9999", None, []) == ("VC-2026-9999",)


def test_a_reference_outside_the_candidates_still_answers_end_to_end(
    floor_index, floor_retriever, monkeypatch
):
    """The same thing through ``search_outcome``, with the candidate set controlled.

    Both legs are made to return one chunk that does not carry the reference -- which is
    what a reference lookup whose document missed the candidate cut looks like from inside
    ``search_outcome``. The index itself is untouched, so only the authoritative scan can
    discover that the corpus does hold ``MI-2026-0041``, and the search must answer.

    The candidate set is forced rather than engineered out of a query because BM25 here is
    not an AND over the query terms: it ranks the chunk carrying the reference first for any
    query naming it, so no wording puts that chunk outside a non-empty candidate cut.
    """
    elsewhere = [c for c in FLOOR_CHUNKS if "MI-2026-0041" not in c.text][:1]
    assert elsewhere, "premise: some chunk does not carry the reference"
    monkeypatch.setattr(
        floor_retriever._index, "bm25", lambda *a, **k: [(elsewhere[0], 1.0)]
    )
    monkeypatch.setattr(
        floor_retriever._index, "vector", lambda *a, **k: [(elsewhere[0], 0.5)]
    )

    outcome = floor_retriever.search_outcome("findings of MI-2026-0041")
    assert outcome.missing_references == ()
    assert [hit.chunk_id for hit in outcome.hits] == [elsewhere[0].chunk_id]


def test_the_authoritative_check_is_not_a_full_text_query(floor_index):
    """Tantivy tokenises VC-2026-9999 into vc/2026/9999 and would report it present.

    The authoritative check therefore matches on the text column, not through the full-text
    index. This test is what says the two disagree, so a later "simplification" to an FTS
    query cannot look harmless.
    """
    assert floor_index.bm25(
        "VC-2026-9999", limit=10, sources=None
    ), "BM25 finds something for a reference the corpus does not contain"
    assert floor_index.texts_containing("VC-2026-9999", sources=None, limit=8) == []


def test_texts_containing_matches_case_insensitively_and_inside_a_compound(floor_index):
    assert floor_index.texts_containing("vc-2026-0700", sources=None, limit=8)
    assert floor_index.texts_containing("2024", sources=None, limit=8)
    assert floor_index.texts_containing("SOP-1099", sources=None, limit=8) == []


def test_texts_containing_is_bounded_by_its_limit(floor_index):
    assert len(floor_index.texts_containing("the", sources=None, limit=2)) == 2


def test_texts_containing_on_an_empty_index_is_empty(empty_index):
    assert empty_index.texts_containing("SOP-1042", sources=None, limit=8) == []


def test_a_scan_that_hits_its_bound_does_not_veto(floor_retriever, monkeypatch):
    """A bounded scan can never suppress an answer it merely did not look far enough for.

    The bound exists so one pathological token cannot pull a whole corpus into memory. If
    every row it looked at matched as a substring but none as a whole word, the honest
    answer is "unknown", and unknown must not veto.
    """
    monkeypatch.setattr("mcpify.retriever._PRESENCE_SCAN", 1)
    monkeypatch.setattr(
        floor_retriever._index,
        "texts_containing",
        lambda token, sources, limit: ["xxSOP-1042x"][:limit],
    )
    assert floor_retriever._missing_references("SOP-1042", None, []) == ()
