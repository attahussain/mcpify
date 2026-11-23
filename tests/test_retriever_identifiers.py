"""Lexical-first ranking for identifier queries.

The corpus is twenty fictional crane examination reports written from one template. They
differ in their inspection reference, dates, asset tags and findings and are otherwise the
same prose -- which is exactly the shape that defeats fusion. An embedding cannot tell the
reports apart, so the vector ranking is noise; the only signal is the literal identifier the
keyword side matches.

Chunk ids are hash-derived from ``doc_id`` and ``position``, so no fixture can choose one: an
expected hit is identified by its ``uri`` plus, where a document has several chunks, its
``section``.

A note on what is worth asserting here. ``DocumentIndex.vector`` is a thresholdless flat scan,
so on this corpus it returns a chunk for every query, relevant or not: an assertion that a
result merely *appears* somewhere in the hits is satisfied unconditionally and tests nothing.
Every assertion below is therefore on position, on exclusion, on an exact ordering, or on the
score pattern -- the two ranking paths produce arithmetically distinguishable scores.
"""

from pathlib import Path

import pytest

from mcpify.chunker import chunk_document
from mcpify.config import Settings
from mcpify.index import DocumentIndex
from mcpify.models import ExtractedDoc
from mcpify.retriever import (
    _MIN_CANDIDATES,
    _OVERFETCH,
    RRF_K,
    Retriever,
    _lexical_first_scores,
    fuse,
    looks_like_identifier,
    reference_tokens,
)

FIXTURES = Path(__file__).parent / "fixtures" / "near_identical"
SOURCE_ID = "inspections"
#: The section of each report that carries the inspection reference.
REFERENCE_SECTION = "Report details"


def _uri(name: str) -> str:
    return f"file:///inspections/{name}"


def _load(path: Path):
    """Chunk one fixture report the way the real pipeline would: H1 as title, headings split."""
    heading, _, body = path.read_text(encoding="utf-8").partition("\n")
    return chunk_document(
        ExtractedDoc(text=body, title=heading.lstrip("# ").strip(), metadata={}),
        doc_id=path.stem,
        source_id=SOURCE_ID,
        uri=_uri(path.name),
    )


NEAR_IDENTICAL = [chunk for path in sorted(FIXTURES.glob("*.md")) for chunk in _load(path)]

INS_1007_URI = _uri("ins-1007.md")


@pytest.fixture(scope="module")
def index(tmp_path_factory, model_dir, embedder):
    """One index for the whole module: these tests only read, and indexing is the slow part."""
    settings = Settings(
        data_dir=tmp_path_factory.mktemp("near-identical"), embedding_model_path=model_dir
    )
    built = DocumentIndex(settings, embedder)
    built.upsert_chunks(NEAR_IDENTICAL)
    return built


@pytest.fixture(scope="module")
def retriever(index):
    return Retriever(index)


@pytest.fixture(scope="module")
def near_identical_corpus(index):
    """The indexed chunks. Depends on ``index``, so requesting it guarantees they are indexed."""
    return NEAR_IDENTICAL


# ---- the three tests from the task brief ----
# Per the controller ruling, the literal-chunk_id assertion identifies its expected hit by
# ``uri`` instead; everything else is the brief's text verbatim.


@pytest.mark.parametrize(
    "q,expected",
    [
        ("INS-1007", True),
        ("spec 03300", True),
        ("TC-2", True),
        ("what is the heat policy", False),
        ("daily report", False),
    ],
)
def test_identifier_detection(q, expected):
    assert looks_like_identifier(q) is expected


def test_exact_id_query_returns_the_matching_report_first(retriever, near_identical_corpus):
    assert retriever.search("INS-1007")[0].uri == INS_1007_URI


def test_prose_query_still_uses_fused_ranking(retriever, near_identical_corpus):
    assert retriever.search("what does the daily report cover")


# ---- identifier detection, beyond the contract above ----


@pytest.mark.parametrize(
    "query",
    [
        "INS1007",  # letters and digits in one token
        "crn-212",  # lower case, letter-digit pair across a hyphen
        "what changed in WO-5351",  # an identifier inside a sentence
        "v2.1.3",  # a version string reads as an identifier; see the note below
        "2026 safety review",  # so does a bare year; see the note below
        "03300",
    ],
)
def test_queries_that_take_the_lexical_first_path(query):
    assert looks_like_identifier(query) is True


@pytest.mark.parametrize(
    "query",
    [
        "",
        "   ",
        "bay 5 crane report",  # short digit runs are counts, not references
        "the part cost 19.99",  # a price is two runs of two digits
        "a 2-week delay",  # digits before letters is not a reference, it is a quantity
        "تقرير الصيانة",  # no digits in any script
    ],
)
def test_queries_that_keep_the_fused_path(query):
    assert looks_like_identifier(query) is False


# A deliberate, documented decision: the rule is "digit runs of four or more", so "2026 safety
# review" and "v2.1.3" are treated as identifier queries. The alternative -- carving out
# plausible years -- would turn "spec 1007" into a prose query, and a false negative only
# returns the fused ranking this module's tests already cover, while a false positive changes
# the order of an ordinary search. The cost is bounded: lexical-first demotes the vector
# ranking, it never discards it, so a prose query with a year in it still gets every chunk
# both methods found, with the keyword matches on top.


# ---- the lexical-first ranking, as a pure function ----


def test_a_chunk_both_methods_found_is_ranked_once_at_its_keyword_position():
    scores = _lexical_first_scores(["a", "b"], ["c", "b"])
    assert list(scores) == ["a", "b", "c"]
    assert scores == pytest.approx({"a": 1 / 61, "b": 1 / 62, "c": 1 / 63})


def test_lexical_first_keeps_the_rrf_scale():
    scores = _lexical_first_scores(["a"], ["b"])
    assert scores == pytest.approx({"a": 1 / (RRF_K + 1), "b": 1 / (RRF_K + 2)})


def test_lexical_first_of_nothing_is_empty():
    assert _lexical_first_scores([], []) == {}


# ---- the lexical-first ranking, over the corpus ----


def _as_search_sees_them(index, query, limit):
    """The two rankings ``search`` works from: the same call arguments, so the same tie order.

    BM25 scores are often tied across these near-identical reports, and a top-k selection need
    not break a tie the same way for a different k. Asking for exactly the number of candidates
    ``search`` asks for keeps the comparison about the ranking path and not about tie order.
    """
    candidates = max(limit * _OVERFETCH, _MIN_CANDIDATES)
    return (
        [chunk.chunk_id for chunk, _ in index.bm25(query, limit=candidates, sources=None)],
        [chunk.chunk_id for chunk, _ in index.vector(query, limit=candidates, sources=None)],
    )


def test_identifier_query_puts_the_referencing_section_first(retriever, near_identical_corpus):
    # Fusion passes this one too: "INS-1007" is matched by exactly one chunk, and one BM25 hit
    # wins on fusion as well. It records the headline behaviour; the two tests below are the
    # ones that tell the paths apart.
    hits = retriever.search("INS-1007")
    assert len(hits) == 10  # it is not first for want of competition
    assert (hits[0].uri, hits[0].section) == (INS_1007_URI, REFERENCE_SECTION)


def test_identifier_query_recovers_an_exact_match_that_fusion_demotes(
    retriever, index, near_identical_corpus
):
    # The work order number appears in one report and nowhere else, but "WO" appears in all
    # twenty, so BM25 returns the whole set with the exact match far out in front on score.
    query = "WO-5351"
    keyword, semantic = _as_search_sees_them(index, query, 10)
    assert index.get_chunk(keyword[0]).uri == INS_1007_URI

    # Fusion throws that away: rank is all it sees, so nineteen near-identical reports with a
    # better vector rank outvote the one report that actually carries the number.
    assert INS_1007_URI not in [index.get_chunk(c).uri for c in fuse([keyword, semantic])[:5]]
    assert retriever.search(query)[0].uri == INS_1007_URI


def test_identifier_query_is_ordered_keyword_first_then_the_vector_remainder(
    retriever, index, near_identical_corpus
):
    limit = 30
    keyword, _ = _as_search_sees_them(index, "CRN-212", limit)
    assert keyword, "BM25 has a relevance cutoff; with no keyword hits the rest is vacuous"
    hits = [hit.chunk_id for hit in retriever.search("CRN-212", limit=limit)]
    assert hits[: len(keyword)] == keyword
    assert len(hits) > len(keyword), "vector-only chunks are appended below the keyword hits"


def test_identifier_query_returns_each_chunk_once(retriever, index, near_identical_corpus):
    limit = 30
    keyword, semantic = _as_search_sees_them(index, "CRN-212", limit)
    assert set(keyword) & set(semantic), "without an overlap there is no duplicate to drop"
    hits = retriever.search("CRN-212", limit=limit)
    assert len({hit.chunk_id for hit in hits}) == len(hits)


def test_identifier_query_scores_are_rrf_scores_of_one_combined_ranking(
    retriever, near_identical_corpus
):
    hits = retriever.search("INS-1007")
    assert [hit.score for hit in hits] == pytest.approx(
        [1 / (RRF_K + rank) for rank in range(1, len(hits) + 1)]
    )


def test_prose_query_is_not_routed_to_the_lexical_first_path(retriever, near_identical_corpus):
    query = "what does the examination of the brakes and limit switches cover"
    assert looks_like_identifier(query) is False
    # Lexical-first scores one combined ranking, so 1/61 is the highest score it can award.
    # Anything above that can only come from a chunk that both methods ranked.
    assert retriever.search(query)[0].score > 1 / (RRF_K + 1)


def test_identifier_query_with_no_keyword_match_falls_back_to_the_vector_order(
    retriever, index, near_identical_corpus
):
    """The query is digits-first on purpose, and that is what keeps it out of the floor.

    This used to be asked with ``INS-9999``, which the relevance floor now vetoes -- see
    ``test_an_identifier_nothing_carries_is_vetoed_rather_than_answered_from_vectors`` below
    and ``tests/test_relevance_floor.py``. The ranking path still has to be measured, so the
    query here is one the two predicates read differently: ``looks_like_identifier`` is true
    because of the four-digit run, while ``reference_tokens`` names nothing, because digits
    before letters is a quantity rather than a reference. So it is routed lexical-first, has
    no keyword hit for BM25 to lead with, and no reference whose absence could veto it.
    """
    limit = 5
    query = "9999-INS"
    assert looks_like_identifier(query) is True
    assert reference_tokens(query) == [], "no reference named, so the floor cannot fire"
    keyword, semantic = _as_search_sees_them(index, query, limit)
    assert keyword == [], "an identifier nothing carries: BM25 really does cut it off"
    assert [hit.chunk_id for hit in retriever.search(query, limit=limit)] == semantic[:limit]


def test_an_identifier_nothing_carries_is_vetoed_rather_than_answered_from_vectors(
    retriever, index, near_identical_corpus
):
    """Ruling 14, on this corpus: ``INS-9999`` no longer returns twenty sibling reports.

    This is the behaviour change the relevance floor made here, recorded where the old
    behaviour was recorded. The premises matter: BM25 finds nothing, the vector leg finds
    ten passages regardless -- it is a thresholdless flat scan -- and those ten are what a
    model asked about a report that does not exist used to be handed.
    """
    keyword, semantic = _as_search_sees_them(index, "INS-9999", 5)
    assert keyword == []
    assert len(semantic) >= 5, "the vector leg would have answered, and did"

    outcome = retriever.search_outcome("INS-9999", limit=5)
    assert outcome.hits == []
    assert outcome.missing_references == ("INS-9999",)


# ---- the guards Task 6 added still hold on the identifier path ----


@pytest.mark.parametrize("query", ["", "   ", "\n\t"])
def test_empty_query_returns_empty(retriever, near_identical_corpus, query):
    assert retriever.search(query) == []


@pytest.mark.parametrize("limit", [0, -1])
def test_nonpositive_limit_returns_empty(retriever, near_identical_corpus, limit):
    assert retriever.search("INS-1007", limit=limit) == []


def test_identifier_query_honours_the_sources_filter(retriever, near_identical_corpus):
    assert retriever.search("INS-1007", sources=["nope"]) == []
    assert retriever.search("INS-1007", sources=[SOURCE_ID])[0].uri == INS_1007_URI
