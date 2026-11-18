"""Tests for hybrid (BM25 + vector) retrieval and reciprocal rank fusion.

The corpus is fictional site-maintenance report text. Chunk ids are hash-derived from
``doc_id`` and ``position``, so no fixture can choose them: an expected hit is identified
by its ``uri`` plus ``section``, which are authorable and equally precise.
"""

import pytest

from mcpify.config import Settings
from mcpify.index import DocumentIndex
from mcpify.models import Chunk
from mcpify.retriever import Retriever, fuse

APRIL_URI = "file:///reports/mr-2026-04.md"
MARCH_URI = "file:///reports/mr-2026-03.md"
WORK_ORDER_URI = "file:///work-orders/wo-4473.md"
HANDBOOK_URI = "file:///handbook/2026.md"
ARABIC_URI = "file:///reports/ar-2026-04.md"


def _doc(doc_id, title, uri, sections, *, source_id="site"):
    return [
        Chunk.make(
            doc_id=doc_id,
            source_id=source_id,
            title=title,
            section=section,
            text=text,
            uri=uri,
            position=position,
        )
        for position, (section, text) in enumerate(sections)
    ]


CORPUS = [
    *_doc(
        "mr-2026-04",
        "Site Maintenance Report - April 2026",
        APRIL_URI,
        [
            (
                "Summary",
                "This maintenance report covers the Northgate depot for the April service "
                "window. Crews completed fourteen scheduled tasks and logged three new defects "
                "against the asset register. Nothing here describes a real site: every asset "
                "tag, work order number and inspection reference below is fictional and exists "
                "only so that the retrieval tests have something to search.",
            ),
            (
                "Findings",
                "Inspection INS-1007 recorded a cracked weld on the north crane boom at the "
                "lower lattice joint. The crane was taken out of service the same afternoon and "
                "tagged pending a repair that the structural contractor will schedule for the "
                "next shutdown. Until the weld is replaced and re-tested, no lift above two "
                "tonnes may be planned from the north bay.",
            ),
            (
                "Heat policy",
                "Outdoor work is suspended whenever the measured heat index rises above "
                "thirty-eight degrees Celsius, and the shift supervisor must log the time the "
                "crews came off the yard. Below that threshold crews take a shaded rest break "
                "of fifteen minutes in every hour, drinking water is stationed at both gate "
                "houses, and anyone showing signs of heat strain is walked to the site clinic.",
            ),
            (
                "Scaffolding",
                "Every scaffold tower must be inspected by a competent person before the first "
                "shift of the day and after any alteration, with the inspection tag initialled "
                "at the access ladder. Two towers in the paint shop were re-tagged this month "
                "after a handrail was removed to move ducting, and the ducting contractor was "
                "reminded that only the scaffold crew may dismantle a guard rail.",
            ),
            (
                "Lighting",
                "The yard lighting survey found eleven fittings below the two hundred lux "
                "target along the eastern haul road, mostly where the lamp housings had "
                "clouded. Replacement LED units are on order and the electrical crew will fit "
                "them during the night window so that the haul road stays open to traffic "
                "through the working day.",
            ),
            (
                "Extinguishers",
                "All sixty-two portable extinguishers were weighed and pressure checked, and "
                "four dry powder units were condemned for corrosion at the base. Replacements "
                "are stored at the gate house until the wall brackets are refitted. The "
                "sprinkler riser was isolated for twenty minutes during the check and the "
                "isolation was signed back in by the duty engineer.",
            ),
        ],
    ),
    *_doc(
        "mr-2026-03",
        "Site Maintenance Report - March 2026",
        MARCH_URI,
        [
            (
                "Summary",
                "The March service window closed with two tasks carried forward into April, "
                "both of them waiting on parts. This report is the previous month's record and "
                "is kept only for comparison; the asset tags and reference numbers in it are "
                "fictional, as they are everywhere else in this corpus.",
            ),
            (
                "Findings",
                "Inspection INS-1012 noted surface rust on the handrails of the south walkway "
                "and a loose cover plate at pump pit four. Both items were closed within the "
                "month after the fabrication crew ground back the rust and refitted the plate "
                "with new fasteners, and a follow-up photograph was attached to each entry.",
            ),
            (
                "Spare parts",
                "Stock levels for pump seals, drive belts and filter cartridges were reviewed "
                "against the twelve month usage curve. Seal kits for the transfer pumps were "
                "increased from two to five because the single supplier quotes a nine week lead "
                "time, while belt stock was reduced since the depot now shares a store with the "
                "Westgate yard.",
            ),
        ],
    ),
    *_doc(
        "wo-4473",
        "Work Order WO-4473",
        WORK_ORDER_URI,
        [
            (
                "Scope",
                "Work order WO-4473 covers the replacement of the conveyor gearbox on line "
                "two, including removal of the old unit, alignment of the new drive and a two "
                "hour run-in under no load. The line must be isolated and locked off by the "
                "electrical crew before the mechanical crew begins any part of the work.",
            ),
            (
                "Materials",
                "Materials issued against this work order were one gearbox assembly, four "
                "mounting bolts of grade eight point eight, two litres of gear oil and a "
                "replacement coupling insert. The old gearbox is held in the quarantine bay "
                "for the supplier to collect and inspect under warranty.",
            ),
        ],
    ),
    *_doc(
        "hb-2026",
        "Staff Handbook 2026",
        HANDBOOK_URI,
        [
            (
                "Meals",
                "The canteen serves a cooked meal from eleven thirty until two and keeps a "
                "vegetarian option on the counter every day. Crews on the night window can "
                "order a packed meal by three in the afternoon, and the gate house holds "
                "anything collected late in the chilled cabinet until the end of the shift.",
            ),
            (
                "Parking",
                "Staff parking is on the gravel apron outside the east gate, and the two rows "
                "nearest the weighbridge are kept clear for delivery vehicles. Anyone needing "
                "a bay close to the office for medical reasons should ask the site "
                "administrator, who keeps three reserved spaces beside the main door.",
            ),
            (
                "Badges",
                "Photographic badges are issued at induction and must be worn above the waist "
                "at all times inside the fence line. A lost badge is reported to the gate "
                "house, which issues a numbered temporary pass valid for one day; three "
                "temporary passes in a month triggers a replacement badge charge.",
            ),
        ],
        source_id="handbook",
    ),
]

ARABIC_CORPUS = _doc(
    "ar-2026-04",
    "تقرير الصيانة - نيسان 2026",
    ARABIC_URI,
    [
        (
            "ملخص",
            "تقرير الصيانة الشهري لموقع بوابة الشمال يغطي أعمال الفحص والإصلاح التي نُفِّذت "
            "خلال نافذة الخدمة في شهر نيسان. أنجزت الفرق أربعة عشر عملاً مجدولاً وسجلت ثلاثة "
            "عيوب جديدة في سجل الأصول. جميع الأسماء وأرقام أوامر العمل ومراجع الفحص الواردة "
            "في هذا التقرير خيالية بالكامل ووُضعت لأغراض الاختبار فقط.",
        ),
        (
            "نتائج الفحص",
            "سجّل الفحص رقم INS-1007 وجود شرخ في لحام ذراع الرافعة الشمالية عند المفصل الشبكي "
            "السفلي. أُخرجت الرافعة من الخدمة في اليوم نفسه ووُضعت عليها بطاقة تحذير إلى أن "
            "يتولى مقاول الإنشاءات المعدنية إعادة اللحام واختباره. ولا يُسمح بأي عملية رفع "
            "تزيد على طنين من الساحة الشمالية قبل اكتمال الإصلاح.",
        ),
        (
            "سياسة الحرارة",
            "تُوقف الأعمال في الهواء الطلق عندما يتجاوز مؤشر الحرارة ثمانية وثلاثين درجة "
            "مئوية، ويجب على مشرف الوردية تدوين وقت انسحاب الفرق من الساحة. وتحت هذا الحد "
            "تأخذ الفرق راحة في الظل مدتها خمس عشرة دقيقة في كل ساعة، وتتوافر مياه الشرب عند "
            "بوابتي الدخول، ويُنقل أي عامل تظهر عليه علامات الإجهاد الحراري إلى عيادة الموقع.",
        ),
    ],
    source_id="site-ar",
)


def indexed_corpus_text(chunk_id):
    """The full text of a corpus chunk, for comparing a snippet against its source."""
    for chunk in (*CORPUS, *ARABIC_CORPUS):
        if chunk.chunk_id == chunk_id:
            return chunk.text
    raise KeyError(chunk_id)


@pytest.fixture
def settings(tmp_path, model_dir):
    return Settings(data_dir=tmp_path / "data", embedding_model_path=model_dir)


@pytest.fixture
def index(settings, embedder):
    return DocumentIndex(settings, embedder)


@pytest.fixture
def retriever(index):
    return Retriever(index)


@pytest.fixture
def indexed_corpus(index):
    index.upsert_chunks(CORPUS)
    return CORPUS


@pytest.fixture
def indexed_corpus_arabic(index):
    index.upsert_chunks(ARABIC_CORPUS)
    return ARABIC_CORPUS


# ---- the six tests from the task brief ----
# Per the controller ruling, the two literal-chunk_id assertions identify their expected hit
# by uri plus section instead; everything else is the brief's text verbatim.


def test_rrf_ranks_item_appearing_in_both_lists_first():
    assert fuse([["a", "b"], ["b", "c"]])[0] == "b"


def test_hybrid_returns_results_only_bm25_finds(retriever, indexed_corpus):
    assert any(
        h.uri == APRIL_URI and h.section == "Findings" for h in retriever.search("INS-1007")
    )


def test_hybrid_returns_results_only_vector_finds(retriever, indexed_corpus):
    assert any(
        h.uri == APRIL_URI and h.section == "Heat policy"
        for h in retriever.search("when does work stop in the heat")
    )


def test_results_are_capped_at_limit(retriever, indexed_corpus):
    assert len(retriever.search("report", limit=3)) <= 3


def test_snippet_is_populated_and_shorter_than_full_text(retriever, indexed_corpus):
    hit = retriever.search("report")[0]
    assert hit.snippet and len(hit.snippet) < len(indexed_corpus_text(hit.chunk_id))


def test_arabic_query_retrieves_arabic_chunk(retriever, indexed_corpus_arabic):
    assert retriever.search("تقرير الصيانة")


# ---- reciprocal rank fusion ----


def test_rrf_keeps_an_item_only_one_list_found():
    assert set(fuse([["a", "b"], ["b", "c"]])) == {"a", "b", "c"}


def test_rrf_ranks_a_single_list_hit_below_an_agreed_one():
    fused = fuse([["a", "b"], ["b", "c"]])
    assert fused.index("b") < fused.index("a")
    assert fused.index("b") < fused.index("c")


def test_rrf_scores_are_the_standard_sum_of_reciprocal_ranks():
    from mcpify.retriever import rrf_scores

    scores = rrf_scores([["a", "b"], ["b", "c"]], k=60)
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["a"] == pytest.approx(1 / 61)
    assert scores["c"] == pytest.approx(1 / 62)


def test_rrf_breaks_ties_by_first_appearance_so_order_is_reproducible():
    # "x" and "y" tie at rank 1 of their own list; the earlier list wins, every time.
    assert fuse([["x"], ["y"]]) == ["x", "y"]
    assert fuse([["y"], ["x"]]) == ["y", "x"]
    assert all(fuse([["x"], ["y"]]) == ["x", "y"] for _ in range(20))


def test_rrf_smaller_k_sharpens_the_top_rank():
    from mcpify.retriever import rrf_scores

    assert rrf_scores([["a"]], k=1)["a"] == pytest.approx(0.5)
    assert rrf_scores([["a"]], k=60)["a"] == pytest.approx(1 / 61)


def test_rrf_ignores_a_repeat_within_one_list():
    from mcpify.retriever import rrf_scores

    scores = rrf_scores([["a", "a"]], k=60)
    assert scores == pytest.approx({"a": 1 / 61})


def test_rrf_of_nothing_is_empty():
    assert fuse([]) == []
    assert fuse([[], []]) == []


def test_fuse_does_not_mutate_its_input():
    lists = [["a", "b"], ["b", "c"]]
    fuse(lists)
    assert lists == [["a", "b"], ["b", "c"]]


# ---- hybrid search behaviour ----


def test_identifier_query_is_ranked_by_the_keyword_side(retriever, index, indexed_corpus):
    # Vector search is a flat scan, so it returns the identifier's chunk too -- but second,
    # behind an unrelated one. BM25 is what puts it first, and fusion keeps it there.
    vector_top, _ = index.vector("INS-1007", limit=10, sources=None)[0]
    top = retriever.search("INS-1007")[0]
    assert (top.uri, top.section) == (APRIL_URI, "Findings")
    assert vector_top.chunk_id != top.chunk_id


def test_paraphrase_sharing_no_words_is_found_although_bm25_returns_nothing(
    retriever, index, indexed_corpus
):
    query = "maximum temperature allowed for labourers"
    assert index.bm25(query, limit=10, sources=None) == []
    top = retriever.search(query)[0]
    assert (top.uri, top.section) == (APRIL_URI, "Heat policy")


def test_hits_are_ordered_by_descending_fused_score(retriever, indexed_corpus):
    scores = [h.score for h in retriever.search("crane weld inspection")]
    assert len(scores) > 1
    assert scores == sorted(scores, reverse=True)


def test_score_is_the_fused_rrf_score_not_a_raw_method_score(retriever, indexed_corpus):
    top = retriever.search("INS-1007")[0]
    # Both methods at rank 1 is the ceiling; a raw BM25 or cosine score would not fit here.
    assert 0 < top.score <= 2 / 61


def test_hit_carries_the_chunk_identity(retriever, indexed_corpus):
    top = retriever.search("cracked weld on the crane boom")[0]
    source = next(c for c in indexed_corpus if c.chunk_id == top.chunk_id)
    assert (top.doc_id, top.source_id, top.title, top.section, top.uri) == (
        source.doc_id,
        source.source_id,
        source.title,
        source.section,
        source.uri,
    )


def test_no_duplicate_chunks_across_the_two_methods(retriever, indexed_corpus):
    hits = retriever.search("inspection report crane heat scaffold")
    assert len({h.chunk_id for h in hits}) == len(hits)


def test_sources_filter_is_passed_through(retriever, indexed_corpus):
    hits = retriever.search("meal parking badge", sources=["handbook"])
    assert hits
    assert all(h.source_id == "handbook" for h in hits)


def test_unknown_source_returns_nothing(retriever, indexed_corpus):
    assert retriever.search("report", sources=["nope"]) == []


def test_search_overfetches_more_candidates_than_the_limit(retriever, indexed_corpus, monkeypatch):
    seen = {}

    for method in ("bm25", "vector"):
        original = getattr(retriever._index, method)

        def spy(query, limit, sources, _method=method, _original=original):
            seen[_method] = limit
            return _original(query, limit, sources)

        monkeypatch.setattr(retriever._index, method, spy)

    retriever.search("report", limit=3)
    assert seen["bm25"] > 3 and seen["vector"] > 3


# ---- empty and cold states ----


def test_search_on_an_empty_index_returns_empty(retriever):
    assert retriever.search("anything at all") == []


@pytest.mark.parametrize("query", ["", "   ", "\n\t"])
def test_empty_query_returns_empty(retriever, indexed_corpus, query):
    assert retriever.search(query) == []


@pytest.mark.parametrize("limit", [0, -1])
def test_nonpositive_limit_returns_empty(retriever, indexed_corpus, limit):
    assert retriever.search("report", limit=limit) == []


@pytest.mark.parametrize("query", ['"(', "AND *", "x' OR '1'='1", "???"])
def test_odd_queries_never_raise(retriever, indexed_corpus, query):
    assert isinstance(retriever.search(query), list)


# ---- snippets ----


def test_snippet_is_a_window_around_the_matching_term(retriever, indexed_corpus):
    hits = retriever.search("thirty-eight degrees Celsius")
    hit = next(h for h in hits if h.section == "Heat policy")
    assert "thirty-eight degrees Celsius" in hit.snippet
    assert len(hit.snippet) < len(indexed_corpus_text(hit.chunk_id))


def test_snippet_window_is_not_just_the_opening_of_the_chunk(retriever, indexed_corpus):
    hits = retriever.search("quarantine bay warranty")
    hit = next(h for h in hits if h.section == "Materials")
    full = indexed_corpus_text(hit.chunk_id)
    assert "quarantine bay" in hit.snippet
    assert not full.startswith(hit.snippet.lstrip("… "))


def test_snippet_falls_back_to_the_opening_when_no_term_matches(retriever, indexed_corpus):
    # A pure vector hit: none of these words appear in any chunk.
    hits = retriever.search("photosynthesis chlorophyll phytoplankton")
    assert hits
    for hit in hits:
        full = indexed_corpus_text(hit.chunk_id)
        assert hit.snippet
        assert full.startswith(hit.snippet.rstrip("… ")[:60])


def test_snippet_does_not_split_a_word(retriever, indexed_corpus):
    for hit in retriever.search("inspection"):
        body = hit.snippet.strip("… ")
        full = indexed_corpus_text(hit.chunk_id)
        assert body in " ".join(full.split())


def test_arabic_snippet_is_readable(retriever, indexed_corpus_arabic):
    hit = next(h for h in retriever.search("سياسة الحرارة") if h.section == "سياسة الحرارة")
    assert "الحرارة" in hit.snippet
    assert "�" not in hit.snippet
    assert hit.snippet.strip("… ") in " ".join(indexed_corpus_text(hit.chunk_id).split())
