"""Tests for hybrid (BM25 + vector) retrieval and reciprocal rank fusion.

The corpus is fictional site-maintenance report text. Chunk ids are hash-derived from
``doc_id`` and ``position``, so no fixture can choose them: an expected hit is identified
by its ``uri`` plus ``section``, which are authorable and equally precise.
"""

import pytest

from mcpify.config import Settings
from mcpify.index import DocumentIndex
from mcpify.models import Chunk
from mcpify.retriever import (
    _SNIPPET_LEAD,
    _SNIPPET_WIDTH,
    Retriever,
    _best_anchor,
    fuse,
    snippet,
)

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


@pytest.fixture
def indexed_corpus_mixed(index):
    """English and Arabic in one index, so an Arabic query has English competition."""
    index.upsert_chunks([*CORPUS, *ARABIC_CORPUS])
    return [*CORPUS, *ARABIC_CORPUS]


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
    # behind an unrelated one. BM25 is what puts it first. Task 7 changed how it is kept there:
    # "INS-1007" is an identifier query, so the keyword ranking now leads outright rather than
    # being fused. The assertion holds either way; only the mechanism behind it moved.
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


# ---- Arabic survives the keyword path, not just the flat vector scan ----
# Vector search has no score threshold, so on an Arabic-only index every query returns every
# chunk and proves nothing. These two tests are the discriminating form.


def test_arabic_survives_bm25_tokenization(index, indexed_corpus_arabic):
    hits = index.bm25("تقرير الصيانة", limit=10, sources=None)
    assert hits
    top, _ = hits[0]
    assert (top.uri, top.section) == (ARABIC_URI, "ملخص")


def test_arabic_query_outranks_english_on_a_mixed_index(retriever, indexed_corpus_mixed):
    hits = retriever.search("تقرير الصيانة")
    # The index really does hold English chunks that could have won: without this, an
    # Arabic-only index would satisfy the assertion below for any query at all.
    assert any(h.uri != ARABIC_URI for h in hits)
    assert hits[0].uri == ARABIC_URI


# ---- snippet windowing, as a pure function ----

_FILLER = "lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod tempor "


def _planted(length, placements):
    """Filler text of ``length`` characters with each term planted at an exact offset."""
    chars = list((_FILLER * 40)[:length])
    for position, term in placements:
        chars[position - 1] = " "
        chars[position : position + len(term)] = term
        chars[position + len(term)] = " "
    return "".join(chars)


# One lone match, then two matches close together far from it.
CLUSTER_TEXT = _planted(600, [(100, "zebra"), (305, "yankee"), (330, "xray")])

# A fictional Japanese maintenance report: no spaces anywhere, identifier deep in the text.
JAPANESE_TEXT = (
    "北門整備工場の月次点検報告書である。四月の整備期間中に十四件の予定作業を完了し、"
    "資産台帳に三件の新規不具合を記録した。"
    "記載されている設備番号、作業指示番号、点検参照番号はすべて架空のものであり、"
    "検索機能の試験のためだけに用意されたものである。"
    "足場の組立および解体は有資格者の立会いのもとで行い、点検票への署名を各勤務の開始前に完了させること。"
    "照明設備の調査では東側運搬路の十一箇所が基準照度を下回っていたため、"
    "夜間の作業時間帯に交換を行う予定である。"
    "消火器は六十二本すべてについて重量と圧力を確認し、腐食が進んだ四本を廃棄した。"
    "点検番号INS-2048、北側クレーンのブーム下部の溶接部に亀裂が確認されたため、"
    "当該クレーンは同日中に使用停止とした。"
    "構造物請負業者による再溶接と再試験が完了するまで、"
    "北側区画から二トンを超える吊り上げ作業を計画してはならない。"
    "予備部品の在庫は十二箇月の使用実績に照らして見直し、"
    "移送ポンプの軸封キットを二組から五組に増やした。"
    "食堂は十一時三十分から十四時まで温かい食事を提供し、夜間勤務の職員には弁当を用意する。"
)


def _body(text):
    return text.strip("… ")


def test_snippet_anchors_on_the_densest_cluster_of_the_window_it_emits():
    lone = CLUSTER_TEXT.index("zebra")
    first = CLUSTER_TEXT.index("yankee")
    second = CLUSTER_TEXT.index("xray")
    # The pair falls inside a window measured from the lone match, but outside the window
    # actually emitted for it -- the two must be scored the same way or the anchor is wrong.
    assert first >= lone + _SNIPPET_WIDTH - _SNIPPET_LEAD
    assert second < lone + _SNIPPET_WIDTH

    got = snippet(CLUSTER_TEXT, "zebra yankee xray")
    assert "yankee" in got and "xray" in got


@pytest.mark.parametrize(
    ("text", "query"),
    [
        (CLUSTER_TEXT, "zebra yankee xray"),
        (CLUSTER_TEXT, "nothing matches here"),
        (JAPANESE_TEXT, "INS-2048"),
        (JAPANESE_TEXT, "該当なし"),
    ],
)
def test_snippet_never_exceeds_the_window_width(text, query):
    assert len(_body(snippet(text, query))) <= _SNIPPET_WIDTH


def test_space_free_script_snippet_is_bounded_and_anchored_on_the_match():
    assert " " not in JAPANESE_TEXT  # no word boundaries to back up to
    got = snippet(JAPANESE_TEXT, "INS-2048")
    assert "INS-2048" in got
    assert len(_body(got)) <= _SNIPPET_WIDTH
    assert not JAPANESE_TEXT.startswith(_body(got)[:40])  # not collapsed onto the opening


# ---- anchoring cost ----


def _reference_best_anchor(spans, width, lead):
    """The original O(spans^2) anchor search, kept as the definition of the right answer.

    Scoring and tie-breaking are the behaviour, not an implementation detail: the first span
    with the highest distinct-term count wins, and ``snippet``'s output for every corpus
    chunk depends on it. A faster search has to agree with this one on every input.
    """
    best_position, best_count = spans[0][0], -1
    for position, _ in spans:
        window_start = max(0, position - lead)
        covered = {term for p, term in spans if window_start <= p < window_start + width}
        if len(covered) > best_count:
            best_position, best_count = position, len(covered)
    return best_position


@pytest.mark.parametrize("seed", range(40))
def test_the_anchor_search_agrees_with_the_quadratic_definition(seed):
    import random

    rng = random.Random(seed)
    vocabulary = [f"t{i}" for i in range(rng.randint(1, 6))]
    positions = sorted(rng.randrange(0, rng.choice([200, 1200, 20000])) for _ in range(
        rng.randint(1, 60)
    ))
    spans = [(position, rng.choice(vocabulary)) for position in positions]
    expected = _reference_best_anchor(spans, _SNIPPET_WIDTH, _SNIPPET_LEAD)
    assert _best_anchor(spans, _SNIPPET_WIDTH, _SNIPPET_LEAD) == expected


def test_the_anchor_search_agrees_on_the_shapes_that_break_a_sliding_window():
    """Hand-picked rather than random: the degenerate inputs a two-pointer scan gets wrong.

    Every span at one position; spans at position 0 where ``position - lead`` clamps; a
    window-sized gap exactly on the boundary; and one span, where the loop runs once.
    """
    width, lead = _SNIPPET_WIDTH, _SNIPPET_LEAD
    cases = [
        [(0, "a")],
        [(0, "a"), (0, "b"), (0, "c")],
        [(5, "a"), (5, "a"), (5, "b")],
        [(0, "a"), (lead, "b"), (lead + width - 1, "c"), (lead + width, "d")],
        [(10, "a"), (10 + width, "b"), (10 + 2 * width, "c")],
        [(0, "a"), (1, "a"), (2, "a"), (3, "a")],
        [(1000, "z"), (1000 + lead, "y")],
    ]
    for spans in cases:
        assert _best_anchor(spans, width, lead) == _reference_best_anchor(spans, width, lead), spans


def test_anchoring_many_matches_is_linear_rather_than_quadratic():
    """Mutation this catches: restoring the inner ``{term for p, term in spans ...}`` pass,
    which rebuilt a set over every span for every span.

    Measured on the shipped code: 2.36 ms at 256 spans, 32.8 ms at 1,024, 496 ms at 4,096
    and 2,059 ms at 8,192 -- a clean n^2, each doubling quadrupling the time. It is reachable
    without an adversarial document: a 2,000-character chunk of short tokens against a query
    naming most of them gives 667 spans, about 17 ms per hit and 162 ms per ten-hit search,
    and "find passages like this one" with a pasted paragraph is an ordinary RAG pattern.

    The bound is absolute and generous on purpose, like the guardrails suite's: the linear
    version runs this in single-digit milliseconds, so there is a ~100x margin for slower
    CI hardware, while the quadratic version is several seconds and fails outright.
    """
    import time

    spans = [(i * 8, f"t{i % 64}") for i in range(8192)]
    _best_anchor(spans[:16], _SNIPPET_WIDTH, _SNIPPET_LEAD)  # warm
    start = time.perf_counter()
    _best_anchor(spans, _SNIPPET_WIDTH, _SNIPPET_LEAD)
    elapsed = time.perf_counter() - start
    assert elapsed < 0.5, f"{len(spans)} spans took {elapsed * 1000:.0f} ms"


def test_every_corpus_snippet_respects_the_width_bound(retriever, indexed_corpus):
    for query in ("report", "INS-1007", "thirty-eight degrees Celsius", "gearbox warranty"):
        for hit in retriever.search(query):
            assert len(_body(hit.snippet)) <= _SNIPPET_WIDTH
