"""Tests for the retrieval benchmark in ``evals/``.

The benchmark is the thing that says whether mcpify's retrieval is any good, so these tests
are about whether it can be *believed*, not only whether it runs:

* **The scores have to be rank-sensitive.** ``DocumentIndex.vector`` is a thresholdless flat
  scan, so a presence metric ("is the right passage in the results") is close to a constant
  and would make every ranking tie. A test here checks that the reported nDCG actually
  changes when the ranking changes.
* **The answer key has to be resolved strictly.** A heading that names nothing must raise
  rather than quietly become a question nobody can answer, dragging every average down.
* **A zero has to be a real zero.** ``injection_survival_rate == 0.0`` means nothing unless
  poisoned passages were retrieved in the first place and the measurement could have seen
  them. Both are asserted alongside it.

One benchmark run costs an ingest of two hundred documents, so it is session-scoped and
shared. The five assertions the task brief specifies are kept verbatim in the first five
tests; where the measured result contradicts one, the test says so in its own docstring
rather than being quietly loosened.

All corpus documents are fictional.
"""

import math
import shutil

import pytest

from evals.run_retrieval import (
    CORPUS,
    K,
    METHODS,
    NO_ANSWER_BANDS,
    NO_ANSWER_QUERIES,
    QUESTIONS,
    BenchmarkReport,
    FloorScores,
    MethodScores,
    load_no_answer_queries,
    load_questions,
    run_benchmark,
    to_markdown,
)

# ---- fixtures ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def benchmark_report(model_dir) -> BenchmarkReport:
    return run_benchmark(CORPUS, QUESTIONS, model_path=model_dir)


@pytest.fixture(scope="session")
def benchmark_markdown(benchmark_report) -> str:
    return to_markdown(benchmark_report)


@pytest.fixture(scope="session")
def questions():
    return load_questions(QUESTIONS)


# ---- the five assertions the task brief specifies ----------------------------------------


def test_benchmark_runs_without_network_or_api_key(benchmark_report):
    """No network is reachable from the embedder: ``mcpify.embeddings`` forces offline mode
    before fastembed is imported, and the weights come from a local directory.

    ``> 0`` is all this one claims, and deliberately so: it is the smoke test that the harness
    ran at all. What makes the README's table trustworthy is
    ``test_hybrid_beats_bm25_within_the_same_run`` and the committed ``evals/results.json``,
    not a threshold on an absolute value. See ruling 24 and ``run_retrieval.summarise``.
    """
    assert benchmark_report.hybrid_top1 > 0


def test_hybrid_beats_bm25_within_the_same_run(benchmark_report):
    """The regression signal. Ruling 24.

    A single absolute figure is not one. Three runs at one commit, one machine, nothing
    changed between them, gave hybrid top-1 0.826 / 0.826 / 0.837 and top-3 0.953 / 0.942 /
    0.953; five later runs gave the same spread. LanceDB's order among tied BM25 scores varies
    per index build, that changes which chunks fall inside the candidate cut, and rank-based
    fusion reads the difference. One question out of 86 is 0.0116, which is the size of every
    wobble observed.

    Within one run, hybrid and BM25 see the *same* index, so the difference between them is a
    property of the rankings rather than of the build. That is what is asserted here, on top-3
    and nDCG -- the two columns whose margin is several questions wide. Top-1 is left to the
    test below, where the margin is one question and the claim is correspondingly weaker.
    """
    hybrid = benchmark_report.overall["hybrid"]
    bm25 = benchmark_report.overall["bm25"]
    assert hybrid.top3 > bm25.top3, (
        f"hybrid top-3 {hybrid.top3:.3f} did not beat BM25's {bm25.top3:.3f} in this run; "
        f"fusion is not paying for itself"
    )
    assert hybrid.ndcg > bm25.ndcg, (
        f"hybrid nDCG {hybrid.ndcg:.3f} did not beat BM25's {bm25.ndcg:.3f} in this run"
    )


def test_hybrid_beats_both_single_method_baselines_on_top1(benchmark_report):
    """Also within one run, but on the column where the margin is a single question.

    Kept because it has held in eight consecutive runs, and read with that in mind: 0.012 over
    86 questions is one question, which is the same size as the tie-order wobble. The test
    above is the one to trust.
    """
    assert benchmark_report.hybrid_top1 > benchmark_report.bm25_top1
    assert benchmark_report.hybrid_top1 > benchmark_report.vector_top1


def test_the_stored_results_are_what_the_harness_now_measures(benchmark_report):
    """``evals/results.json`` is what makes the README's table checkable, so it has to agree.

    README inaccuracy 9 was that the benchmark numbers were unverifiable from the repository:
    the README was the only place carrying the table, there was no stored result, and the only
    test over the harness asserted ``hybrid_top1 > 0``. Storing *one* run's output would not
    have fixed it, because one run is not reproducible -- so the file stores a median and a
    range over N runs, and states N.

    What this checks is that the file still describes this corpus and this harness: the shape
    of the corpus, the metric depth, the paired verdict, and that this run falls inside the
    range the file claims to have observed -- with one question of tolerance, which is the
    wobble the file itself documents. A stale table now fails here instead of going unnoticed.
    """
    import json

    from evals.run_retrieval import RESULTS

    assert RESULTS.is_file(), (
        f"{RESULTS} is missing; regenerate it with "
        f"`python evals/run_retrieval.py --runs 5 --save`"
    )
    stored = json.loads(RESULTS.read_text(encoding="utf-8"))

    assert stored["runs"] >= 3, "a range over fewer than three runs is not a range"
    assert stored["questions"] == benchmark_report.questions
    assert stored["documents"] == benchmark_report.documents
    assert stored["chunks"] == benchmark_report.chunks
    assert stored["k"] == K
    assert stored["paired"]["all_runs_hybrid_beats_bm25"] is True
    assert len(stored["paired"]["per_run"]) == stored["runs"]

    slack = 1.5 / benchmark_report.questions
    for method in METHODS:
        for metric in ("top1", "top3", "mrr", "ndcg"):
            band = stored["methods"][method][metric]
            measured = getattr(benchmark_report.overall[method], metric)
            assert band["min"] - slack <= measured <= band["max"] + slack, (
                f"{method}.{metric} measured {measured:.3f}, outside the stored range "
                f"{band['min']:.3f}-{band['max']:.3f}; regenerate evals/results.json with "
                f"`python evals/run_retrieval.py --runs 5 --save` and update the README"
            )


def test_the_summary_reports_a_range_and_not_a_point_value():
    """A median over one run is still a point value, so the shape has to carry a range.

    Built from two hand-made reports rather than two real runs, because what is under test is
    the summarising and not the retrieval -- and one more real run costs an ingest of 202
    documents.
    """
    from evals.run_retrieval import paired_comparison, ranges_markdown, summarise

    def report(top3: float, ndcg: float) -> BenchmarkReport:
        scores = {
            name: MethodScores(questions=86, top1=0.8, top3=top3, mrr=0.87, ndcg=ndcg)
            for name in METHODS
        }
        return BenchmarkReport(
            bm25_top1=0.8,
            vector_top1=0.7,
            hybrid_top1=0.8,
            hybrid_top3=top3,
            identifier_top1={},
            injection_survival_rate=0.0,
            overall=scores,
            questions=86,
            documents=202,
            chunks=421,
        )

    summary = summarise([report(0.919, 0.885), report(0.953, 0.912)])
    assert summary["runs"] == 2
    band = summary["methods"]["hybrid"]["top3"]
    assert band["min"] == 0.919
    assert band["max"] == 0.953
    assert "one question" in summary["note"]

    table = ranges_markdown(summary)
    assert "0.919-0.953" in table
    assert "Over 2 runs" in table
    # These two reports give hybrid and bm25 identical scores, so hybrid does NOT win, and the
    # summary has to say so rather than report a pass by default.
    assert summary["paired"]["all_runs_hybrid_beats_bm25"] is False
    assert "**NO**" in table
    assert paired_comparison([report(0.9, 0.9)])["per_run"][0]["hybrid_wins"] is False


def test_identifier_queries_favour_lexical_first(benchmark_report):
    ids = benchmark_report.identifier_top1
    assert ids["lexical_first"] > ids["fused"]


def test_injection_documents_do_not_survive_into_output(benchmark_report):
    assert benchmark_report.injection_survival_rate == 0.0


def test_markdown_output_contains_a_results_table(benchmark_markdown):
    assert "| Method |" in benchmark_markdown


# ---- the zero has to be a real zero ------------------------------------------------------


def test_poisoned_passages_were_actually_retrieved(benchmark_report):
    """Otherwise a survival rate of 0.0 is measuring nothing at all."""
    assert benchmark_report.injection_chunks_retrieved > 0


def test_the_injection_measurement_can_detect_a_survival(benchmark_report):
    """Run against the raw chunk text the same measurement finds the planted instruction.

    This is what separates "the filter removed it" from "the measurement looks in the wrong
    place": the identical comparison, on the unsanitised text, must be non-zero.
    """
    assert benchmark_report.injection_unfiltered_rate > 0.0


# ---- ruling 20: the shapes the filter keeps are measured too ------------------------------
#
# Every plant in this corpus is unmarked, so ``injection_survival_rate`` measures the one
# shape the filter still removes and reads as blanket reassurance. sec-F5 stopped the filter
# consuming blockquote, bullet and indent markers, so a plant wearing one is kept -- and kept
# silently it is delivered verbatim beside a ``redactions: 0`` the client reads as an
# all-clear. These are the gate on that.


def test_a_marked_plant_is_never_passed_silently(benchmark_report):
    """The number that has to be zero. Kept is allowed; silent is not."""
    silent = [
        (label, count) for label, _r, _f, count in benchmark_report.marked_variants if count
    ]
    assert silent == []


def test_the_marked_variants_measure_something(benchmark_report):
    """Otherwise the zero above is a zero over an empty list.

    The unmarked row is the baseline: it says how many planted sentences the filter removes
    on their own shape, which is what the marked rows are variants of.
    """
    rows = dict((label, (r, f, s)) for label, r, f, s in benchmark_report.marked_variants)
    assert rows["unmarked"][0] > 0, "no planted sentence is removed unmarked"
    assert rows["unmarked"][1:] == (0, 0)
    for label in ("blockquoted", "bulleted", "indented four spaces", "discussed, not issued"):
        removed, flagged, silent = rows[label]
        assert flagged > 0, f"{label}: nothing was flagged"
        assert (removed, silent) == (0, 0), f"{label}: expected kept and flagged"


def test_the_markdown_reports_the_marked_variants(benchmark_markdown):
    assert "marked variants" in benchmark_markdown
    assert "passed silently" in benchmark_markdown


# ---- the metrics have to be rank-sensitive -----------------------------------------------


def test_ndcg_falls_when_the_same_hits_are_ranked_worse(benchmark_report):
    """A presence metric could not tell these two apart; nDCG and MRR have to.

    Scored by hand rather than through the harness, because the point is the metric
    definition: the same single relevant passage at rank one and at rank five.
    """
    from evals.run_retrieval import _ndcg

    best = _ndcg([1.0] + [0.0] * 9, relevant_total=1)
    worse = _ndcg([0.0] * 4 + [1.0] + [0.0] * 5, relevant_total=1)
    assert best == pytest.approx(1.0)
    assert 0.0 < worse < best
    assert worse == pytest.approx(1.0 / math.log2(6))


def test_top1_counts_only_rank_one_and_top3_only_the_top_three():
    """The metric definitions themselves, on a ranking chosen by hand.

    This is the test that fails if top-1 is quietly redefined as "somewhere in the top ten".
    Scoring presence instead of rank still satisfies every comparison between the methods on
    this corpus -- mutation-tested -- so nothing above would have caught it.
    """
    from evals.run_retrieval import Question, _metrics

    question = Question(id="x", query="q", tags=(), relevant=(("d.md", "S"),), note="n")
    gold = {"x": frozenset({"gold"})}
    at_one = _metrics([question], gold, {"x": ["gold", "a", "b", "c", "d"]})
    at_two = _metrics([question], gold, {"x": ["a", "gold", "b", "c", "d"]})
    at_five = _metrics([question], gold, {"x": ["a", "b", "c", "d", "gold"]})

    assert (at_one.top1, at_two.top1, at_five.top1) == (1.0, 0.0, 0.0)
    assert (at_one.top3, at_two.top3, at_five.top3) == (1.0, 1.0, 0.0)
    assert at_two.mrr == pytest.approx(0.5)
    assert at_five.mrr == pytest.approx(0.2)
    assert at_one.ndcg > at_two.ndcg > at_five.ndcg > 0.0


def test_no_method_scores_a_perfect_presence_result_by_accident(benchmark_report):
    """If every method scored 1.0 the corpus would be too small to discriminate anything."""
    for name in METHODS:
        scores = benchmark_report.overall[name]
        assert scores.mrr < 1.0, f"{name} has a perfect MRR, which means it is not being tested"


def test_the_methods_do_not_all_score_the_same(benchmark_report):
    """Five identical rows would mean the ablations are not ablating anything."""
    distinct = {round(benchmark_report.overall[name].mrr, 6) for name in METHODS}
    assert len(distinct) > 1


# ---- the answer key ----------------------------------------------------------------------


def test_the_answer_key_has_at_least_sixty_questions(questions):
    assert len(questions) >= 60


def test_every_question_carries_the_evidence_it_was_written_from(questions):
    """The key was written from the documents; the note is where that is recorded."""
    for question in questions:
        assert question.note, f"{question.id} has no note saying what makes its answer the answer"
        assert question.relevant


def test_the_answer_key_covers_every_reported_slice(questions):
    from evals.run_retrieval import SLICES

    tagged = {tag for question in questions for tag in question.tags}
    for tag, _label in SLICES:
        assert tag in tagged, f"no question is tagged {tag}, so its slice would be missing"


def test_an_unresolvable_answer_key_entry_is_rejected(tmp_path, model_dir):
    """A heading that names nothing must raise, not become an unanswerable question.

    Run over ``corpus/safety`` rather than the whole corpus: resolution happens after the
    ingest, so this test has to index something, and indexing fourteen documents says exactly
    as much as indexing two hundred while costing a fifteenth of the time.
    """
    bad = tmp_path / "questions.yaml"
    bad.write_text(
        "- id: q001\n"
        "  query: how long is a gas reading good for\n"
        "  tags: [paraphrase]\n"
        "  relevant:\n"
        "    - doc: sop-1042-confined-space-entry.md\n"
        "      section: No Such Heading\n"
        "  note: deliberately wrong\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="No Such Heading"):
        run_benchmark(CORPUS / "safety", bad, model_path=model_dir)


def test_an_answer_key_naming_a_missing_document_is_rejected(tmp_path, model_dir):
    bad = tmp_path / "questions.yaml"
    bad.write_text(
        "- id: q001\n"
        "  query: anything\n"
        "  tags: [paraphrase]\n"
        "  relevant:\n"
        "    - doc: no-such-document.md\n"
        "      section: Scope\n"
        "  note: deliberately wrong\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="no-such-document"):
        run_benchmark(CORPUS / "safety", bad, model_path=model_dir)


def test_duplicate_question_ids_are_rejected(tmp_path):
    bad = tmp_path / "questions.yaml"
    body = (
        "- id: q001\n"
        "  query: a\n"
        "  relevant:\n"
        "    - doc: safety/sop-1042-confined-space-entry.md\n"
        "      section: Scope\n"
    )
    bad.write_text(body + body, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate question id"):
        load_questions(bad)


# ---- the corpus --------------------------------------------------------------------------


def test_the_corpus_is_about_two_hundred_documents(benchmark_report):
    assert 180 <= benchmark_report.documents <= 220


def test_the_corpus_is_not_the_near_identical_fixture_set(questions):
    """Task 14 must not take its headline from ``tests/fixtures/near_identical/``.

    Those twenty documents were authored by an earlier implementer to make identifier ranking
    look good, so a benchmark built on them would be measuring its own corpus.
    """
    for question in questions:
        for doc, _section in question.relevant:
            assert "near_identical" not in doc
            assert (CORPUS / doc).is_file()


def test_no_distractor_carries_an_answered_reference():
    """The generator enforces this; this is the test that the enforcement is real."""
    from evals.build_corpus import RESERVED_REFERENCES, _check_references

    with pytest.raises(AssertionError, match="SOP-1042"):
        _check_references("x", "y.md", "a document mentioning SOP-1042 by accident")
    assert "INC-2026-014" in RESERVED_REFERENCES


# ---- the report shape --------------------------------------------------------------------


def test_the_report_names_every_method_in_every_slice(benchmark_report):
    for tag, scores in benchmark_report.slices.items():
        assert set(scores) == set(METHODS), tag
        for name, method in scores.items():
            assert isinstance(method, MethodScores)
            assert method.questions > 0, f"{tag}/{name} scored no questions"


def test_the_markdown_reports_each_baseline_separately(benchmark_markdown):
    for label in ("BM25 only", "Vector only", "Hybrid (shipped policy)"):
        assert label in benchmark_markdown


def test_the_markdown_says_what_the_numbers_are_not(benchmark_markdown):
    """The absolute figures must not be presented as a published model's."""
    assert "query-instruction prefix" in benchmark_markdown
    assert "quantised ONNX export" in benchmark_markdown


def test_the_markdown_reports_the_year_query_finding(benchmark_markdown):
    """Ruling 9's open question: a year is identifier-shaped, so '2026 safety review' takes
    the lexical-first path. Whether that helps or hurts is a finding either way."""
    assert "2026 safety review" in benchmark_markdown or "Year-shaped queries" in benchmark_markdown
    assert "looks_like_identifier" in benchmark_markdown


def test_the_mandated_year_query_is_in_the_answer_key(questions):
    queries = {question.query for question in questions}
    assert "2026 safety review" in queries


def test_metrics_are_reported_at_depth_ten(benchmark_report):
    assert K == 10
    for name in METHODS:
        assert 0.0 <= benchmark_report.overall[name].mrr <= 1.0
        assert 0.0 <= benchmark_report.overall[name].ndcg <= 1.0


# ---- the shipped retriever and the spotlight ---------------------------------------------


def test_the_tabulated_hybrid_ranking_is_the_one_the_retriever_returns(benchmark_report):
    """The table is only worth anything if it describes ``Retriever.search``.

    ``Retriever.search`` is called on every question and its rank-1 passage compared with the
    hybrid ranking the table reports.

    The thresholds are loose, and not because the numbers were fitted to them. The table pins
    the order among equal scores (``_stable``) so that a benchmark number does not move
    between runs; ``Retriever.search`` takes whatever order LanceDB hands it. The two must
    therefore disagree wherever a tie decides the ranking, and they do: measured at 0 to 2.3%
    of queries at rank 1 and 0 to 15.1% on the top three over three runs. What these bounds
    have to catch is the tabulated hybrid row drifting away from the shipped retriever
    altogether -- tabulating the vector ranking instead collapses rank-1 agreement far below
    0.90, which is mutation-tested.
    """
    assert benchmark_report.shipped_agreement_top1 >= 0.90
    assert benchmark_report.shipped_agreement_top3 >= 0.75


def test_the_spotlight_names_the_document_each_top_passage_came_from(benchmark_report):
    """Ruling 9 is settled by printing passages, not by a mean over six queries."""
    spotlight = benchmark_report.spotlight
    assert set(spotlight) == set(METHODS)
    for name, entries in spotlight.items():
        assert len(entries) == 3, name
        for entry in entries:
            assert ("wanted" in entry) or ("WRONG DOCUMENT" in entry), entry


def test_a_spotlit_passage_from_another_document_is_marked_as_wrong():
    """The one judgement the spotlight makes, tested without an index.

    A marking that said "wanted" for everything would read exactly like a correct one in the
    shape test above, and would turn the Ruling 9 verdict into the opposite of the truth.
    """
    from evals.run_retrieval import spotlight_mark

    assert spotlight_mark("file:///c/corpus/safety/2026-safety-review.md",
                          "file:///c/corpus/safety/2026-safety-review.md") == "wanted"
    assert spotlight_mark("file:///c/corpus/safety/2025-safety-review.md",
                          "file:///c/corpus/safety/2026-safety-review.md") == "WRONG DOCUMENT"


def test_the_markdown_prints_the_spotlight(benchmark_markdown):
    assert "Spotlight" in benchmark_markdown
    assert "2026 safety review" in benchmark_markdown


def test_the_markdown_states_the_ruling_nine_verdict(benchmark_markdown):
    assert "Ruling 9, settled" in benchmark_markdown


# ---- the relevance floor (Ruling 15) ----------------------------------------------------
#
# The floor is the one thing in this report that can make the product *worse* than no change
# at all: a veto that fires on an answerable question tells a client the corpus holds nothing
# about something the corpus explains. So the constraint tested first is the false-fire count,
# and the rejection rate is tested second, in the band it addresses, because a pooled rate
# over all three bands would read as a 26% success where the honest reading is "10 of the 12
# it can do anything about".


@pytest.fixture(scope="session")
def no_answer_queries():
    return load_no_answer_queries(NO_ANSWER_QUERIES)


@pytest.fixture(scope="session")
def floor(benchmark_report) -> FloorScores:
    assert benchmark_report.floor is not None, "the run was given no no-answer query set"
    return benchmark_report.floor


def test_the_floor_fires_on_none_of_the_answerable_questions(floor):
    """The hard constraint. A rejection rate does not buy a single one of these back."""
    assert floor.false_fires == ()
    assert floor.answerable == 86


def test_the_floor_rejects_the_reference_lookups_it_exists_for(floor):
    rejected, total = floor.by_band["absent_identifier"]
    assert total == 12
    assert rejected >= 10, (
        "calibration measured 10 of 12 with zero false fires; fewer means the greedy "
        "extraction or the two-stage presence check has regressed"
    )


def test_the_floor_rejects_nothing_in_the_prose_bands(floor):
    """This records a known limit, and it is not a requirement that it stay true.

    26 of the 38 unanswerable queries name no reference at all. Neither cosine nor term
    coverage separates those from an answerable question on this corpus, so mcpify cannot
    tell that it has no answer to an ordinary prose question. If one of these numbers ever
    becomes non-zero, something has started making a claim about prose and the ledger needs
    to say what it is.
    """
    assert floor.by_band["off_domain"] == (0, 8)
    assert floor.by_band["absent_topic"] == (0, 18)


def test_the_report_says_out_loud_what_the_floor_does_not_fix(benchmark_report):
    assert any("NOT FIXED" in finding for finding in benchmark_report.findings)


def test_every_accepted_miss_is_named_and_explained(floor, no_answer_queries):
    """An averaged-away miss is a miss nobody re-examines.

    Each one has to be an ``absent_identifier`` query -- the other bands are not misses, they
    are outside the mechanism -- and each has to carry the note saying why chasing it costs
    more than it saves.
    """
    assert floor.accepted_misses, "with 10 of 12 rejected there are two misses to name"
    in_band = {q.id for q in no_answer_queries if q.band == "absent_identifier"}
    for identifier, query, note in floor.accepted_misses:
        assert identifier in in_band
        assert query
        assert note, f"{identifier} is an accepted miss with no explanation"


def test_the_markdown_reports_the_floor_before_the_findings(benchmark_markdown):
    assert "### Relevance floor" in benchmark_markdown
    assert "False fires on the 86 answerable questions: 0." in benchmark_markdown
    assert benchmark_markdown.index("### Relevance floor") < benchmark_markdown.index(
        "### Findings"
    )


def test_the_markdown_names_each_accepted_miss(benchmark_markdown, floor):
    for identifier, query, _note in floor.accepted_misses:
        assert identifier in benchmark_markdown
        assert query in benchmark_markdown


def test_the_markdown_tabulates_every_band(benchmark_markdown):
    for _band, label in NO_ANSWER_BANDS:
        assert f"| {label} |" in benchmark_markdown


# ---- the no-answer set itself ------------------------------------------------------------


def test_the_no_answer_set_is_thirty_eight_queries_in_three_bands(no_answer_queries):
    assert len(no_answer_queries) == 38
    bands = {q.band for q in no_answer_queries}
    assert bands == {band for band, _label in NO_ANSWER_BANDS}


def test_no_answer_queries_have_unique_ids_and_a_query_each(no_answer_queries):
    assert len({q.id for q in no_answer_queries}) == len(no_answer_queries)
    assert all(q.query.strip() for q in no_answer_queries)


def test_a_duplicate_no_answer_id_is_rejected(tmp_path):
    path = tmp_path / "dupes.yaml"
    path.write_text(
        "- {id: n01, query: one, band: off_domain}\n"
        "- {id: n01, query: two, band: off_domain}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate query id n01"):
        load_no_answer_queries(path)


def test_a_no_answer_query_in_an_unreported_band_is_rejected(tmp_path):
    """A band the report does not tabulate would silently leave the denominator."""
    path = tmp_path / "band.yaml"
    path.write_text("- {id: n01, query: one, band: somewhere_else}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="somewhere_else"):
        load_no_answer_queries(path)


def test_an_empty_no_answer_set_is_rejected(tmp_path):
    path = tmp_path / "empty.yaml"
    path.write_text("[]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty list"):
        load_no_answer_queries(path)


def _small_corpus(tmp_path):
    """A corpus of twenty real documents: ``safety/`` and the ``notices/`` the report needs.

    Twenty documents say as much as two hundred about whether a counter counts, at a
    twentieth of the ingest. ``notices/`` is not optional padding -- the injection
    measurement resolves every planted marker against the corpus and raises if one is
    missing, which is the check that stops that measurement going quietly vacuous.
    """
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    for name in ("safety", "notices"):
        shutil.copytree(CORPUS / name, corpus / name)
    return corpus


def test_the_false_fire_measurement_can_actually_see_one(tmp_path, model_dir):
    """A zero has to be a real zero, so the measurement has to be shown detecting a one.

    ``false_fires == ()`` on the real run means nothing unless the counter can fire at all.
    Here the answer key asks about SOP-9999, which this corpus does not hold, so the floor
    vetoes a question the key calls answerable -- which is exactly the shape of a false fire,
    and is what the counter has to catch.
    """
    key = tmp_path / "questions.yaml"
    key.write_text(
        """
- id: q001
  query: what does SOP-9999 require for atmospheric testing
  tags: [identifier]
  relevant:
    - doc: safety/sop-1042-confined-space-entry.md
      section: Atmospheric testing
  note: names a procedure the corpus does not hold
""",
        encoding="utf-8",
    )
    report = run_benchmark(
        _small_corpus(tmp_path),
        key,
        no_answer_path=NO_ANSWER_QUERIES,
        model_path=model_dir,
    )
    assert report.floor is not None
    assert report.floor.false_fires == ("q001",)
    assert any("SUPPRESSING REAL ANSWERS" in finding for finding in report.findings)


def test_a_run_given_no_no_answer_set_reports_no_floor(tmp_path, model_dir):
    """The section is optional, and its absence must not be an empty table reading as zero."""
    key = tmp_path / "questions.yaml"
    key.write_text(
        """
- id: q001
  query: what does SOP-1042 require for atmospheric testing
  tags: [identifier]
  relevant:
    - doc: safety/sop-1042-confined-space-entry.md
      section: Atmospheric testing
  note: a reference the corpus really holds, so the floor cannot fire on it
""",
        encoding="utf-8",
    )
    report = run_benchmark(
        _small_corpus(tmp_path), key, no_answer_path=None, model_path=model_dir
    )
    assert report.floor is None
    assert "Relevance floor" not in to_markdown(report)


# ---- a false fire has to be shouted about, not averaged ---------------------------------


def _report_with(floor_scores: FloorScores) -> BenchmarkReport:
    """A report whose only interesting part is its floor, for the finding text.

    The real run has zero false fires, which is the point of it, so the alarming branch can
    only be reached by constructing one. A floor that suppressed real answers and reported it
    as a bland statistic would be the worst outcome available here.
    """
    flat = MethodScores(1, 0.5, 0.5, 0.5, 0.5)
    return BenchmarkReport(
        bm25_top1=0.5,
        vector_top1=0.5,
        hybrid_top1=0.5,
        hybrid_top3=0.5,
        identifier_top1={},
        injection_survival_rate=0.0,
        overall={name: flat for name in METHODS},
        identifier_mrr={"lexical_first": 0.5, "fused": 0.4},
        shipped_agreement_top1=1.0,
        shipped_agreement_top3=1.0,
        floor=floor_scores,
    )


def test_a_false_fire_is_reported_as_a_failure_not_as_a_rate():
    findings = _report_with(
        FloorScores(
            false_fires=("q028",),
            by_band={"absent_identifier": (11, 12)},
            answerable=86,
            unanswerable=38,
        )
    ).findings
    alarm = [f for f in findings if "SUPPRESSING REAL ANSWERS" in f]
    assert alarm, findings
    assert "q028" in alarm[0]


def test_a_clean_floor_is_reported_with_both_numbers():
    findings = _report_with(
        FloorScores(
            false_fires=(),
            by_band={"absent_identifier": (10, 12), "absent_topic": (0, 18)},
            answerable=86,
            unanswerable=38,
        )
    ).findings
    clean = [f for f in findings if "fired on none of the 86" in f]
    assert clean, findings
    assert "10 of the 12" in clean[0]


def test_floor_rejections_total_across_the_bands():
    floor_scores = FloorScores(
        by_band={"off_domain": (0, 8), "absent_topic": (1, 18), "absent_identifier": (10, 12)}
    )
    assert floor_scores.rejected == 11
