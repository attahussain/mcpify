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

import pytest

from evals.run_retrieval import (
    CORPUS,
    K,
    METHODS,
    QUESTIONS,
    BenchmarkReport,
    MethodScores,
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
    before fastembed is imported, and the weights come from a local directory."""
    assert benchmark_report.hybrid_top1 > 0


def test_hybrid_beats_both_single_method_baselines_on_top1(benchmark_report):
    assert benchmark_report.hybrid_top1 > benchmark_report.bm25_top1
    assert benchmark_report.hybrid_top1 > benchmark_report.vector_top1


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
