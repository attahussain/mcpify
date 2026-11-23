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

import pytest

from mcpify.retriever import reference_tokens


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
