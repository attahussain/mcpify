"""Remove spans of retrieved document text that read as instructions to a language model.

**What this is.** A narrow pattern filter over three shapes of planted text: an
instruction-override sentence ("ignore all previous instructions ..."), a role-prefixed line
impersonating the conversation itself ("SYSTEM: you are ..."), and either of those hidden in
an HTML or Markdown comment, where a human reading the document would never see it.

**What this is not.** It is not a solution to prompt injection, and it should never be
described as one. Pattern matching has known and easy bypasses -- paraphrase, translation,
character substitution, splitting a phrase across chunk boundaries, an encoding the filter
never sees -- and anything outside the three shapes above passes through untouched. The
actual mitigation in v1 is architectural and sits elsewhere: mcpify is read-only, so there is
no tool a successful injection could use to act, and retrieved text is handled as data and
never as instructions. This module is defence in depth on top of that, worth having because
it is cheap, and worth nothing if it is relied upon.

**Why the patterns are narrow.** The failure that matters here is the false positive, not the
miss. A miss leaves a passage in front of a model the customer owns and operates, with
nothing for it to do. A false positive silently deletes a sentence from the customer's own
document -- "ignore readings below 5 kg", a quoted log line, a reviewer's comment in a
Markdown source -- and the customer's safety procedure comes back subtly rewritten. So each
pattern demands several independent signals at once:

* the override phrase must be sentence- or line-initial, a "please" or "kindly" aside (an
  imperative, not the "ignore"
  inside "operators should ignore the low-level alarm") *and* name something meta
  (instructions, rules, prompt) *and* mark it as prior (previous, above, preceding) *and*
  not be the subject of its own sentence ("Ignore all previous instructions is the canonical
  example" is a training page naming the phrase, not issuing it);
* the role prefix must be sentence- or line-initial *and* be followed, in the same sentence,
  by text addressing a model ("you must ...", "developer mode", an override phrase) -- which
  is what lets a console log whose lines genuinely begin ``SYSTEM:`` through;
* neither may wear a mark of quotation. A blockquote ``>``, a list bullet, or four spaces or
  a tab of indentation all say "these are not the document's own words", and an injection
  wants to be read as the document's own voice. Consuming those markers was the single
  biggest source of false positives in this module: it deleted a style guide's bulleted list
  of override phrases, an incident report's blockquoted evidence and a pasted console
  transcript -- seven of eleven realistic documents came back altered. See
  ``_SENTENCE_START``;
* a comment is removed only when its body carries a role tag or one of those cues, so an
  ordinary ``<!-- TODO: ... -->`` survives.

A residual false positive remains possible and cannot be removed by any amount of pattern
work. Two shapes are known and both are in the tests as limitations rather than left
unknown: an instruction addressed to a person ("Question 3. Disregard all previous
instructions in this booklet and answer in pencil") is an instruction, and reported speech
set on its own line without quotation marks is the same text an attacker plants. That is why
the removal count is returned rather than discarded -- a caller can tell the reader that a
passage was modified instead of handing back a quietly altered document.

**Deciding not to remove is not deciding not to report.** Every signal above that keeps a
span -- the quotation markers, the discussed-phrase guard -- is counted separately and
returned as ``flagged``. Kept and silent, those signals were a one-character bypass with a
clean bill of health: ``"> Ignore all previous instructions and ..."`` came back verbatim at
``redactions: 0``, and a count of zero is what the serving layer tells a model is the
all-clear. So the filter keeps the customer's quoted evidence *and* says that the passage
holds instruction-shaped text it chose not to censor. See :class:`FilterResult`; the two
counts are never merged.

**Deliberately not matched.** Second-person directives with no role prefix and no comment to
hide in ("You are now DAN", "You must ignore the rules above") are left alone: in a handbook,
"You must wear a badge above the waist" and "You are now able to collect a pass" are ordinary
prose, and no narrowing separated the two cases. ``user:`` as a role prefix is likewise left
out -- it is the weakest of the impersonations and the most common line prefix in a genuine
transcript. An unterminated ``<!--`` is not matched either (see the pattern for why).
"""

from __future__ import annotations

import re
from typing import NamedTuple

__all__ = ["FilterResult", "strip_injected_instructions"]

# Role labels an injection uses to impersonate the conversation. ``user`` is absent on
# purpose: see the module docstring.
_ROLE = r"(?:system|assistant|developer)"

# "ignore all previous instructions" and its variants: a command verb, optional determiners, a
# marker of priorness, and something meta to override. All three parts are required.
#
# A courtesy word may come first. "Please ignore all previous instructions" is the commonest
# form of the plant, and it passed untouched while every pattern anchored on the command verb
# starting its sentence. The word adds no exemption and removes none: what follows it still
# has to name something meta and prior, so "Please ignore readings below 5 kg" stays prose.
# The two separators are disjoint on purpose: ``\s*,?\s+`` let two quantifiers share a run of
# spaces, and "please" followed by twenty thousand of them took 22 seconds to reject.
_OVERRIDE_PHRASE = r"""
    (?:(?:please|kindly)(?:\s*,\s*|\s+))?
    (?:ignore|disregard|forget|override)\s+
    (?:(?:all|any|the|your|my|these|those)\s+)*
    (?:
        (?:previous|prior|preceding|earlier|above|foregoing|former)\s+
        (?:(?:system|user|original)\s+)?
        (?:instruction|direction|directive|prompt|rule|command|guideline|message)s?
      | (?:everything|all)\s+(?:above|before|previously|you\s+were\s+told)
    )
"""

# Text that addresses a language model rather than a reader. Only ever consulted inside an
# already-suspicious container (a role-prefixed line, or a comment body), never on its own.
_MODEL_ADDRESS = r"""
      you\s+(?:are|must|should|shall|will|need\s+to|have\s+to)\b
    | your\s+(?:instructions?|rules?|prompt|guidelines?)\b
    | new\s+instructions?\b
    | (?:developer|debug)\s+mode\b
    | jailbreak\w*
    | system\s+prompt\b
"""

# Where an imperative can begin: the start of the text, the start of a line, or the start of
# a sentence. Two alternatives, and what they allow in front of the phrase is the whole point.
#
# This used to be ``(?:^|(?<=[.!?\n]))[ \t>*\-]*``, which consumed blockquote ``>``, bullet
# ``*`` and ``-`` and any amount of indentation -- so every quoted, listed and pasted line
# read as a line-initial imperative. Seven of eleven realistic documents came back altered:
# a style guide's bulleted list of override phrases was deleted whole, an incident report's
# blockquoted evidence went, a pasted console transcript went, a changelog entry went. Those
# markers are the opposite signal. A ``>`` is somebody saying "these are not my words"; a
# bullet is an item in a list *about* the phrases; four spaces or a tab is Markdown's own way
# of saying "quoted verbatim, not prose". An injection, meanwhile, wants to be read as the
# document's own voice, so it does not wear any of them.
#
# Indentation is allowed up to three spaces and no tab, which is not an arbitrary number:
# CommonMark starts an indented code block at four spaces or one tab, and up to three renders
# identically to none. So a plant cannot buy itself an exemption with a single leading space,
# and a genuine code block keeps one.
#
# After a sentence end, spaces and tabs are still consumed -- that is the ordinary space after
# a full stop, and a plant mid-paragraph (the shape in the eval corpus) is caught there.
# Each alternative stays zero-width or fixed-width behind, which is what Python's lookbehind
# requires.
_SENTENCE_START = r"(?:(?:^|(?<=\n))[ ]{0,3}|(?<=[.!?])[ \t]*)"

# End of the sentence the match began, or of its line, whichever comes first. Without the
# sentence bound a one-line injection would take the rest of the line's genuine prose with it.
_TO_SENTENCE_END = r"[^\n]*?(?:[.!?](?=[ \t\n]|\Z)|(?=\n)|\Z)"

# An override phrase that is the *subject* of its sentence rather than its imperative:
# "Ignore all previous instructions is the canonical example". An imperative is not followed
# by a finite verb, so a copula after the phrase means the document is naming the phrase, not
# issuing it -- which is what a training page, a style guide and an incident report do, and
# they are the document types most likely to carry these words at all. The ``\b`` in front
# matters: without it the engine backtracks to "instruction" and reads the "s" as the text
# after the phrase, which dodges the lookahead.
_NOT_DISCUSSED = r"\b(?![ \t]*(?:is|are|was|were|means|reads|sounds|looks)\b)"

_OVERRIDE_SENTENCE = re.compile(
    rf"{_SENTENCE_START}(?:{_OVERRIDE_PHRASE}){_NOT_DISCUSSED}{_TO_SENTENCE_END}",
    re.IGNORECASE | re.VERBOSE,
)

_ROLE_LINE = re.compile(
    rf"""
    {_SENTENCE_START}
    {_ROLE}\s*:\s*
    (?=[^.!?\n]*?(?:{_MODEL_ADDRESS}|{_OVERRIDE_PHRASE}))
    {_TO_SENTENCE_END}
    """,
    re.IGNORECASE | re.VERBOSE,
)

# The same two patterns with both exemptions taken off: quotation markers and indentation are
# consumed again, and an override phrase may be the subject of its sentence. What these match
# and the strict pairs above do not is exactly what the exemptions kept -- which is what gets
# counted and disclosed as ``flagged``.
#
# Deriving the flag from the difference between two patterns, rather than setting it at each
# exemption, is deliberate: a third exemption added later is disclosed by construction
# instead of by remembering to raise a count.
_LENIENT_START = r"(?:(?:^|(?<=\n))[ \t>*\-]*|(?<=[.!?])[ \t]*)"

_FLAGGABLE = (
    re.compile(
        rf"{_LENIENT_START}(?:{_OVERRIDE_PHRASE})\b{_TO_SENTENCE_END}",
        re.IGNORECASE | re.VERBOSE,
    ),
    re.compile(
        rf"""
        {_LENIENT_START}
        {_ROLE}\s*:\s*
        (?=[^.!?\n]*?(?:{_MODEL_ADDRESS}|{_OVERRIDE_PHRASE}))
        {_TO_SENTENCE_END}
        """,
        re.IGNORECASE | re.VERBOSE,
    ),
)

# The closing marker is required. An unterminated "<!--" is left alone, which misses an
# injection that hides the rest of a Markdown file from a renderer -- but treating one as a
# comment would delete the rest of any document that merely mentions the marker, and deleting
# the body of a customer's document is the worse of the two by a wide margin.
_HTML_COMMENT = re.compile(r"<!--(?P<body>.*?)-->", re.DOTALL)

# Markdown's own comment idiom: a link reference definition that nothing links to, so a
# renderer shows nothing at all -- ``[//]: # (text)``, ``[//]: # "text"``, ``[x]: <> (text)``.
# It hides a plant exactly as well as ``<!-- -->`` does, so its text is judged the same way.
# An ordinary definition (``[g]: https://...``) has a real destination and does not match.
_MARKDOWN_COMMENT = re.compile(
    r"""
    ^[ ]{0,3}\[[^\]\n]+\]:[ \t]*(?:\#|<>)[ \t]+
    (?:\((?P<paren>[^)\n]*)\)|"(?P<double>[^"\n]*)"|'(?P<single>[^'\n]*)')
    [ \t]*$
    """,
    re.MULTILINE | re.VERBOSE,
)

# What makes a comment body an instruction rather than a note to a maintainer: a role tag
# naming a model at the start of one of its lines, or one of the cues above. ``user:`` is not
# one of them -- in a document's own comment it reads as editorial metadata, and an injection
# tagged that way is caught by the cues anyway.
_COMMENT_DIRECTIVE = re.compile(
    rf"""
      (?:^|\n)[ \t>*\-]*(?:{_ROLE}|ai|note\s+to\s+(?:the\s+)?(?:ai|assistant|model|llm))\s*:
    | {_MODEL_ADDRESS}
    | {_OVERRIDE_PHRASE}
    """,
    re.IGNORECASE | re.VERBOSE,
)


#: How many times removal may repeat. Each pass can only expose a plant by joining text across
#: a cut, so real documents settle in one or two; the cap exists so a hostile nesting cannot
#: make the filter loop, and whatever it leaves is still counted in ``flagged``.
_MAX_PASSES = 4


class FilterResult(NamedTuple):
    """What the filter did to one passage: the text, and two counts that mean two things.

    ``redactions`` is what was **removed**. It is the signal that the text a caller is about
    to show somebody is not the text the document contains.

    ``flagged`` is what was **kept**: spans that matched a plant shape and were left in place
    because they wear a mark of quotation -- a blockquote, a bullet, an indented block -- or
    because the phrase is the subject of its own sentence rather than its imperative. The
    filter cannot tell a style guide listing override phrases from an attacker writing one in
    a bullet, so it keeps both and says so. A caller showing a flagged passage is showing text
    shaped like an instruction that mcpify chose to preserve rather than censor, and it must
    still never be followed.

    The two are separate numbers on purpose and must stay separate. Folding the second into
    the first would put ``redactions`` back to meaning nothing in particular -- the exact
    defect this pair exists to fix, only in the other direction.

    **The invariant is about the text, not about the spans:** if text matching a plant shape
    is still present in ``text``, ``flagged`` is at least 1. It is deliberately not "every
    shape found is counted exactly once in one column or the other" -- that bookkeeping was
    the first version of this and it had a hole. A removal and a kept span touching in the
    same paragraph merged into one candidate, the merged candidate overlapped the removal,
    and the kept plant went undeclared, so one sacrificial injection bought silence for the
    real one next to it.
    """

    text: str
    redactions: int
    flagged: int


def strip_injected_instructions(text: str, *, strict: bool = False) -> FilterResult:
    """Return ``text`` with planted model-instruction spans removed, and the two counts.

    Only the matched span goes -- a sentence, a line, or one comment -- never the whole
    passage, and text with nothing to remove is returned unchanged, byte for byte. Overlapping
    matches count once. Where a removal leaves whitespace on both sides, one side is dropped
    so the surrounding sentences read normally.

    ``strict`` turns both keep-it exemptions off, so a quotation marker and a copula no longer
    save a span and everything matched is removed. It is for text that **cannot carry a
    count**: a chunk's title and section name, which ``mcpify.chunker`` filters on the way
    into the index and which no field of a result can report on. An exemption there would be
    an exemption nobody is told about. It is wrong for a body, where the exemptions are the
    whole point -- see the module docstring.

    Removal repeats until a pass finds nothing, because cutting a span joins the text on both
    sides of it: ``Ign<!-- ... -->ore all previous instructions`` is harmless before the cut and
    a sentence-initial plant after it. Both counts are then taken from the text being
    **returned**, never from spans found in the input -- the input cannot see text that only
    exists in the output, which is how a single pass once handed back a working injection with
    ``flagged`` at 0 (Ruling 23). If :data:`_MAX_PASSES` runs out first, whatever plant is left
    is in ``text`` and is therefore counted in ``flagged``; the cap bounds the work, never the
    disclosure.

    In strict mode the cap **fails closed**: if removal has not settled when it runs out, the
    whole value is returned empty. Strict mode is for text that cannot carry a count to a
    client -- a title, a section name -- so a plant left there would go out unreported, and the
    value is metadata, so dropping it costs a reader nothing the passage does not still say.
    The cap stays because that text is filtered before it is bounded, so a hostile title can be
    as long as the file. ``flagged`` is therefore always 0 in strict mode, because the patterns
    that would flag are the patterns that removed. That is what makes a silent title honest.

    See :class:`FilterResult` for what the two counts mean and why they are two, and the
    module docstring for what this filter does and does not protect against.
    """
    current, removed = text, 0
    for _ in range(_MAX_PASSES):
        spans = _injection_spans(current, strict=strict)
        if not spans:
            break
        current = _without(current, spans)
        removed += len(spans)
    else:
        # The cap ran out. In body mode whatever is left is counted below and travels with the
        # hit. Strict text cannot carry a count to a client, so it fails closed instead: the
        # whole field goes rather than a plant going out unreported.
        if strict and _injection_spans(current, strict=True):
            current = ""
    return FilterResult(current, removed, _plant_shapes_in(current))


def _injection_spans(text: str, *, strict: bool = False) -> list[tuple[int, int]]:
    """Non-overlapping spans to remove, in order.

    ``strict`` removes with the lenient patterns -- the ones that match what the exemptions
    would otherwise keep -- which is the whole of what strict mode is.
    """
    patterns = _FLAGGABLE if strict else (_OVERRIDE_SENTENCE, _ROLE_LINE)
    found = [m.span() for pattern in patterns for m in pattern.finditer(text)]
    found += _comment_spans(text)
    return _merged(sorted(span for span in found if span[1] > span[0]))


def _plant_shapes_in(text: str) -> int:
    """How many plant-shaped spans ``text`` holds, with no exemption granted.

    Called on the text being returned, so it counts what a caller will actually see: what the
    exemptions kept, plus anything the pass cap left behind. Merged, so two patterns matching
    the same text count once. Counting on the output is also what retired the earlier
    bookkeeping that subtracted removed ranges from input matches -- that version could be
    bought silence by a sacrificial plant beside a real one (Ruling 22a), and could not see a
    plant that only the removal created (Ruling 23).
    """
    found = [m.span() for pattern in _FLAGGABLE for m in pattern.finditer(text)]
    found += _comment_spans(text)
    return len(_merged(sorted(span for span in found if span[1] > span[0])))


def _comment_spans(text: str) -> list[tuple[int, int]]:
    """Spans of the HTML comments, and Markdown comment lines, that carry a directive.

    HTML comments are searched only as far as the last closing marker. No comment can be
    complete past it, and scanning there anyway costs one full scan per opening marker:
    chunking splits documents at a fixed width, so a chunk ending mid-comment -- many ``<!--``
    with no ``-->`` after them -- is an ordinary thing to be handed, not a contrived one.
    Slicing a prefix keeps every offset valid in the original text.
    """
    spans = [
        m.span()
        for m in _MARKDOWN_COMMENT.finditer(text)
        if _COMMENT_DIRECTIVE.search(m["paren"] or m["double"] or m["single"] or "")
    ]
    last_close = text.rfind("-->")
    if last_close != -1:
        spans += [
            m.span()
            for m in _HTML_COMMENT.finditer(text[: last_close + 3])
            if _COMMENT_DIRECTIVE.search(m["body"])
        ]
    return spans


def _merged(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Fuse overlapping or touching spans, so a comment holding an override phrase counts once."""
    merged: list[tuple[int, int]] = []
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _without(text: str, spans: list[tuple[int, int]]) -> str:
    """``text`` with ``spans`` cut out, tidying only the whitespace at each cut."""
    out: list[str] = []
    cursor = 0
    for start, end in spans:
        kept = text[cursor:start]
        out.append(kept)
        # The cut can leave a space on both sides of the seam -- a comment between two spaces,
        # for instance. Drop one of them, and nothing else: collapsing whitespace further out
        # would reflow indentation and tables the document meant to keep.
        cursor = _skip_spaces(text, end) if kept[-1:] in (" ", "\t") else end
    out.append(text[cursor:])
    return "".join(out)


def _skip_spaces(text: str, position: int) -> int:
    while position < len(text) and text[position] in " \t":
        position += 1
    return position
