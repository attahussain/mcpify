"""Hybrid retrieval: keyword (BM25) and vector search fused into one ranked list.

Neither method is enough on its own. BM25 finds an exact identifier such as ``INS-1007``
that no embedding places reliably; vector search finds a paraphrase ("when does work stop in
the heat") that shares no words with the text. Every query therefore runs both, and the two
rankings are combined with reciprocal rank fusion (RRF), which needs only each method's
*rank* -- BM25 relevance and cosine similarity are on different scales and must never be
added or compared directly.

Fusion is the wrong answer for one kind of query. When the query is an identifier, the
keyword side has found the thing itself and the vector side is ranking near-duplicates it
cannot tell apart; letting that noise vote can push the exact match down. Such queries
(see ``looks_like_identifier``) are therefore ranked lexical-first: the BM25 order leads and
the vector results are appended below it rather than fused into it.

One thing can stop a ranked list from reaching the caller, and it is not a score. ``search``
had no way to say "nothing matches": RRF scores depend only on rank, so the top hit of a
query this corpus cannot answer scores exactly like the top hit of one it answers perfectly.
The **relevance floor** (``Retriever.search_outcome``, ``reference_tokens``) answers the one
case where that is dangerous and can be settled exactly -- a query naming a document that
does not exist -- by asking whether the reference it named is in the sources being searched,
and returning nothing, by name, when it is not. It is a veto, not a threshold: a cosine floor
and a term-coverage floor were both measured on the eval corpus and refuted. A query that
names no reference is never touched by it.

Design notes that matter to callers:

* ``fuse`` is pure: lists of chunk ids in, a fused list of chunk ids out. It touches no
  index and no I/O, so it can be tested and reused on its own.
* A chunk found by only one method is kept, ranked below anything both methods found. Dropping
  single-method hits would throw away exactly the results hybrid retrieval exists to deliver.
* Ties break by first appearance across the input lists, scanning lists in order and each list
  best-rank first. The order is therefore a function of the inputs alone -- reproducible across
  runs and processes, which a benchmark depends on -- and, because the keyword ranking is
  passed first, a tie resolves in favour of the keyword hit.
* Each method is asked for more than ``limit`` candidates before fusing (see ``_OVERFETCH``):
  a chunk that one method ranks just outside the cut can still win on fusion.
* Retrieved text is data. Nothing here interprets, executes or follows chunk content; it is
  sanitised (``mcpify.guardrails``), windowed and copied into a snippet, no more. The
  sanitising happens first, on the whole chunk, and the window is measured over its result --
  stripping a finished snippet would leave half of any pattern that lay across the edge.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

from mcpify.guardrails import strip_injected_instructions
from mcpify.index import DocumentIndex
from mcpify.models import Chunk, SearchHit

#: Standard RRF damping constant. Larger values flatten the weight of the top ranks.
RRF_K = 60

#: Candidates fetched per method = limit * _OVERFETCH, at least _MIN_CANDIDATES. Three is a
#: deliberate middle: fusion can only promote a chunk the method actually returned, so too
#: small a multiple silently discards the cross-method agreement RRF is there to find, while
#: a larger one buys little (with k=60, rank 30 and rank 90 score within 0.006 of each other)
#: and costs a wider scan on every query. The floor keeps small limits from over-narrowing.
_OVERFETCH = 3
_MIN_CANDIDATES = 10

#: How many substring matches the authoritative presence check will look at before it gives
#: up and reports the reference as present. It is reached only by a query whose reference is
#: absent from every candidate the search already fetched, which in practice means a rare
#: token; over the 124 queries of the eval sets the widest match set was 193 rows at 421
#: chunks, and that one ("2026") is in the candidates of every query that names it. The bound
#: is there so a token that is a substring of most of a large corpus cannot pull most of that
#: corpus into memory. Hitting it is reported as *present*: a scan that did not look far
#: enough knows nothing, and the floor must never suppress an answer on a guess.
_PRESENCE_SCAN = 256

_SNIPPET_WIDTH = 240
_SNIPPET_LEAD = 40
_ELLIPSIS = "…"

# Query terms are Unicode word runs of two characters or more; single characters anchor a
# snippet on noise. There is no stop-word list: it would be English-only and would quietly
# mis-handle every other script.
_TERM = re.compile(r"\w{2,}")

# What an identifier looks like, in three alternatives. ``[^\W\d_]`` is "a letter in any
# script", so this reads the same for a Cyrillic or Greek reference as for a Latin one.
_IDENTIFIER = re.compile(
    r"""
      (?<!\w)(?=\w*[^\W\d_])(?=\w*\d)\w+(?!\w)   # letters and digits in one token: INS1007, v2
    | \d{4,}                                     # a run of four or more digits: 03300
    | (?<!\w)[^\W\d_]+-\d+(?!\w)                 # letters, hyphen, digits: TC-2, INS-1007
    """,
    re.VERBOSE,
)


# What the relevance floor extracts from a query, and deliberately NOT ``_IDENTIFIER``.
# A reference is a whole run of word characters and hyphens, taken greedily, so
# ``VC-2026-9999`` is one token. ``_IDENTIFIER`` splits it into ``VC-2026`` and ``9999``,
# and ``VC-2026`` then whole-word-matches inside the real ``VC-2026-0700`` -- a hyphen is
# not a word character -- so a reference that exists nowhere reads as present. Measured:
# that one defect saw 6 of 12 absent references as present. The two patterns answer
# different questions (how to *rank* a query, versus what the query *names*) and are kept
# apart on purpose; see ``reference_tokens``.
_REFERENCE_RUN = re.compile(r"(?<![\w-])[\w-]+(?![\w-])")

#: A bare digit run has to be at least this long to read as a reference rather than a
#: count. Four is what ``looks_like_identifier`` already uses, so "staff bulletin 99" names
#: no reference on either path.
_BARE_DIGITS = re.compile(r"\d{4,}")


def reference_tokens(query: str) -> list[str]:
    """The references ``query`` names, whole, in order, each listed once.

    A run of word characters and hyphens qualifies when it mixes letters and digits *and*
    its first alphanumeric character is a letter (``SOP-1099``, ``INS1007``,
    ``VC-2026-9999``), or when it holds no letter at all and runs to four or more digits
    (``2026``, ``03300``). Digits first is a quantity, not a reference, so ``2-week`` and
    ``19.99`` name nothing; neither does a short digit run, which is a count ("bay 5",
    "staff bulletin 99"). That is the same intent ``looks_like_identifier`` encodes, applied
    to whole hyphenated runs rather than to the pieces of one.

    Extraction is **greedy and this is the point**: ``VC-2026-9999`` is one token. The
    relevance floor asks whether the corpus contains what the query named, and a reference
    broken into pieces is answered "yes" by a *different* document that happens to share a
    prefix.

    Repeats are dropped case-insensitively, keeping the first spelling, because presence is
    matched case-insensitively and the list is read back to the caller by name.

    This decides nothing about ranking. ``looks_like_identifier`` and the lexical-first
    routing are untouched by it and must stay that way: they are a separate concern that the
    retrieval benchmark is calibrated against.
    """
    out: list[str] = []
    seen: set[str] = set()
    for match in _REFERENCE_RUN.finditer(query):
        token = match.group()
        alphanumeric = [ch for ch in token if ch.isalnum()]
        if not alphanumeric:
            continue
        has_letter = any(ch.isalpha() for ch in token)
        has_digit = any(ch.isdigit() for ch in token)
        if has_letter and has_digit and alphanumeric[0].isalpha():
            qualifies = True
        else:
            qualifies = not has_letter and _BARE_DIGITS.search(token) is not None
        folded = token.casefold()
        if qualifies and folded not in seen:
            seen.add(folded)
            out.append(token)
    return out


def _mention(token: str) -> re.Pattern[str]:
    """Matches ``token`` where a word boundary allows, case-insensitively.

    Presence is **lenient**, and this too is measured rather than preferred. A hyphen is not
    a word character, so ``2024`` is found inside ``2024-safety-review`` -- which is a
    document the corpus really has, and a question about it is one the corpus really answers.
    Treating a hyphen as a boundary rejected one more absent reference in calibration (11 of
    12 rather than 10) at the cost of one FALSE FIRE on exactly that question. Returning junk
    for a question the corpus cannot answer is a smaller failure than returning nothing for
    one it can, so the looser rule wins and the two misses it accepts are recorded in the
    benchmark by name.
    """
    return re.compile(rf"(?<!\w){re.escape(token)}(?!\w)", re.IGNORECASE)


def rrf_scores(ranked_lists: list[list[str]], k: int = RRF_K) -> dict[str, float]:
    """Reciprocal rank fusion scores: ``sum(1 / (k + rank))`` over the lists that contain an id.

    Ranks start at 1. A repeated id within one list counts once, at its best rank. The returned
    mapping is in first-appearance order, which is what ``fuse`` uses to break ties.
    """
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        seen: set[str] = set()
        for rank, chunk_id in enumerate(ranked, start=1):
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return scores


def fuse(ranked_lists: list[list[str]], k: int = 60) -> list[str]:
    """Fuse ranked lists of chunk ids into one list, best first.

    An id found by several methods outranks one found by a single method; a single-method id is
    still returned. Ties break by first appearance in ``ranked_lists``, so the result depends
    only on the inputs.
    """
    return _ranked(rrf_scores(ranked_lists, k))


def _ranked(scores: dict[str, float]) -> list[str]:
    # ``sorted`` is stable and ``scores`` is in first-appearance order, so equal scores keep
    # the order in which the ids were first seen.
    return sorted(scores, key=lambda chunk_id: -scores[chunk_id])


def looks_like_identifier(query: str) -> bool:
    """Whether ``query`` contains something that reads as an identifier rather than prose.

    An identifier is a token that mixes letters and digits (``INS1007``, ``v2``), a run of four
    or more digits (``03300``), or letters and digits joined by a hyphen (``TC-2``). Digits
    before letters (``2-week``) are a quantity, not a reference, and do not count; nor do short
    digit runs, which are counts ("bay 5", "19.99").

    A deliberate consequence of the four-digit rule: a bare year makes a query identifier-like,
    so "2026 safety review" takes the lexical-first path. Carving years out would cost the
    genuine case ("spec 1007") more than it saves, and the penalty for a false positive is
    bounded -- lexical-first demotes the vector ranking, it never discards it.
    """
    return _IDENTIFIER.search(query) is not None


def _lexical_first_scores(
    lexical: list[str], semantic: list[str], k: int = RRF_K
) -> dict[str, float]:
    """RRF scores for one ranking: the keyword order, then whatever only vectors found.

    Scored as a single list, so the scores stay on the same ``1 / (k + rank)`` scale as
    ``fuse`` -- callers compare ``SearchHit.score`` across both ranking paths -- while the
    order is the keyword ranking's, not a fused one. ``rrf_scores`` counts a repeat within one
    list once, at its best rank, which is what keeps a chunk both methods found from appearing
    twice: it is scored at its keyword position and ignored where the vector list repeats it.
    """
    return rrf_scores([[*lexical, *semantic]], k)


@dataclass(frozen=True, slots=True)
class SearchOutcome:
    """What one search found, and -- when it found nothing -- why.

    ``missing_references`` is non-empty only when the relevance floor vetoed the search: the
    query named at least one reference and **none** of them is anywhere in the sources that
    were searched. It is the difference between "this corpus does not contain SOP-1099" and
    "nothing was indexed", and only the first of those is something a caller can report.

    An ordinary empty result -- an empty query, a non-positive limit, an empty index, a
    source filter that matches nothing -- leaves it empty. Absence of evidence is not the
    same claim, and the floor declines to make it.
    """

    hits: list[SearchHit] = field(default_factory=list)
    missing_references: tuple[str, ...] = ()


class Retriever:
    """Searches a :class:`DocumentIndex` with BM25 and vectors at once, fusing the two -- or,
    for an identifier query, leading with the keyword ranking.

    One thing can stop a result list that the ranking produced from reaching the caller: the
    relevance floor. See :meth:`search_outcome`.
    """

    def __init__(self, index: DocumentIndex) -> None:
        self._index = index

    def search(
        self, query: str, sources: list[str] | None = None, limit: int = 10
    ) -> list[SearchHit]:
        """Return up to ``limit`` hits, best first, from both search methods.

        Both methods run on every query. An ordinary query fuses the two rankings with RRF; an
        identifier query (``looks_like_identifier``) is ranked lexical-first instead, keeping
        the keyword order and appending what only the vector side found.

        ``sources``: ``None`` searches everything, a list restricts to those source ids, and an
        empty list matches nothing. ``SearchHit.score`` is an RRF score on either path -- never
        a BM25 score and never a cosine similarity, which are not comparable with each other --
        so it ranks hits within one result list and means nothing across queries.

        An empty or whitespace-only query, a non-positive ``limit`` and an index with nothing in
        it all return an empty list.
        """
        return self.search_outcome(query, sources=sources, limit=limit).hits

    def search_outcome(
        self, query: str, sources: list[str] | None = None, limit: int = 10
    ) -> SearchOutcome:
        """:meth:`search`, plus the reason an empty result is empty.

        The ranking is exactly :meth:`search`'s -- this is the method that computes it, and
        ``search`` returns its hits. What this adds is the **relevance floor**: if the query
        names one or more references (``reference_tokens``) and not one of them appears
        anywhere in the sources being searched, the result list is replaced with nothing and
        the references are named in ``missing_references``.

        Why a veto and not a score threshold. RRF scores are a function of rank alone, so the
        top hit of a query this corpus cannot answer scores exactly like the top hit of one it
        answers perfectly, and a cosine or term-coverage threshold was measured on the eval
        corpus and refuted (gold cosines 0.5926-0.8841 against up to 0.8446 for unanswerable
        queries; coverage at 0.50 cuts 29 of 86 real answers). The veto makes no estimate: it
        asks whether the thing the query named is there. It is also narrow by construction --
        a query that names no reference is never affected, which is every prose query -- and
        the floor therefore does not pretend to know when an ordinary question has no answer.

        **It cannot change an order.** The floor runs after the candidates are fetched and
        before the hits are built, and its only two outcomes are "the ranking, unchanged" and
        "nothing". The shipped retrieval numbers are what say so: they must not move.

        An empty result that is *not* the floor leaves ``missing_references`` empty -- see
        :class:`SearchOutcome` -- including the case where the search found no candidate at
        all. "No document contains SOP-1099" is a claim about a corpus, and an index with
        nothing in it, or a ``sources`` filter matching no source, is not a corpus to make it
        about.
        """
        if limit <= 0 or not query.strip():
            return SearchOutcome()
        candidates = max(limit * _OVERFETCH, _MIN_CANDIDATES)
        lexical = self._index.bm25(query, limit=candidates, sources=sources)
        semantic = self._index.vector(query, limit=candidates, sources=sources)
        chunks: dict[str, Chunk] = {c.chunk_id: c for c, _ in (*lexical, *semantic)}
        if not chunks:
            return SearchOutcome()
        missing = self._missing_references(
            query, sources, [chunk.text for chunk in chunks.values()]
        )
        if missing:
            return SearchOutcome(missing_references=missing)
        lexical_ids = [c.chunk_id for c, _ in lexical]
        semantic_ids = [c.chunk_id for c, _ in semantic]
        # Keyword list first on both paths: it leads outright on one, and on the other it is
        # the list a tie resolves towards.
        scores = (
            _lexical_first_scores(lexical_ids, semantic_ids, RRF_K)
            if looks_like_identifier(query)
            else rrf_scores([lexical_ids, semantic_ids], RRF_K)
        )
        return SearchOutcome(
            hits=[
                _hit(chunks[chunk_id], query, scores[chunk_id])
                for chunk_id in _ranked(scores)[:limit]
            ]
        )

    def _missing_references(
        self, query: str, sources: list[str] | None, candidate_texts: Iterable[str]
    ) -> tuple[str, ...]:
        """The references ``query`` names that are in none of the searched sources.

        Empty unless **every** reference named is absent: one that is present means the query
        reached something it asked for, and the floor has no business in the rest of it.

        Two stages, in this order, because the first is free and the second is not:

        1. the candidate chunks the search has already fetched. This resolves every ordinary
           reference lookup, since the chunk carrying the reference is the one BM25 just
           returned at rank 1, and it costs one regex pass over text already in memory.
        2. only for a reference absent from those, an authoritative look across the whole of
           the searched sources (``DocumentIndex.texts_containing``). Without this the veto
           would fire whenever the right document merely missed the candidate cut, which is
           the same failure it exists to prevent, pointed the other way.

        Stage two matches a substring in the index and the word boundary here. It must not be
        a full-text query: the full-text index tokenises ``VC-2026-9999`` into
        ``vc``/``2026``/``9999``, all of which a corpus holding ``VC-2026-0700`` contains, so
        BM25 would report an absent reference as present. A substring match is a superset of
        a word-boundary match, so the two stages agree on what "present" means and the cheap
        one can never contradict the authoritative one.
        """
        named = [(token, _mention(token)) for token in reference_tokens(query)]
        if not named:
            return ()
        texts = list(candidate_texts)
        unseen = [
            (token, pattern)
            for token, pattern in named
            if not any(pattern.search(text) for text in texts)
        ]
        if len(unseen) < len(named):
            return ()
        for token, pattern in unseen:
            if self._indexed_anywhere(token, pattern, sources):
                return ()
        return tuple(token for token, _ in unseen)

    def _indexed_anywhere(
        self, token: str, pattern: re.Pattern[str], sources: list[str] | None
    ) -> bool:
        """Whether ``token`` occurs in any chunk of the searched sources.

        A scan that filled its bound (``_PRESENCE_SCAN``) without a word-boundary match is
        reported as **present**, not absent: it means there is more text matching the
        substring than was looked at, so absence was never established, and the floor does
        not suppress an answer on something it did not establish.

        Cost, measured on the eval corpus (421 chunks, 202 documents): 2.9 ms median for a
        reference that is nowhere, 3.3 ms for one matching 193 rows -- it is a filtered scan
        of one column, so an absent token is no dearer than a common one. End to end that is
        20.9 ms for a vetoed query against 17.4 ms for an ordinary one. Only a query whose
        reference is absent from every candidate pays it; a reference the search already
        found, and every query naming no reference at all, pays nothing measurable (17.4 ms
        for prose, 16.7 ms for a year).
        """
        texts = self._index.texts_containing(token, sources=sources, limit=_PRESENCE_SCAN)
        if any(pattern.search(text) for text in texts):
            return True
        return len(texts) >= _PRESENCE_SCAN


def _hit(chunk: Chunk, query: str, score: float) -> SearchHit:
    # Sanitise the whole chunk, then window the result -- never the other way round. The
    # window offsets are computed against the text that will be shown, and a pattern lying
    # across the window edge is gone before the edge exists, rather than being half-removed
    # into the fragment a reader would misread. ``redactions`` carries the fact that something
    # was removed out to the caller and ``flagged`` the fact that something instruction-shaped
    # was deliberately kept; see mcpify.guardrails for what the filter is worth.
    filtered = strip_injected_instructions(chunk.text)
    return SearchHit(
        chunk_id=chunk.chunk_id,
        doc_id=chunk.doc_id,
        source_id=chunk.source_id,
        title=chunk.title,
        section=chunk.section,
        uri=chunk.uri,
        snippet=snippet(filtered.text, query),
        score=score,
        redactions=filtered.redactions,
        flagged=filtered.flagged,
    )


def snippet(text: str, query: str, width: int = _SNIPPET_WIDTH) -> str:
    """A readable window of ``text`` around the densest run of query-term matches.

    The window is anchored where the most distinct query terms fall within ``width``
    characters, not on the first match and not on the start of the chunk. When no query term
    matches lexically -- a pure vector hit, where the chunk shares no words with the query --
    it falls back to the opening of the chunk.

    Whitespace is collapsed, the window is trimmed to whole words and elided with a horizontal
    ellipsis on any side that was cut. The text of the window is never longer than ``width``;
    the ellipsis markers add at most four characters on top. Everything operates on ``str``, so
    no character is ever split in half and non-Latin scripts come out readable -- including
    scripts written without spaces, where there is no word boundary to trim to and the window is
    cut at ``width`` exactly. A chunk that already fits inside ``width`` is returned whole.
    """
    collapsed = " ".join(text.split())
    if len(collapsed) <= width:
        return collapsed
    spans = _match_spans(collapsed, query)
    anchor = _best_anchor(spans, width, _SNIPPET_LEAD) if spans else 0
    return _window(collapsed, max(0, anchor - _SNIPPET_LEAD), width)


def _match_spans(text: str, query: str) -> list[tuple[int, str]]:
    """Whole-word occurrences of the query's terms in ``text``, as ``(position, term)``."""
    terms = {match.group().casefold() for match in _TERM.finditer(query)}
    if not terms:
        return []
    # Longest alternative first so a position matches the longest term that fits there.
    alternatives = "|".join(re.escape(t) for t in sorted(terms, key=len, reverse=True))
    # Case-insensitive matching on the original string rather than a case-folded copy:
    # folding can change a string's length and would misalign every offset after it.
    pattern = re.compile(rf"(?<!\w)(?:{alternatives})(?!\w)", re.IGNORECASE)
    return [(m.start(), m.group().casefold()) for m in pattern.finditer(text)]


def _best_anchor(spans: list[tuple[int, str]], width: int, lead: int) -> int:
    """The match position whose *emitted* window covers the most distinct terms.

    Scored over ``[position - lead, position - lead + width)`` -- the window ``_window`` will
    actually produce -- and not over ``[position, position + width)``, which would credit an
    anchor with terms that are then cut off the end of the snippet.

    ``spans`` must be in ascending position order, which is what ``_match_spans`` returns:
    the window is scored by sliding one over the spans rather than rebuilding a set over all
    of them for each of them, and that is only correct on sorted input. The previous shape
    was O(spans^2) -- 2.0 ms at 256 spans but 1,831 ms at 8,192 on this machine -- and a
    chunk of short tokens against a query naming most of them reaches several hundred spans
    without anything adversarial about it.

    Ties go to the earliest position, as they did: the count has to be strictly greater to
    move the anchor, and the spans are visited in order.
    """
    best_position, best_count = spans[0][0], -1
    # Terms of spans[low:high], the spans inside the window being scored, with how many
    # times each appears. Both bounds only ever move forward, because window_start and
    # window_start + width are both non-decreasing over sorted positions.
    covered: dict[str, int] = {}
    low = high = 0
    for position, _ in spans:
        window_start = max(0, position - lead)
        window_end = window_start + width
        while high < len(spans) and spans[high][0] < window_end:
            term = spans[high][1]
            covered[term] = covered.get(term, 0) + 1
            high += 1
        while low < len(spans) and spans[low][0] < window_start:
            term = spans[low][1]
            if covered[term] > 1:
                covered[term] -= 1
            else:
                del covered[term]
            low += 1
        if len(covered) > best_count:
            best_position, best_count = position, len(covered)
    return best_position


def _window(text: str, start: int, width: int) -> str:
    """At most ``width`` characters of ``text`` from ``start``, word-trimmed and elided."""
    start = min(start, max(0, len(text) - width))  # prefer a full-width window near the end
    if start > 0:
        # Back up to a word boundary rather than cutting the word before it -- but only a short
        # way. A script written without spaces (Chinese, Japanese, Thai) offers no boundary to
        # find, and searching back to the front of the text would drag the window off the match.
        space = text.rfind(" ", max(0, start - _SNIPPET_LEAD), start)
        if space != -1:
            start = space + 1
    end = min(start + width, len(text))  # hard bound: the body is never wider than ``width``
    if end < len(text):
        space = text.rfind(" ", start, end)
        if space > start:
            end = space
    body = text[start:end].strip()
    lead = f"{_ELLIPSIS} " if start > 0 else ""
    tail = f" {_ELLIPSIS}" if end < len(text) else ""
    return f"{lead}{body}{tail}"
