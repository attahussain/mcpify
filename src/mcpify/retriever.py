"""Hybrid retrieval: keyword (BM25) and vector search fused into one ranked list.

Neither method is enough on its own. BM25 finds an exact identifier such as ``INS-1007``
that no embedding places reliably; vector search finds a paraphrase ("when does work stop in
the heat") that shares no words with the text. Every query therefore runs both, and the two
rankings are combined with reciprocal rank fusion (RRF), which needs only each method's
*rank* -- BM25 relevance and cosine similarity are on different scales and must never be
added or compared directly.

Design notes that matter to callers:

* ``fuse`` is pure: lists of chunk ids in, a fused list of chunk ids out. It touches no
  index and no I/O, so it can be tested and reused (Task 7's lexical-first ranking) on its own.
* A chunk found by only one method is kept, ranked below anything both methods found. Dropping
  single-method hits would throw away exactly the results hybrid retrieval exists to deliver.
* Ties break by first appearance across the input lists, scanning lists in order and each list
  best-rank first. The order is therefore a function of the inputs alone -- reproducible across
  runs and processes, which a benchmark depends on -- and, because the keyword ranking is
  passed first, a tie resolves in favour of the keyword hit.
* Each method is asked for more than ``limit`` candidates before fusing (see ``_OVERFETCH``):
  a chunk that one method ranks just outside the cut can still win on fusion.
* Retrieved text is data. Nothing here interprets, executes or follows chunk content; it is
  windowed and copied into a snippet, no more.
"""

from __future__ import annotations

import re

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

_SNIPPET_WIDTH = 240
_SNIPPET_LEAD = 40
_ELLIPSIS = "…"

# Query terms are Unicode word runs of two characters or more; single characters anchor a
# snippet on noise. There is no stop-word list: it would be English-only and would quietly
# mis-handle every other script.
_TERM = re.compile(r"\w{2,}")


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


class Retriever:
    """Searches a :class:`DocumentIndex` with BM25 and vectors at once, fusing the two."""

    def __init__(self, index: DocumentIndex) -> None:
        self._index = index

    def search(
        self, query: str, sources: list[str] | None = None, limit: int = 10
    ) -> list[SearchHit]:
        """Return up to ``limit`` hits, best first, from both search methods fused with RRF.

        ``sources``: ``None`` searches everything, a list restricts to those source ids, and an
        empty list matches nothing. ``SearchHit.score`` is the fused RRF score -- not a BM25
        score and not a cosine similarity, which are not comparable with each other -- so it
        ranks hits within one result list and means nothing across queries.

        An empty or whitespace-only query, a non-positive ``limit`` and an index with nothing in
        it all return an empty list.
        """
        if limit <= 0 or not query.strip():
            return []
        candidates = max(limit * _OVERFETCH, _MIN_CANDIDATES)
        lexical = self._index.bm25(query, limit=candidates, sources=sources)
        semantic = self._index.vector(query, limit=candidates, sources=sources)
        # Keyword first: that is the list a tie resolves towards.
        chunks: dict[str, Chunk] = {c.chunk_id: c for c, _ in (*lexical, *semantic)}
        scores = rrf_scores(
            [[c.chunk_id for c, _ in lexical], [c.chunk_id for c, _ in semantic]], RRF_K
        )
        return [
            _hit(chunks[chunk_id], query, scores[chunk_id])
            for chunk_id in _ranked(scores)[:limit]
        ]


def _hit(chunk: Chunk, query: str, score: float) -> SearchHit:
    return SearchHit(
        chunk_id=chunk.chunk_id,
        doc_id=chunk.doc_id,
        source_id=chunk.source_id,
        title=chunk.title,
        section=chunk.section,
        uri=chunk.uri,
        snippet=snippet(chunk.text, query),
        score=score,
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
    """
    best_position, best_count = spans[0][0], -1
    for position, _ in spans:
        window_start = max(0, position - lead)
        covered = {term for p, term in spans if window_start <= p < window_start + width}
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
