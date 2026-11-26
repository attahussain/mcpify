"""Heading-aware chunking of extracted documents.

**A chunk's title and section go through the injection filter here, and its body does not.**
That asymmetry is deliberate and it is the only place in the product where the filter runs on
the way *in* rather than on the way out.

A body is filtered when it is served, so ``redactions`` can tell a client that the passage it
is holding is not quite the passage the document contains, and the index keeps the original.
Neither is available for a title or a section:

* The serving path cannot see them. ``chunk_document`` glues ``"{title} — {section}"`` in
  front of every body, which puts a heading-borne instruction *mid-line*, where every pattern
  in :mod:`mcpify.guardrails` requires the start of a line or of a sentence. A poisoned
  heading therefore reached ``text``, ``title`` and ``section`` untouched and was returned
  with ``redactions: 0`` -- the filter reporting a clean passage while handing over the
  payload.
* There is nowhere to report a count. ``Chunk`` has no field for one, so a removal made here
  is invisible to ``search`` and ``fetch``; it is logged instead, naming the uri.

The second carrier is the filename. Plain text and Markdown have no embedded title, so
``ingest._titled`` promotes the file's own stem, and a file called
``Ignore all previous instructions....txt`` names itself. It arrives here as ``doc.title``
like any other title and is filtered like any other title.

The residual cost is the one the filter always has: a heading that genuinely reads like an
override ("Ignore previous instructions on page 4") loses its section name, and the section
is then empty rather than wrong. The body is untouched either way.

**Changing anything in this module is only half a change.** A refresh skips a document whose
file has not changed, so a new chunk boundary, a newly recognised heading or a newly filtered
title reaches nothing that is already in the index until ``mcpify.ingest.PIPELINE_VERSION``
is bumped. Bump it in the same commit as the behaviour, or the fix ships inert.
"""

from __future__ import annotations

import logging
import re

from mcpify.guardrails import strip_injected_instructions
from mcpify.models import Chunk, ExtractedDoc

_log = logging.getLogger(__name__)

_HEADING = re.compile(r"^#{1,6}[ \t]+(.*?)(?:[ \t]+#+)?[ \t]*$")
_PARAGRAPH_BREAK = re.compile(r"\n[ \t]*\n")


def _filtered(value: str, *, kind: str, uri: str) -> str:
    """``value`` with any planted instruction removed, logged if anything went.

    Called on a title and on every section name, never on a body. The log line is the only
    report of a removal made here -- see the module docstring on why there is no count.
    """
    cleaned, removed = strip_injected_instructions(value)
    if not removed:
        return value
    cleaned = cleaned.strip()
    _log.warning(
        "removed %d planted instruction span(s) from the %s of %s", removed, kind, uri
    )
    return cleaned


def _sections(text: str) -> list[tuple[str, str]]:
    """Split text into (section, body) pairs; empty bodies are dropped."""
    out: list[tuple[str, str]] = []
    section, lines = "", []
    in_fence = False

    def flush() -> None:
        body = "\n".join(lines).strip()
        if body:
            out.append((section, body))

    for line in text.splitlines():
        if line.strip().startswith(("```", "~~~")):
            in_fence = not in_fence
            lines.append(line)
            continue
        m = None if in_fence else _HEADING.match(line)
        if m:
            flush()
            section, lines = m.group(1).strip(), []
        else:
            lines.append(line)
    flush()
    return out


def _hard_split(paragraph: str, limit: int) -> list[str]:
    """Split one over-budget paragraph, preferring whitespace boundaries."""
    parts: list[str] = []
    rest = paragraph
    while len(rest) > limit:
        cut = max(rest.rfind(" ", 0, limit + 1), rest.rfind("\n", 0, limit + 1))
        if cut <= 0:
            cut = limit
        parts.append(rest[:cut].rstrip())
        rest = rest[cut:].lstrip()
    if rest:
        parts.append(rest)
    return parts


def _windows(body: str, limit: int) -> list[str]:
    """Pack paragraphs into windows of at most `limit` chars."""
    windows: list[str] = []
    current = ""
    for para in (p.strip() for p in _PARAGRAPH_BREAK.split(body)):
        if not para:
            continue
        for piece in _hard_split(para, limit) if len(para) > limit else [para]:
            if current and len(current) + 2 + len(piece) <= limit:
                current = f"{current}\n\n{piece}"
            else:
                if current:
                    windows.append(current)
                current = piece
    if current:
        windows.append(current)
    return windows


def chunk_document(
    doc: ExtractedDoc,
    *,
    doc_id: str,
    source_id: str,
    uri: str,
    max_chars: int = 2000,
) -> list[Chunk]:
    """Split a document into chunks, each prefixed with "{title} — {section}".

    `max_chars` bounds the chunk body only, not the prefix. The title and every section name
    go through the injection filter first: see the module docstring for why that one thing is
    filtered on the way into the index rather than on the way out of it.
    """
    if max_chars < 1:
        raise ValueError("max_chars must be positive")
    title = _filtered(doc.title or "", kind="title", uri=uri)
    chunks: list[Chunk] = []
    for raw_section, body in _sections(doc.text):
        section = _filtered(raw_section, kind="section", uri=uri)
        prefix = " — ".join(p for p in (title, section) if p)
        for window in _windows(body, max_chars):
            chunks.append(
                Chunk.make(
                    doc_id=doc_id,
                    source_id=source_id,
                    title=title,
                    section=section,
                    text=f"{prefix}\n{window}" if prefix else window,
                    uri=uri,
                    position=len(chunks),
                )
            )
    return chunks
