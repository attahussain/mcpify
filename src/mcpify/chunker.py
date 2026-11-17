"""Heading-aware chunking of extracted documents."""

from __future__ import annotations

import re

from mcpify.models import Chunk, ExtractedDoc

_HEADING = re.compile(r"^#{1,6}[ \t]+(.*?)(?:[ \t]+#+)?[ \t]*$")
_PARAGRAPH_BREAK = re.compile(r"\n[ \t]*\n")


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

    `max_chars` bounds the chunk body only, not the prefix.
    """
    if max_chars < 1:
        raise ValueError("max_chars must be positive")
    title = doc.title or ""
    chunks: list[Chunk] = []
    for section, body in _sections(doc.text):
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
