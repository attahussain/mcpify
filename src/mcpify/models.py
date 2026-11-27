"""Core data models shared across mcpify."""

from __future__ import annotations

import hashlib
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class Source(BaseModel):
    id: str
    name: str
    type: str
    config: dict[str, Any] = Field(default_factory=dict)
    status: Literal["new", "indexing", "ready", "error"] = "new"
    last_refresh_at: datetime | None = None
    last_error: str | None = None
    doc_count: int = 0
    chunk_count: int = 0


class RawDoc(BaseModel):
    uri: str
    title: str | None = None
    payload: bytes
    content_type: str
    content_hash: str


class ExtractedDoc(BaseModel):
    text: str
    title: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    source_id: str
    title: str
    section: str
    text: str
    uri: str
    position: int

    @classmethod
    def make(
        cls,
        *,
        doc_id: str,
        source_id: str,
        title: str,
        section: str,
        text: str,
        uri: str,
        position: int,
    ) -> Chunk:
        """Build a chunk whose id is a pure function of ``doc_id`` and ``position``."""
        digest = hashlib.sha256(f"{doc_id}\x00{position}".encode("utf-8")).hexdigest()
        return cls(
            chunk_id=digest[:32],
            doc_id=doc_id,
            source_id=source_id,
            title=title,
            section=section,
            text=text,
            uri=uri,
            position=position,
        )


class SearchHit(BaseModel):
    chunk_id: str
    doc_id: str
    source_id: str
    title: str
    section: str
    uri: str
    snippet: str
    score: float
    #: How many spans the injection filter removed from the chunk text this snippet was
    #: windowed over -- not necessarily from inside the snippet itself. Non-zero means the
    #: text shown is not the text the document contains, which a client should be able to say
    #: out loud rather than pass off as a quotation. See :mod:`mcpify.guardrails`.
    redactions: int = 0
    #: How many spans the filter matched and **kept**, because they read as quoted, listed,
    #: indented or discussed rather than issued. The companion of ``redactions`` and
    #: deliberately not added to it: that one says the text was altered, this one says
    #: instruction-shaped text was left in place on purpose. Non-zero means the passage
    #: contains words shaped like an instruction which mcpify chose to preserve rather than
    #: censor -- a quoted phishing email, a style guide naming override phrases, or an
    #: injection wearing a bullet, all of which look alike to a pattern. Still never to be
    #: followed. See :class:`mcpify.guardrails.FilterResult`.
    flagged: int = 0
