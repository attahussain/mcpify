"""Convert a RawDoc's bytes into plain text."""

from __future__ import annotations

import io
from collections.abc import Callable
from pathlib import PurePosixPath
from urllib.parse import urlparse

from .models import ExtractedDoc, RawDoc


class ExtractionError(Exception):
    """Raised when a payload cannot be turned into text."""


_DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
_XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
_PPTX = "application/vnd.openxmlformats-officedocument.presentationml.presentation"

_BY_CONTENT_TYPE = {
    "text/plain": "text",
    "text/markdown": "text",
    "text/x-markdown": "text",
    "text/html": "html",
    "application/xhtml+xml": "html",
    "application/pdf": "pdf",
    _DOCX: "docx",
    _XLSX: "xlsx",
    _PPTX: "pptx",
}

_BY_SUFFIX = {
    ".txt": "text",
    ".md": "text",
    ".markdown": "text",
    ".html": "html",
    ".htm": "html",
    ".pdf": "pdf",
    ".docx": "docx",
    ".xlsx": "xlsx",
    ".pptx": "pptx",
}


#: What ``extract`` can turn into text. A connector should discover only these, and a test in
#: tests/test_connector_folder.py holds the folder connector's list to them.
SUPPORTED_SUFFIXES: frozenset[str] = frozenset(_BY_SUFFIX)
SUPPORTED_CONTENT_TYPES: frozenset[str] = frozenset(_BY_CONTENT_TYPE)


def _decode(payload: bytes) -> str:
    return payload.decode("utf-8-sig")


def _text(payload: bytes) -> ExtractedDoc:
    return ExtractedDoc(text=_decode(payload), title=None, metadata={})


def _html(payload: bytes) -> ExtractedDoc:
    import trafilatura

    # Pass bytes so trafilatura detects the encoding (meta charset, BOM, etc.).
    text = trafilatura.extract(payload, favor_recall=True, include_comments=False)
    if not text:
        raise ValueError("no main content found")
    meta = trafilatura.extract_metadata(payload)
    return ExtractedDoc(text=text, title=(meta.title if meta else None) or None, metadata={})


def _pdf(payload: bytes) -> ExtractedDoc:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(payload))
    pages = [page.extract_text() or "" for page in reader.pages]
    info = reader.metadata
    title = (info.title if info else None) or None
    return ExtractedDoc(text="\n\n".join(pages), title=title, metadata={"pages": len(pages)})


def _docx(payload: bytes) -> ExtractedDoc:
    from docx import Document

    doc = Document(io.BytesIO(payload))
    parts = [p.text for p in doc.paragraphs if p.text]
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text for c in row.cells if c.text]
            if cells:
                parts.append(" | ".join(cells))
    return ExtractedDoc(
        text="\n".join(parts), title=doc.core_properties.title or None, metadata={}
    )


def _xlsx(payload: bytes) -> ExtractedDoc:
    from openpyxl import load_workbook

    wb = load_workbook(io.BytesIO(payload), read_only=True, data_only=True)
    try:
        parts: list[str] = []
        for ws in wb.worksheets:
            parts.append(f"# {ws.title}")
            for row in ws.iter_rows(values_only=True):
                cells = [str(c) for c in row if c is not None]
                if cells:
                    parts.append(" | ".join(cells))
        title = wb.properties.title or None
        return ExtractedDoc(text="\n".join(parts), title=title, metadata={"sheets": len(wb.worksheets)})
    finally:
        wb.close()


def _pptx(payload: bytes) -> ExtractedDoc:
    from pptx import Presentation

    prs = Presentation(io.BytesIO(payload))
    parts: list[str] = []
    for i, slide in enumerate(prs.slides, start=1):
        parts.append(f"# Slide {i}")
        for shape in slide.shapes:
            if shape.has_text_frame and shape.text_frame.text.strip():
                parts.append(shape.text_frame.text)
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame.text.strip():
            parts.append(slide.notes_slide.notes_text_frame.text)
    return ExtractedDoc(
        text="\n".join(parts),
        title=prs.core_properties.title or None,
        metadata={"slides": len(prs.slides)},
    )


_EXTRACTORS: dict[str, Callable[[bytes], ExtractedDoc]] = {
    "text": _text,
    "html": _html,
    "pdf": _pdf,
    "docx": _docx,
    "xlsx": _xlsx,
    "pptx": _pptx,
}


def _detect_kind(raw: RawDoc) -> str | None:
    mime = raw.content_type.split(";", 1)[0].strip().lower()
    kind = _BY_CONTENT_TYPE.get(mime)
    if kind:
        return kind
    path = urlparse(raw.uri).path or raw.uri
    return _BY_SUFFIX.get(PurePosixPath(path).suffix.lower())


def extract(raw: RawDoc) -> ExtractedDoc:
    """Extract plain text from ``raw``; every failure surfaces as ExtractionError."""
    try:
        kind = _detect_kind(raw)
    except ValueError as exc:  # e.g. malformed URI
        raise ExtractionError(f"cannot determine type of {raw.uri}: {exc}") from exc
    if kind is None:
        raise ExtractionError(
            f"unsupported content type {raw.content_type!r} for {raw.uri}"
        )
    try:
        return _EXTRACTORS[kind](raw.payload)
    except ExtractionError:
        raise
    except Exception as exc:  # library failures are many and varied by design
        raise ExtractionError(f"could not extract {kind} from {raw.uri}: {exc}") from exc
