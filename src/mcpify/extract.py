"""Convert a RawDoc's bytes into plain text.

Two things here are about what happens *after* extraction, and both were costing more than
the document was worth.

**Paragraphs, not one blob.** Every extractor joins its parts with a blank line.
``chunker._PARAGRAPH_BREAK`` is ``\\n[ \\t]*\\n``, so a single newline is not a paragraph
break -- and ``_docx``, ``_xlsx`` and ``_pptx`` all used one, which meant every office
document arrived as a single paragraph however it was really structured. The chunker then had
nothing to pack and sent the whole thing down the hard-split path, cutting chunks mid-sentence
at a fixed width and (before that was made linear) paying quadratic re-slicing for a large
file. Only ``_pdf`` escaped, because it already joined its pages with a blank line.

**A zip is checked before it is opened.** A hand-built 65 KB ``.docx`` whose
``word/document.xml`` inflated to 22 MB took 67 seconds in here alone and produced 9.2 million
characters. :data:`MAX_UNPACKED_BYTES` and :data:`MAX_EXPANSION_RATIO` are both checked, each
catching what the other does not: the ratio catches a small file that unpacks out of all
proportion, the absolute size catches a large one that simply holds too much. Both are read
from the zip's central directory, which is cheap and is what a well-formed archive declares.

A hostile archive that *lies* about its member sizes passes both caps, and is still stopped --
by CPython's ``zipfile``, not by anything here. It reads a member only as far as the declared
size and then checks the CRC, so an understated member stops inflating early and fails the
check; :func:`extract` reports that as an :class:`ExtractionError`. Measured: a 289:1 bomb
declaring itself 5000 bytes was refused in 0.3 s with memory flat (Ruling 25). So the caps are
not the last line; they are the cheap first one, refusing an honest bomb before any inflate.
A bounded read of every member would only duplicate the standard library. What it would buy
instead is independence from it, and that is what
``test_a_zip_that_lies_about_its_size_is_refused_by_the_crc_not_by_our_caps`` is for: if a
dependency bump removed the protection, the test fails rather than the bomb quietly working.
"""

from __future__ import annotations

import io
import zipfile
from collections.abc import Callable
from pathlib import PurePosixPath
from urllib.parse import urlparse

from .models import ExtractedDoc, RawDoc


class ExtractionError(Exception):
    """Raised when a payload cannot be turned into text."""


#: The most a zip-based format (docx, xlsx, pptx) may unpack to, across every member. Sixty-
#: four megabytes of text is tens of thousands of pages; nothing a person writes comes near
#: it, and the connector's own file-size limit bounds the compressed side.
MAX_UNPACKED_BYTES = 64 * 1024 * 1024

#: The most a zip may unpack to as a multiple of its own size. Office XML is repetitive and
#: compresses perhaps 20:1; the measured bomb was 339:1. A hundred and twenty leaves real
#: documents alone and still refuses one built to expand.
MAX_EXPANSION_RATIO = 120


def _guard_zip(payload: bytes) -> None:
    """Refuse a zip that declares more content than mcpify will unpack. See the docstring."""
    try:
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            unpacked = sum(info.file_size for info in archive.infolist())
    except zipfile.BadZipFile as exc:
        raise ExtractionError(f"not a readable zip archive: {exc}") from exc
    if unpacked > MAX_UNPACKED_BYTES:
        raise ExtractionError(
            f"refusing a document that unpacks to {unpacked} bytes, over the "
            f"{MAX_UNPACKED_BYTES}-byte limit"
        )
    if payload and unpacked / len(payload) > MAX_EXPANSION_RATIO:
        raise ExtractionError(
            f"refusing a document that expands {unpacked / len(payload):.0f} times, over the "
            f"{MAX_EXPANSION_RATIO}x limit"
        )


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

    _guard_zip(payload)
    doc = Document(io.BytesIO(payload))
    parts = [p.text for p in doc.paragraphs if p.text]
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text for c in row.cells if c.text]
            if cells:
                parts.append(" | ".join(cells))
    # A blank line between parts, not one newline: see the module docstring. A paragraph in
    # the document has to be a paragraph to the chunker.
    return ExtractedDoc(
        text="\n\n".join(parts), title=doc.core_properties.title or None, metadata={}
    )


def _xlsx(payload: bytes) -> ExtractedDoc:
    from openpyxl import load_workbook

    _guard_zip(payload)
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
        return ExtractedDoc(
            text="\n\n".join(parts), title=title, metadata={"sheets": len(wb.worksheets)}
        )
    finally:
        wb.close()


def _pptx(payload: bytes) -> ExtractedDoc:
    from pptx import Presentation

    _guard_zip(payload)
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
        text="\n\n".join(parts),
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
