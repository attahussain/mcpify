import io
import os
import zipfile
from pathlib import Path

import pytest

import mcpify.extract as extract_module
from mcpify.chunker import chunk_document
from mcpify.extract import ExtractionError, extract
from mcpify.models import RawDoc

FIXTURES = Path(__file__).parent / "fixtures" / "extract"

#: The content types these fixtures are presented with. Deliberately this module's own and
#: not an import of ``connectors.folder.CONTENT_TYPES``: the local definition shadowed that
#: import anyway, so the import was dead, and the two maps are held together by
#: ``test_connector_folder.py::test_the_connector_offers_only_formats_extraction_can_read``.
CONTENT_TYPES = {
    ".md": "text/markdown",
    ".html": "text/html",
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ".txt": "text/plain",
}


def load_fixture(name: str, content_type: str | None = None) -> RawDoc:
    payload = (FIXTURES / name).read_bytes()
    return RawDoc(
        uri=f"file:///{name}",
        title=None,
        payload=payload,
        content_type=content_type or CONTENT_TYPES[Path(name).suffix],
        content_hash="h",
    )


@pytest.mark.parametrize("name,expected_substring", [
    ("sample.md", "heading one"),
    ("sample.html", "body text"),
    ("sample.pdf", "pdf text"),
    ("sample.docx", "docx text"),
    ("sample.xlsx", "cell value"),
    ("sample.pptx", "slide text"),
    ("sample.txt", "plain text"),
])
def test_extract_returns_text_for_each_format(name, expected_substring):
    raw = load_fixture(name)
    assert expected_substring in extract(raw).text.lower()


def test_extract_html_drops_script_and_style():
    raw = load_fixture("with_script.html")
    text = extract(raw).text
    assert "alert(" not in text
    assert "color:red" not in text
    assert "visible paragraph" in text.lower()


def test_extract_raises_extraction_error_on_corrupt_payload():
    raw = RawDoc(uri="u", title=None, payload=b"%PDF-broken", content_type="application/pdf", content_hash="h")
    with pytest.raises(ExtractionError):
        extract(raw)


@pytest.mark.parametrize("name,title", [
    ("sample.docx", "Docx Title"),
    ("sample.xlsx", "Xlsx Title"),
    ("sample.pptx", "Pptx Title"),
])
def test_extract_title_from_office_metadata(name, title):
    assert extract(load_fixture(name)).title == title


def test_extract_html_title():
    # trafilatura prefers the page's h1 over <title>
    assert extract(load_fixture("sample.html")).title == "Sample"


def test_extract_falls_back_to_uri_suffix():
    raw = load_fixture("sample.docx", content_type="application/octet-stream")
    assert "docx text" in extract(raw).text.lower()


def test_content_type_params_are_ignored():
    raw = load_fixture("sample.txt", content_type="text/plain; charset=utf-8")
    assert "plain text" in extract(raw).text.lower()


def test_extract_unknown_type_raises():
    raw = RawDoc(uri="x.bin", title=None, payload=b"abc", content_type="application/x-nope", content_hash="h")
    with pytest.raises(ExtractionError):
        extract(raw)


@pytest.mark.parametrize("content_type", [
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "text/html",
    "text/plain",
])
def test_every_format_wraps_failures(content_type):
    raw = RawDoc(uri="u", title=None, payload=b"\xff\xfe\x00garbage", content_type=content_type, content_hash="h")
    with pytest.raises(ExtractionError):
        extract(raw)


def test_extract_html_non_utf8_encoding():
    raw = load_fixture("cp1252.html")
    with pytest.raises(UnicodeDecodeError):
        raw.payload.decode("utf-8")
    assert "café" in extract(raw).text.lower()


def test_malformed_uri_with_unknown_type_raises_extraction_error():
    raw = RawDoc(uri="http://[bad", title=None, payload=b"abc", content_type="application/x-nope", content_hash="h")
    with pytest.raises(ExtractionError):
        extract(raw)


# ---- sec-F2: an office document is paragraphs, not one blob -------------------------------
#
# ``_docx``, ``_xlsx`` and ``_pptx`` all ended in ``"\n".join(parts)``. ``chunker``'s
# ``_PARAGRAPH_BREAK`` is ``\n[ \t]*\n``, so a single newline is not a paragraph break and
# every office document arrived as ONE paragraph however it was really structured -- which
# sent it all down the hard-split path, cutting chunks mid-sentence at a fixed width and
# feeding the quadratic re-slicing that made a large one cost minutes. Only ``_pdf`` escaped,
# because it joins its pages with a blank line.


def _docx_bytes(paragraphs: list[str]) -> bytes:
    from docx import Document

    doc = Document()
    for text in paragraphs:
        doc.add_paragraph(text)
    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


def _raw(payload: bytes, content_type: str) -> RawDoc:
    return RawDoc(
        uri="file:///built.docx", title=None, payload=payload,
        content_type=content_type, content_hash="h",
    )


DOCX_TYPE = CONTENT_TYPES[".docx"]
XLSX_TYPE = CONTENT_TYPES[".xlsx"]
PPTX_TYPE = CONTENT_TYPES[".pptx"]


def test_docx_paragraphs_are_separated_by_a_blank_line():
    text = extract(_raw(_docx_bytes(["Alpha one.", "Bravo two.", "Charlie three."]), DOCX_TYPE)).text
    assert text == "Alpha one.\n\nBravo two.\n\nCharlie three."


def test_docx_paragraphs_survive_chunking_as_paragraphs():
    # The consequence, and the reason the join matters: with one newline the chunker saw a
    # single 1,100-character paragraph and hard-split it at a fixed width, cutting sentences
    # in half. With a blank line it packs whole paragraphs.
    paragraphs = [f"Paragraph {n} of the fictional depot handbook. " * 2 for n in range(12)]
    doc = extract(_raw(_docx_bytes(paragraphs), DOCX_TYPE))
    chunks = chunk_document(doc, doc_id="d", source_id="s", uri="u", max_chars=200)
    bodies = "\n\n".join(c.text for c in chunks)
    for paragraph in paragraphs:
        assert paragraph.strip() in bodies


def test_xlsx_rows_are_separated_by_a_blank_line():
    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.title = "Rota"
    ws.append(["Day", "Crew"])
    ws.append(["Monday", "Blue"])
    buffer = io.BytesIO()
    wb.save(buffer)
    text = extract(_raw(buffer.getvalue(), XLSX_TYPE)).text
    assert text == "# Rota\n\nDay | Crew\n\nMonday | Blue"


def test_pptx_slides_are_separated_by_a_blank_line():
    from pptx import Presentation

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    slide.shapes.title.text = "Muster points"
    buffer = io.BytesIO()
    prs.save(buffer)
    text = extract(_raw(buffer.getvalue(), PPTX_TYPE)).text
    assert text == "# Slide 1\n\nMuster points"


# ---- sec-F2: a zip that unpacks to far more than it contains -------------------------------


def _zip_docx(document_xml: bytes) -> bytes:
    """A .docx-shaped zip whose ``word/document.xml`` is whatever is handed in."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/'
            'package/2006/content-types"><Default Extension="xml" '
            'ContentType="application/xml"/></Types>',
        )
        zf.writestr("word/document.xml", document_xml)
    return buffer.getvalue()


def test_a_zip_that_expands_out_of_all_proportion_is_refused():
    # The security review built a 65 KB .docx whose document.xml inflated to 22 MB (339:1).
    # It took 67 s in extract alone and produced 9.2 million characters, which then went to
    # the chunker as one paragraph.
    bomb = _zip_docx(b"<w:document>" + b"a" * (40 * 1024 * 1024) + b"</w:document>")
    assert len(bomb) < 1024 * 1024, "the bomb must be small on disk or it proves nothing"
    with pytest.raises(ExtractionError) as raised:
        extract(_raw(bomb, DOCX_TYPE))
    assert "expands" in str(raised.value)


def test_a_zip_whose_contents_are_simply_enormous_is_refused(monkeypatch):
    # Incompressible, so the ratio check cannot be what catches this one: it is the absolute
    # cap. The shipped cap is MAX_UNPACKED_BYTES, which no real document comes near; the test
    # lowers it rather than building a fixture that big.
    monkeypatch.setattr(extract_module, "MAX_UNPACKED_BYTES", 1024 * 1024)
    big = _zip_docx(os.urandom(2 * 1024 * 1024))
    with pytest.raises(ExtractionError) as raised:
        extract(_raw(big, DOCX_TYPE))
    assert "unpacks" in str(raised.value)


def _understate(payload: bytes, member: bytes, declared: int) -> bytes:
    """``payload`` with ``member``'s uncompressed size rewritten to ``declared``, in both headers.

    The central directory entry and the local file header both carry the size, so a lie told
    in only one of them would be a different and weaker test. CRC and compressed size are left
    honest: the lie is about how big the member is, nothing else.
    """
    import struct

    data = bytearray(payload)
    position = data.find(b"PK\x01\x02")
    while position != -1:
        name_length = struct.unpack_from("<H", data, position + 28)[0]
        if bytes(data[position + 46 : position + 46 + name_length]) == member:
            struct.pack_into("<I", data, position + 24, declared)
            local = struct.unpack_from("<I", data, position + 42)[0]
            assert bytes(data[local : local + 4]) == b"PK\x03\x04"
            struct.pack_into("<I", data, local + 22, declared)
            return bytes(data)
        position = data.find(b"PK\x01\x02", position + 4)
    raise AssertionError(f"{member!r} not found in the archive")


def test_a_zip_that_lies_about_its_size_is_refused_by_the_crc_not_by_our_caps():
    """Ruling 25: pins a protection mcpify relies on and does not own.

    The caps read sizes from the central directory, which an archive can falsify, so a bomb
    that declares itself small passes ``_guard_zip``. What stops it is CPython's ``zipfile``:
    it reads a member only as far as its declared size and then checks the CRC, so the inflate
    stops early and the read fails. ``extract`` turns that into an ``ExtractionError``.

    Nothing in mcpify enforces this, which is why it is a test: if a dependency bump changed
    either half -- zipfile reading past the declared size, or python-docx reading members some
    other way -- this fails instead of the bomb quietly working again.
    """
    # A package python-docx will actually open -- relationships and all -- so the read reaches
    # document.xml. ``_zip_docx`` above has no relationships, which is enough for the caps
    # (they refuse before python-docx runs) but would fail here for an unrelated reason.
    word = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
    package = "http://schemas.openxmlformats.org/package/2006"
    office = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "[Content_Types].xml",
            f'<?xml version="1.0"?><Types xmlns="{package}/content-types">'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Default Extension="rels" '
            'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Override PartName="/word/document.xml" ContentType="application/vnd.'
            'openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>',
        )
        zf.writestr(
            "_rels/.rels",
            f'<?xml version="1.0"?><Relationships xmlns="{package}/relationships">'
            f'<Relationship Id="rId1" Type="{office}/officeDocument" '
            'Target="word/document.xml"/></Relationships>',
        )
        run = "<w:p><w:r><w:t>" + "a" * 40 + "</w:t></w:r></w:p>"
        zf.writestr(
            "word/document.xml",
            f'<?xml version="1.0"?><w:document {word}><w:body>'
            + run * 250_000
            + "</w:body></w:document>",
        )
    bomb = buffer.getvalue()
    with pytest.raises(ExtractionError, match="expands"):  # honest, the cap refuses it
        extract(_raw(bomb, DOCX_TYPE))
    liar = _understate(bomb, b"word/document.xml", 5000)
    extract_module._guard_zip(liar)  # the lie gets past our own check: that is the premise
    with pytest.raises(ExtractionError) as raised:
        extract(_raw(liar, DOCX_TYPE))
    assert "crc" in str(raised.value).lower()


def test_an_ordinary_office_document_is_not_refused():
    # The control: the caps must be invisible to a real document. A .docx of twelve
    # paragraphs is about 37 KB on disk and unpacks to a few times that.
    paragraphs = [f"Paragraph {n} of the fictional depot handbook." for n in range(12)]
    assert "Paragraph 11" in extract(_raw(_docx_bytes(paragraphs), DOCX_TYPE)).text
