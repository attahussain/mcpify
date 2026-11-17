from pathlib import Path

import pytest

from mcpify.extract import ExtractionError, extract
from mcpify.models import RawDoc

FIXTURES = Path(__file__).parent / "fixtures" / "extract"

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
