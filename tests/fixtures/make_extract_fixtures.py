"""Regenerate the binary and text fixtures in tests/fixtures/extract/.

Run: python tests/fixtures/make_extract_fixtures.py
All content is fictional. No network access is used.
"""

from pathlib import Path

from docx import Document
from openpyxl import Workbook
from pptx import Presentation

OUT = Path(__file__).parent / "extract"


def make_pdf(text: str) -> bytes:
    """Build a minimal single-page PDF by hand (no extra dependency)."""
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        None,  # content stream, filled below
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    stream = f"BT /F1 18 Tf 20 100 Td ({text}) Tj ET".encode()
    objs[3] = b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream"
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objs) + 1,
        xref,
    )
    return bytes(out)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sample.md").write_text(
        "# Heading One\n\nSome markdown body.\n", encoding="utf-8"
    )
    (OUT / "sample.txt").write_text("Plain text document.\n", encoding="utf-8")
    (OUT / "sample.html").write_text(
        "<html><head><title>Sample Page</title></head><body>"
        "<nav>menu</nav><article><h1>Sample</h1>"
        "<p>This is the body text of the article. It has enough words to look "
        "like real main content for the extractor, with several sentences. "
        "The fictional Acme Widget team publishes notes here.</p></article>"
        "</body></html>",
        encoding="utf-8",
    )
    (OUT / "with_script.html").write_text(
        "<html><head><title>Scripted</title><style>p{color:red}</style></head>"
        "<body><article><h1>Scripted</h1>"
        "<p>Visible paragraph text for the fictional Acme Widget handbook, "
        "long enough to be treated as main content by the extractor.</p>"
        "<script>alert('boom');</script></article></body></html>",
        encoding="utf-8",
    )
    (OUT / "cp1252.html").write_bytes(
        (
            '<html><head><meta charset="windows-1252"><title>Café</title></head>'
            "<body><article><h1>Café notes</h1>"
            "<p>The fictional Acme Widget team met at the café to review the "
            "handbook, with enough words for the extractor to treat this as main "
            "content of the page.</p></article></body></html>"
        ).encode("cp1252")
    )
    (OUT / "sample.pdf").write_bytes(make_pdf("PDF text sample"))

    doc = Document()
    doc.core_properties.title = "Docx Title"
    doc.add_paragraph("Docx text sample")
    table = doc.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Table cell"
    table.rows[0].cells[1].text = "Other cell"
    doc.save(OUT / "sample.docx")

    wb = Workbook()
    wb.properties.title = "Xlsx Title"
    ws = wb.active
    ws.title = "Sheet One"
    ws.append(["Header", "Value"])
    ws.append(["row", "Cell value"])
    wb.save(OUT / "sample.xlsx")

    prs = Presentation()
    prs.core_properties.title = "Pptx Title"
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    slide.shapes.title.text = "Slide text"
    prs.save(OUT / "sample.pptx")


if __name__ == "__main__":
    main()
