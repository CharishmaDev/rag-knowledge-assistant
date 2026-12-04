from io import BytesIO

import pymupdf
import pytest
from docx import Document

from backend.services.chunker import chunk_text
from backend.services.document_loader import DocumentError, load_document


def test_chunk_limit_overlap_and_content(tokenizer):
    words = [f"word{i}" for i in range(80)]
    chunks = list(chunk_text(" ".join(words), tokenizer, 20, 500, 5))
    assert all(len(tokenizer(chunk)["input_ids"]) <= 20 for chunk in chunks)
    assert chunks[0].split()[-5:] == chunks[1].split()[:5]
    assert set(" ".join(chunks).split()) == set(words)


def test_invalid_overlap(tokenizer):
    with pytest.raises(ValueError, match="Overlap"):
        list(chunk_text("text", tokenizer, 20, 500, 18))


def test_pdf_page_numbers_and_docx_tables():
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((20, 30), "First page")
        pdf.new_page().insert_text((20, 30), "Second page")
        assert load_document("paper.pdf", pdf.tobytes(), 10000) == (
            [(1, "First page"), (2, "Second page")], 2
        )
    document = Document()
    document.add_heading("Document title")
    document.add_table(rows=1, cols=1).cell(0, 0).text = "Table entry"
    buffer = BytesIO()
    document.save(buffer)
    assert load_document("paper.docx", buffer.getvalue(), 10000) == (
        [(None, "Document title\n\nTable entry")], None
    )


@pytest.mark.parametrize("filename,content", [
    ("empty.txt", b""), ("blank.txt", b"   "), ("file.pdf", b"damaged"),
    ("file.docx", b"damaged"), ("file.exe", b"unsupported"), ("invalid.txt", b"\xff"),
])
def test_invalid_documents(filename, content):
    with pytest.raises(DocumentError):
        load_document(filename, content, 10000)


def test_empty_scanned_pdf():
    with pymupdf.open() as pdf:
        pdf.new_page()
        with pytest.raises(DocumentError, match="OCR"):
            load_document("scan.pdf", pdf.tobytes(), 10000)
