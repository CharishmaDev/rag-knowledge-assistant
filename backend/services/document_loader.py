from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import pymupdf
from docx import Document
from docx.opc.exceptions import PackageNotFoundError
from lxml.etree import XMLSyntaxError

from .text_processor import normalize_text


class DocumentError(ValueError):
    pass


def load_document(name: str, data: bytes, max_chars: int) -> tuple[list[tuple[int | None, str]], int | None]:
    if not data:
        raise DocumentError("The file is empty.")
    suffix = Path(name).suffix.lower()
    pages = []
    size = 0

    def add(page: int | None, raw: str) -> None:
        nonlocal size
        size += len(raw)
        if size > max_chars:
            raise DocumentError("The document exceeds the extracted text limit.")
        if text := normalize_text(raw):
            pages.append((page, text))

    page_count = None
    try:
        if suffix == ".txt":
            decoded = data.decode("utf-8-sig")
            if "\x00" in decoded:
                raise DocumentError("TXT files must contain UTF-8 text.")
            add(None, decoded)
        elif suffix == ".pdf":
            with pymupdf.open(stream=data, filetype="pdf") as pdf:
                if pdf.needs_pass:
                    raise DocumentError("Password-protected PDFs are unsupported.")
                page_count = len(pdf)
                if page_count > 2000:
                    raise DocumentError("The PDF exceeds the 2,000 page limit.")
                for index, page in enumerate(pdf, start=1):
                    add(index, page.get_text(sort=True))
        elif suffix == ".docx":
            with ZipFile(BytesIO(data)) as archive:
                if sum(entry.file_size for entry in archive.infolist()) > 50 * 1024**2:
                    raise DocumentError("The expanded DOCX exceeds 50 MiB.")
            document = Document(BytesIO(data))
            for block in document.iter_inner_content():
                if hasattr(block, "text"):
                    add(None, block.text)
                else:
                    for row in block.rows:
                        add(None, " | ".join(cell.text for cell in row.cells))
            if pages:
                pages = [(None, "\n\n".join(text for _, text in pages))]
        else:
            raise DocumentError("Supported formats are PDF, DOCX, and UTF-8 TXT.")
    except (UnicodeError, pymupdf.FileDataError, BadZipFile, PackageNotFoundError, XMLSyntaxError, KeyError, RuntimeError) as exc:
        raise DocumentError("The file is corrupt or cannot be decoded.") from exc
    if not pages:
        raise DocumentError("No extractable text. Scanned PDFs require OCR before upload.")
    return pages, page_count
