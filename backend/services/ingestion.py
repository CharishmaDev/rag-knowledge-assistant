import hashlib
from pathlib import PurePosixPath

from backend.config import Settings
from backend.schemas import Chunk, Document, UploadResult

from .chunker import chunk_text
from .document_loader import DocumentError, load_document
from .embeddings import Embedder
from .vector_store import VectorStore


def ingest(session: str, filename: str, data: bytes, settings: Settings, model: Embedder,
           store: VectorStore, size: int | None, overlap: int | None) -> UploadResult:
    name = PurePosixPath(filename.replace("\\", "/")).name[:255]
    digest = hashlib.sha256(data).hexdigest()
    existing = next((doc for doc in store.documents(session) if doc.id == digest), None)
    if existing:
        return UploadResult(name=name, status="duplicate", document=existing)
    pages, page_count = load_document(name, data, settings.max_document_chars)
    chunks = []
    for page, text in pages:
        for part in chunk_text(text, model.tokenizer, model.max_sequence_length,
                               size if size is not None else settings.chunk_size,
                               overlap if overlap is not None else settings.chunk_overlap):
            if len(chunks) == 5000:
                raise DocumentError("This document exceeds 5,000 chunks. Increase chunk size or reduce overlap.")
            chunks.append(Chunk(id=f"{digest}:{len(chunks) + 1}", document_id=digest,
                                name=name, page=page, text=part))
    if not chunks:
        raise DocumentError("The document contains no indexable tokens.")
    document = Document(id=digest, name=name, size=len(data), page_count=page_count,
                        chunk_count=len(chunks), preview="\n\n".join(text for _, text in pages)[:1800])
    vectors = model.encode([chunk.text for chunk in chunks])
    added = store.add(session, document, chunks, vectors, settings.max_documents)
    if not added:
        document = next((doc for doc in store.documents(session) if doc.id == digest), document)
    return UploadResult(name=name, status="indexed" if added else "duplicate", document=document)
