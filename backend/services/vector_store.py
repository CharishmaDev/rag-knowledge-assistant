import hashlib
import logging
import sqlite3
from contextlib import contextmanager
from pathlib import Path

import faiss
import numpy as np

from backend.schemas import Chunk, Document, Source

logger = logging.getLogger(__name__)


class StoreError(RuntimeError):
    pass


class VectorStore:
    """Store document metadata, original vectors and FAISS snapshots in one transaction."""

    def __init__(self, path: Path, model: str):
        self.path = path
        self.model = model
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS documents (
                    session TEXT, id TEXT, payload TEXT NOT NULL, PRIMARY KEY (session, id));
                CREATE TABLE IF NOT EXISTS chunks (
                    session TEXT, document TEXT, id TEXT, payload TEXT NOT NULL, vector BLOB NOT NULL,
                    PRIMARY KEY (session, id),
                    FOREIGN KEY (session, document) REFERENCES documents(session, id) ON DELETE CASCADE);
                CREATE TABLE IF NOT EXISTS indexes (
                    session TEXT PRIMARY KEY, model TEXT NOT NULL, dimension INTEGER NOT NULL,
                    digest TEXT NOT NULL, snapshot BLOB NOT NULL);
                CREATE TABLE IF NOT EXISTS metrics (
                    session TEXT, kind TEXT, total REAL NOT NULL, count INTEGER NOT NULL,
                    PRIMARY KEY (session, kind));
            """)

    @contextmanager
    def connection(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def documents(self, session: str) -> list[Document]:
        with self.connection() as db:
            return [Document.model_validate_json(row[0]) for row in db.execute(
                "SELECT payload FROM documents WHERE session=? ORDER BY rowid", (session,)
            )]

    def _index(self, db, session):
        return db.execute(
            "SELECT model, dimension, digest, snapshot FROM indexes WHERE session=?", (session,)
        ).fetchone()

    def _check_model(self, record, dimension=None):
        if record and (record[0] != self.model or (dimension is not None and record[1] != dimension)):
            raise StoreError("The embedding model differs from the stored index. Clear and re-upload documents.")

    def _rebuild(self, db, session, dimension):
        vectors = [np.frombuffer(row[0], dtype="<f4") for row in db.execute(
            "SELECT vector FROM chunks WHERE session=? ORDER BY id", (session,)
        )]
        if not vectors:
            db.execute("DELETE FROM indexes WHERE session=?", (session,))
            return None
        if any(vector.shape != (dimension,) or not np.isfinite(vector).all() for vector in vectors):
            raise StoreError("Stored vectors are invalid. Clear and re-upload documents.")
        index = faiss.IndexFlatIP(dimension)
        index.add(np.stack(vectors))
        snapshot = faiss.serialize_index(index).tobytes()
        db.execute("INSERT OR REPLACE INTO indexes VALUES (?, ?, ?, ?, ?)", (
            session, self.model, dimension, hashlib.sha256(snapshot).hexdigest(), snapshot
        ))
        return index

    def add(self, session: str, document: Document, chunks: list[Chunk],
            vectors: np.ndarray, max_documents: int) -> bool:
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM documents WHERE session=? AND id=?",
                          (session, document.id)).fetchone():
                return False
            if db.execute("SELECT count(*) FROM documents WHERE session=?", (session,)).fetchone()[0] >= max_documents:
                raise StoreError("This knowledge base has reached its document limit.")
            dimension = vectors.shape[1]
            self._check_model(self._index(db, session), dimension)
            db.execute("INSERT INTO documents VALUES (?, ?, ?)", (session, document.id, document.model_dump_json()))
            db.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?, ?)", (
                (session, document.id, chunk.id, chunk.model_dump_json(), vector.astype("<f4", copy=False).tobytes())
                for chunk, vector in zip(chunks, vectors, strict=True)
            ))
            self._rebuild(db, session, dimension)
        return True

    def delete(self, session: str, document_id: str) -> bool:
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            record = self._index(db, session)
            self._check_model(record)
            deleted = db.execute("DELETE FROM documents WHERE session=? AND id=?", (session, document_id))
            if deleted.rowcount and record:
                self._rebuild(db, session, record[1])
            return bool(deleted.rowcount)

    def clear(self, session: str) -> None:
        with self.connection() as db:
            for table in ("documents", "indexes", "metrics"):
                db.execute(f"DELETE FROM {table} WHERE session=?", (session,))

    def search(self, session: str, vector: np.ndarray, top_k: int, threshold: float,
               document_id: str | None = None) -> list[Source]:
        with self.connection() as db:
            # A recovery write and document mutations must see the same chunk ordering.
            db.execute("BEGIN IMMEDIATE")
            record = self._index(db, session)
            if not record:
                return []
            _, dimension, digest, snapshot = record
            self._check_model(record, vector.shape[1])
            rows = db.execute(
                "SELECT document, payload FROM chunks WHERE session=? ORDER BY id", (session,)
            ).fetchall()
            index = None
            if hashlib.sha256(snapshot).hexdigest() == digest:
                try:
                    index = faiss.deserialize_index(np.frombuffer(snapshot, dtype=np.uint8))
                except RuntimeError:
                    logger.warning("event=faiss_snapshot_deserialization_failed")
            if index is None or index.ntotal != len(rows) or index.d != dimension or index.metric_type != faiss.METRIC_INNER_PRODUCT:
                logger.warning("event=faiss_snapshot_rebuild")
                index = self._rebuild(db, session, dimension)
            if not rows:
                return []
            scores, positions = index.search(vector, len(rows) if document_id else min(top_k, len(rows)))
            sources = []
            for score, position in zip(scores[0], positions[0], strict=True):
                if position < 0 or score < threshold:
                    continue
                owner, payload = rows[position]
                if document_id and owner != document_id:
                    continue
                chunk = Chunk.model_validate_json(payload)
                sources.append(Source(**chunk.model_dump(), score=float(np.clip(score, -1, 1))))
                if len(sources) == top_k:
                    break
            return sources

    def record(self, session: str, kind: str, milliseconds: float) -> None:
        with self.connection() as db:
            db.execute("""
                INSERT INTO metrics VALUES (?, ?, ?, 1)
                ON CONFLICT (session, kind) DO UPDATE SET total=total+excluded.total, count=count+1
            """, (session, kind, milliseconds))

    def averages(self, session: str) -> dict[str, float]:
        with self.connection() as db:
            return dict(db.execute("SELECT kind, total / count FROM metrics WHERE session=?", (session,)))
