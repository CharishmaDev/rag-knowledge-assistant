import numpy as np
import pytest

from backend.schemas import Chunk, Document
from backend.services.vector_store import StoreError, VectorStore


def test_persistence_repair_filter_and_delete(tmp_path):
    store = VectorStore(tmp_path / "db", "embedding")
    for number, vector in enumerate(([1, 0], [0, 1]), 1):
        key = str(number)
        doc = Document(id=key, name=key, size=1, page_count=None, chunk_count=1, preview=key)
        chunk = Chunk(id=key, document_id=key, name=key, page=None, text=key)
        assert store.add("session", doc, [chunk], np.array([vector], dtype=np.float32), 2)
        assert not store.add("session", doc, [chunk], np.array([vector], dtype=np.float32), 2)
    with store.connection() as db:
        db.execute("UPDATE indexes SET snapshot=?", (b"corrupt",))
    reopened = VectorStore(store.path, "embedding")
    query = np.array([[1, 0]], dtype=np.float32)
    assert reopened.search("other", query, 1, -1) == []
    assert reopened.search("session", query, 1, 0.2)[0].id == "1"
    assert reopened.search("session", query, 1, -1, document_id="2")[0].id == "2"
    with pytest.raises(StoreError, match="differs"):
        VectorStore(store.path, "other-model").search("session", query, 1, -1)
    assert reopened.delete("session", "1")
    assert reopened.search("session", query, 1, 0.2) == []
    reopened.clear("session")
    assert reopened.documents("session") == []
