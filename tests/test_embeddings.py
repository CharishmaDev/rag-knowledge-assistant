import numpy as np

from backend.services.chunker import chunk_text


def test_minilm_token_limit_and_embeddings(minilm):
    model = minilm.model
    text = "SQLite defines a write-ahead log for transactions. " * 110
    chunks = list(chunk_text(text, model.tokenizer, model.max_seq_length, 500, 100))
    assert len(chunks) > 1
    assert all(len(model.tokenizer(chunk)["input_ids"]) <= model.max_seq_length for chunk in chunks)
    vectors = minilm.encode(chunks)
    assert vectors.shape == (len(chunks), 384)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
