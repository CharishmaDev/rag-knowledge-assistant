from functools import lru_cache
from threading import Lock

import numpy as np


class EmbeddingUnavailable(RuntimeError):
    pass


_LOAD_LOCK = Lock()


@lru_cache(maxsize=4)
def _load_model(name: str, device: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name, device=device, trust_remote_code=False)


class Embedder:
    def __init__(self, name: str, device: str, batch_size: int):
        self.name = name
        self.device = device
        self.batch_size = batch_size
        self._encode_lock = Lock()

    @property
    def model(self):
        try:
            with _LOAD_LOCK:
                return _load_model(self.name, self.device)
        except (OSError, ValueError, RuntimeError) as exc:
            raise EmbeddingUnavailable("Could not load the embedding model. Check its cache, network access, and device.") from exc

    @property
    def tokenizer(self):
        return self.model.tokenizer

    @property
    def max_sequence_length(self) -> int:
        return self.model.max_seq_length

    def encode(self, texts: list[str]) -> np.ndarray:
        model = self.model
        with self._encode_lock:
            vectors = np.ascontiguousarray(
                model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                             show_progress_bar=False), dtype=np.float32
            )
        expected = (len(texts), model.get_sentence_embedding_dimension())
        if vectors.shape != expected or not np.isfinite(vectors).all():
            raise EmbeddingUnavailable("The embedding model returned invalid vectors.")
        if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
            raise EmbeddingUnavailable("The embedding model returned non-unit vectors.")
        return vectors
