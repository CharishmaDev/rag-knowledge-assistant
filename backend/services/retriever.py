from time import perf_counter

import numpy as np

from backend.config import Settings
from backend.schemas import QueryRequest, SearchRequest, SearchResult
from .embeddings import Embedder
from .vector_store import VectorStore


def retrieve(session: str, request: SearchRequest, settings: Settings, model: Embedder,
             store: VectorStore) -> SearchResult:
    started = perf_counter()
    sources = []
    if store.documents(session):
        previous = request.previous_questions[-1:] if isinstance(request, QueryRequest) else []
        vectors = model.encode([request.question, *previous])
        vector = vectors[:1].copy()
        if previous:
            # Preserve the current question's influence for topic changes and short follow-ups.
            vector += (0.55 if len(request.question.split()) <= 8 else 0.15) * vectors[1]
            vector /= np.linalg.norm(vector, axis=1, keepdims=True)
        threshold = settings.similarity_threshold if request.threshold is None else request.threshold
        sources = store.search(session, vector, request.top_k or settings.top_k, threshold, request.document_id)
    elapsed = round((perf_counter() - started) * 1000, 2)
    store.record(session, "retrieval", elapsed)
    return SearchResult(sources=sources, retrieval_ms=elapsed)
