from typing import Annotated

from fastapi import APIRouter, Depends

from backend.dependencies import services, session_id
from backend.schemas import Health, Stats

router = APIRouter(tags=["status"])


@router.get("/health", response_model=Health)
def health(app: Annotated[object, Depends(services)]):
    return Health(status="ok", llm_provider=app.settings.llm_provider)


@router.get("/stats", response_model=Stats)
def stats(owner: Annotated[str, Depends(session_id)], app: Annotated[object, Depends(services)]):
    documents = app.store.documents(owner)
    chunks = sum(doc.chunk_count for doc in documents)
    averages = app.store.averages(owner)
    return Stats(documents=len(documents), chunks=chunks, embeddings=chunks,
                 embedding_model=app.settings.embedding_model, index_status="ready" if chunks else "empty",
                 average_retrieval_ms=averages.get("retrieval"), average_response_ms=averages.get("response"))
