from time import perf_counter
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException

from backend.dependencies import services, session_id
from backend.schemas import Answer, QueryRequest, SearchRequest, SearchResult, SummaryRequest
from backend.services.rag_pipeline import answer_from_context
from backend.services.retriever import retrieve

router = APIRouter(tags=["retrieval and generation"])
Owner = Annotated[str, Depends(session_id)]
Services = Annotated[object, Depends(services)]


@router.post("/search", response_model=SearchResult)
def search(request: SearchRequest, owner: Owner, app: Services):
    return retrieve(owner, request, app.settings, app.embedder, app.store)


def run_query(request: QueryRequest, owner: str, app) -> Answer:
    started = perf_counter()
    result = retrieve(owner, request, app.settings, app.embedder, app.store)
    answer = answer_from_context(request, result, app.llm, started)
    app.store.record(owner, "response", answer.response_ms)
    return answer


@router.post("/query", response_model=Answer)
def query(request: QueryRequest, owner: Owner, app: Services):
    return run_query(request, owner, app)


@router.post("/summarize", response_model=Answer)
def summarize(request: SummaryRequest, owner: Owner, app: Services):
    document = next((doc for doc in app.store.documents(owner) if doc.id == request.document_id), None)
    if not document:
        raise HTTPException(404, "Document not found.")
    if app.settings.llm_provider == "retrieval":
        raise HTTPException(503, "Summarization requires a configured language model.")
    answer = run_query(QueryRequest(
        question="Summarize the key ideas in these excerpts in concise bullet points.",
        document_id=document.id, top_k=12, threshold=-1,
    ), owner, app)
    if answer.mode == "generated":
        answer.answer = f"Summary of {len(answer.sources)} of {document.chunk_count} document chunks.\n\n{answer.answer}"
    return answer
