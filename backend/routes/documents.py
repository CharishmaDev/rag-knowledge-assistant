import logging
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from backend.dependencies import services, session_id
from backend.schemas import Document, UploadResult
from backend.services.ingestion import ingest

router = APIRouter(tags=["documents"])
logger = logging.getLogger(__name__)


@router.post("/upload", response_model=list[UploadResult])
async def upload(
    files: Annotated[list[UploadFile], File(min_length=1, max_length=10)],
    owner: Annotated[str, Depends(session_id)],
    app: Annotated[object, Depends(services)],
    chunk_size: Annotated[int | None, Form(ge=16, le=8192)] = None,
    chunk_overlap: Annotated[int | None, Form(ge=0, le=8191)] = None,
):
    maximum = app.settings.max_upload_mb * 1024**2
    results = []
    for item in files:
        name = item.filename or "Unnamed upload"
        data = await item.read(maximum + 1)
        if len(data) > maximum:
            results.append(UploadResult(name=name, status="rejected",
                                        error=f"File exceeds {app.settings.max_upload_mb} MiB."))
            continue
        try:
            result = await run_in_threadpool(ingest, owner, name, data, app.settings, app.embedder,
                                             app.store, chunk_size, chunk_overlap)
        except ValueError as exc:
            result = UploadResult(name=name, status="rejected", error=str(exc))
        logger.info("event=document_upload status=%s bytes=%d", result.status, len(data))
        results.append(result)
    return results


@router.get("/documents", response_model=list[Document])
def documents(owner: Annotated[str, Depends(session_id)], app: Annotated[object, Depends(services)]):
    return app.store.documents(owner)


@router.delete("/documents/{document_id}", status_code=204)
def delete(document_id: str, owner: Annotated[str, Depends(session_id)],
           app: Annotated[object, Depends(services)]):
    if not app.store.delete(owner, document_id):
        raise HTTPException(404, "Document not found.")


@router.delete("/knowledge-base", status_code=204)
def clear(owner: Annotated[str, Depends(session_id)], app: Annotated[object, Depends(services)]):
    app.store.clear(owner)
