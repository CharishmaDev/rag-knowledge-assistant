import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.config import Settings
from backend.routes import documents, health, query
from backend.services.embeddings import Embedder, EmbeddingUnavailable
from backend.services.llm_service import LLM, ProviderError
from backend.services.vector_store import StoreError, VectorStore

logger = logging.getLogger(__name__)


@dataclass
class Services:
    settings: Settings
    embedder: Embedder
    store: VectorStore
    llm: LLM


class UploadBodyLimit:
    def __init__(self, app, maximum: int):
        self.app = app
        self.maximum = maximum

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] != "/upload" or scope["method"] != "POST":
            await self.app(scope, receive, send)
            return
        length = dict(scope["headers"]).get(b"content-length", b"")
        if length.isdigit() and int(length) > self.maximum:
            await JSONResponse({"detail": "The upload batch is too large."}, 413)(scope, receive, send)
            return
        received = 0

        async def limited_receive():
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > self.maximum:
                raise HTTPException(413, "The upload batch is too large.")
            return message

        await self.app(scope, limited_receive, send)


def create_app(settings: Settings | None = None, *, embedder: Embedder | None = None) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.services = Services(
            settings, embedder or Embedder(settings.embedding_model, settings.embedding_device,
                                           settings.embedding_batch_size),
            VectorStore(settings.database, settings.embedding_model), LLM(settings),
        )
        yield

    app = FastAPI(title="RAG Knowledge Assistant", version="1.0.0", lifespan=lifespan)
    app.add_middleware(UploadBodyLimit, maximum=min(settings.max_upload_mb * 10 + 1, 101) * 1024**2)
    if settings.cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins,
                           allow_methods=["GET", "POST", "DELETE"],
                           allow_headers=["Content-Type", "X-Session-Token"])

    @app.exception_handler(ProviderError)
    async def provider_error(_: Request, error: ProviderError):
        logger.warning("event=provider_failure status=%d", error.status)
        return JSONResponse({"detail": str(error)}, status_code=error.status)

    @app.exception_handler(EmbeddingUnavailable)
    async def embedding_error(_: Request, error: EmbeddingUnavailable):
        logger.warning("event=embedding_unavailable")
        return JSONResponse({"detail": str(error)}, status_code=503)

    @app.exception_handler(StoreError)
    async def store_error(_: Request, error: StoreError):
        logger.warning("event=vector_store_failure")
        return JSONResponse({"detail": str(error)}, status_code=409)

    for router in (health.router, documents.router, query.router):
        app.include_router(router)
    return app


app = create_app()
