from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints

Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class Document(BaseModel):
    id: str
    name: str
    size: int
    page_count: int | None
    chunk_count: int
    preview: str


class UploadResult(BaseModel):
    name: str
    status: Literal["indexed", "duplicate", "rejected"]
    document: Document | None = None
    error: str | None = None


class Chunk(BaseModel):
    id: str
    document_id: str
    name: str
    page: int | None
    text: str


class Source(Chunk):
    score: float


class SearchRequest(BaseModel):
    question: Question
    top_k: int | None = Field(None, ge=1, le=20)
    threshold: float | None = Field(None, ge=-1, le=1)
    document_id: str | None = Field(None, pattern=r"^[0-9a-f]{64}$")


class QueryRequest(SearchRequest):
    previous_questions: list[Question] = Field(default_factory=list, max_length=5)


class SummaryRequest(BaseModel):
    document_id: str = Field(pattern=r"^[0-9a-f]{64}$")


class SearchResult(BaseModel):
    sources: list[Source]
    retrieval_ms: float


class Answer(SearchResult):
    answer: str
    mode: Literal["generated", "retrieval", "insufficient"]
    response_ms: float


class Health(BaseModel):
    status: Literal["ok"]
    llm_provider: str


class Stats(BaseModel):
    documents: int
    chunks: int
    embeddings: int
    embedding_model: str
    index_status: Literal["ready", "empty"]
    average_retrieval_ms: float | None
    average_response_ms: float | None
