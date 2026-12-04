from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database: Path = Path(".runtime/knowledge.sqlite3")
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_device: str = "cpu"
    embedding_batch_size: int = Field(32, ge=1, le=256)
    chunk_size: int = Field(500, ge=16, le=8192)
    chunk_overlap: int = Field(100, ge=0, le=8191)
    max_upload_mb: int = Field(20, ge=1, le=100)
    max_document_chars: int = Field(1_000_000, ge=1000)
    max_documents: int = Field(50, ge=1)
    top_k: int = Field(5, ge=1, le=20)
    similarity_threshold: float = Field(0.30, ge=-1, le=1)
    cors_origins: list[str] = []
    llm_provider: Literal["retrieval", "ollama", "groq", "gemini"] = "retrieval"
    llm_model: str = ""
    groq_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None
    ollama_url: str = "http://127.0.0.1:11434"
    llm_timeout: float = Field(120, gt=0)
