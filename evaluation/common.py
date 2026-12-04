import json
from pathlib import Path

from backend.config import Settings
from backend.services.embeddings import Embedder
from backend.services.ingestion import ingest
from backend.services.vector_store import VectorStore

ROOT = Path(__file__).resolve().parents[1]
CASES = json.loads((ROOT / "evaluation/test_dataset.json").read_text(encoding="utf-8"))
RESULTS = ROOT / "evaluation/results"


def build(settings: Settings):
    embedder = Embedder(settings.embedding_model, settings.embedding_device, settings.embedding_batch_size)
    store = VectorStore(settings.database, settings.embedding_model)
    for path in sorted((ROOT / "data/sample").glob("*.txt")):
        ingest("evaluation", path.name, path.read_bytes(), settings, embedder, store, None, None)
    return embedder, store


def relevant(case, source):
    return source.name == case["file"] and " ".join(case["passage"].lower().split()) in (
        " ".join(source.text.lower().split())
    )
