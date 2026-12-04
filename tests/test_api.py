from fastapi.testclient import TestClient

from backend.config import Settings
from backend.main import create_app
from backend.services.rag_pipeline import INSUFFICIENT

OWNER = {"X-Session-Token": "a" * 64}
OTHER = {"X-Session-Token": "b" * 64}


def exercise_workflow(client, sample_dir):
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/documents").status_code == 422
    assert client.post("/query", headers=OWNER, json={"question": " "}).status_code == 422
    assert client.post("/query", headers=OWNER, json={"question": "What is WAL?"}).json()["answer"] == INSUFFICIENT
    files = [("files", (path.name, path.read_bytes())) for path in sorted(sample_dir.glob("*.txt"))]
    response = client.post("/upload", headers=OWNER, files=files)
    assert response.status_code == 200, response.text
    assert [item["status"] for item in response.json()] == ["indexed"] * 3
    assert client.post("/upload", headers=OWNER, files=files[:1]).json()[0]["status"] == "duplicate"
    assert client.get("/documents", headers=OTHER).json() == []
    question = {"question": "What does a SQLite WAL checkpoint do?", "threshold": 0.25}
    result = client.post("/query", headers=OWNER, json=question).json()
    assert result["mode"] == "retrieval"
    assert result["sources"][0]["name"] == "sqlite.txt"
    assert "checkpoint" in result["sources"][0]["text"].lower()
    document = result["sources"][0]["document_id"]
    assert client.delete(f"/documents/{document}", headers=OTHER).status_code == 404
    assert client.get("/stats", headers=OWNER).json()["documents"] == 3
    assert client.delete(f"/documents/{document}", headers=OWNER).status_code == 204
    assert all(source["document_id"] != document for source in
               client.post("/search", headers=OWNER, json=question).json()["sources"])
    assert client.delete("/knowledge-base", headers=OWNER).status_code == 204
    assert client.get("/stats", headers=OWNER).json()["index_status"] == "empty"


def test_offline_api_pipeline(tmp_path, offline_embedder, sample_dir):
    settings = Settings(database=tmp_path / "db", embedding_model=offline_embedder.name)
    with TestClient(create_app(settings, embedder=offline_embedder)) as client:
        exercise_workflow(client, sample_dir)


def test_real_model_api_pipeline(tmp_path, minilm, sample_dir):
    settings = Settings(database=tmp_path / "db", embedding_model=minilm.name)
    with TestClient(create_app(settings, embedder=minilm)) as client:
        exercise_workflow(client, sample_dir)


def test_upload_validation(tmp_path):
    with TestClient(create_app(Settings(database=tmp_path / "db", max_upload_mb=1))) as client:
        files = [("files", ("too-big.txt", b"x" * (1024**2 + 1))), ("files", ("unsupported.exe", b"x"))]
        response = client.post("/upload", headers=OWNER, files=files)
        assert response.status_code == 200
        assert all(result["status"] == "rejected" for result in response.json())
        assert client.post("/upload", headers=OWNER, content=b"x" * (12 * 1024**2)).status_code == 413
