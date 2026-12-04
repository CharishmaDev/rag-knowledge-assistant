---
title: RAG Knowledge Assistant
emoji: 📚
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
license: agpl-3.0
---

# RAG Knowledge Assistant

Search PDF, DOCX, and TXT documents with natural language and inspect the evidence behind each answer. Retrieval works on CPU without an API key. Configure Ollama for local generation or use Groq or Gemini for hosted generation.

Long documents are hard to query with keyword search alone. This project embeds passages, retrieves semantically related evidence, and gives a language model only that evidence for answering. Each citation links to an inspectable passage with a document name, chunk ID, similarity score, and PDF page when available.

![Knowledge Assistant workspace with document upload and a new conversation](docs/workspace.png)

## Architecture

```mermaid
flowchart LR
    UI["Streamlit"] --> API["FastAPI"]
    API --> Parse["PDF / DOCX / TXT extraction"]
    Parse --> Chunk["Overlapping, tokenizer-bounded chunks"]
    Chunk --> Model["Sentence Transformers MiniLM"]
    Model --> Store["FAISS IndexFlatIP and SQLite"]
    API --> Query["Query embedding and thresholding"]
    Query --> Store
    Store --> Evidence["Retrieved passages"]
    Evidence --> LLM["Optional Ollama / Groq / Gemini"]
    Evidence --> UI
    LLM --> Check["Verify citation identifiers"]
    Check --> UI
```

- **Ingestion** uses PyMuPDF and python-docx. SHA-256 detects duplicate files within a session. Normalized embeddings and a serialized FAISS index are committed with metadata in SQLite. A corrupt index snapshot is rebuilt from the retained vectors.
- **Chunking** uses the actual embedding tokenizer. With MiniLM's 256-token limit and two special tokens, the requested 500-token size is capped at 254 content tokens. Overlap defaults to 100. Each emitted substring is retokenized to catch differences at token boundaries.
- **Retrieval** uses normalized float32 vectors with exact FAISS inner-product search. Cosine similarity ranks passages and can be filtered by threshold and document. Previous user questions can inform retrieval for follow-ups. Prior answers never enter the evidence.
- **Generation** passes untrusted excerpts as data and instructs the model to cite only retrieved evidence. The backend rejects missing or out-of-range citation identifiers. Citation validation verifies source identity. Human review is needed to verify whether each claim follows from its cited passage.

## Run locally or in VS Code

Use Python 3.12, Bash, and an internet connection for dependency installation and the first model download. Windows users can run these commands in WSL or use Docker.

```bash
bash scripts/install.sh
cp .env.example .env
bash scripts/start.sh
```

Open Streamlit at `http://localhost:8501`. FastAPI Swagger is at `http://localhost:8010/docs`. Stop both processes with Ctrl+C. Configure `API_PORT` and `STREAMLIT_SERVER_PORT` in the shell to change ports.

Upload the files under [data/sample](data/sample), click **Index documents**, then ask “What does a SQLite WAL checkpoint do?” or “How should vectors be prepared for cosine similarity with FAISS IndexFlatIP?” The sample notes cite public technical documentation. They are only indexed when you upload them.

To prefetch MiniLM or prepare a model cache for offline use:

```bash
HF_HUB_DISABLE_XET=1 .venv/bin/python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu')"
```

Set `HF_HUB_OFFLINE=1` after caching, or set `EMBEDDING_MODEL` to a local Sentence Transformers snapshot directory. Model downloads require `huggingface.co` and its artifact CDN on restricted networks. Clear and reindex a session when changing embedding models.

## Configure generation

Edit the ignored `.env` locally. On hosted platforms, use their secrets or environment-variable settings.

| Mode | Settings | Behavior |
| --- | --- | --- |
| Retrieval | `LLM_PROVIDER=retrieval` | Semantic search and excerpts with scores. No LLM required. |
| Ollama | `LLM_PROVIDER=ollama`, `LLM_MODEL=qwen2.5:1.5b` | Local generation. Install [Ollama](https://ollama.com/), run `ollama pull qwen2.5:1.5b`, then start `ollama serve` if it is not already running. |
| Groq | `LLM_PROVIDER=groq`, `GROQ_API_KEY` | Hosted generation. Default model is `llama-3.1-8b-instant`. |
| Gemini | `LLM_PROVIDER=gemini`, `GEMINI_API_KEY` | Hosted generation. Default model is `gemini-2.5-flash`. |

Provider model availability and quotas can change. Ollama defaults to `OLLAMA_URL=http://127.0.0.1:11434`. Hosted generation sends questions and retrieved excerpts to the configured provider.

| Setting | Default | Purpose |
| --- | --- | --- |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Hugging Face ID or local snapshot path |
| `EMBEDDING_DEVICE` | `cpu` | Use `cuda` with a compatible GPU and GPU-enabled PyTorch installation |
| `EMBEDDING_BATCH_SIZE` | `32` | Passages encoded per batch |
| `CHUNK_SIZE`, `CHUNK_OVERLAP` | `500`, `100` | Requested chunk and overlap lengths in tokens |
| `TOP_K`, `SIMILARITY_THRESHOLD` | `5`, `0.30` | Retrieval limit and minimum cosine similarity |
| `MAX_UPLOAD_MB`, `MAX_DOCUMENTS` | `20`, `50` | File size in MiB and document count per session |
| `DATABASE` | `.runtime/knowledge.sqlite3` | Persistent vectors, text, metadata, and aggregate timings |
| `CORS_ORIGINS` | `[]` | JSON array of allowed origins for direct browser clients |

## API

All routes except `/health` require an `X-Session-Token` header containing 64 lowercase hexadecimal characters. Generate a token with `python -c 'import secrets; print(secrets.token_hex(32))'`. Store it securely and reuse it for calls to the same knowledge base. Streamlit generates its own token per browser session.

| Method | Route | Action |
| --- | --- | --- |
| GET | `/health` | Process health and configured provider |
| POST | `/upload` | Index repeated multipart `files`, optionally set `chunk_size` and `chunk_overlap` |
| GET | `/documents` | List indexed documents and previews |
| DELETE | `/documents/{id}` | Delete one document |
| POST | `/search` | Retrieve ranked passages |
| POST | `/query` | Retrieve passages and optionally generate a cited answer |
| POST | `/summarize` | Generate a cited summary from up to 12 retrieved chunks of one document |
| GET | `/stats` | Counts and average latencies |
| DELETE | `/knowledge-base` | Clear the current session's documents and metrics |

```bash
api=http://localhost:8010
token="$(python -c 'import secrets; print(secrets.token_hex(32))')"
curl -fsS -H "X-Session-Token: $token" -F 'files=@data/sample/sqlite.txt' "$api/upload"
curl -fsS -H "X-Session-Token: $token" -H 'Content-Type: application/json' \
  -d '{"question":"What does a WAL checkpoint do?","top_k":5}' "$api/query"
```

## Deploy

- **GitHub Codespaces.** Create a codespace from this repository. The dev container installs the CPU dependencies via `postCreateCommand`. Run `bash scripts/start.sh` and open port **8501** from the Ports tab. Keep it private when uploading private documents.
- **Docker Compose.** Run `docker compose up --build` and open `http://localhost:8501`. The named volume keeps the database and embedding model cache. For Ollama running on the host, make its listener reachable to the container and configure `OLLAMA_URL`. The default Compose URL is `http://host.docker.internal:11434`.
- **Hugging Face Spaces.** Create a Docker Space and upload this repository. The included Dockerfile binds Streamlit to port **7860** and keeps FastAPI internal. Use Space secrets for hosted keys. For data to survive rebuilds, configure persistent storage and set `DATABASE` and `HF_HOME` to paths on the mounted volume. A private Space or an authentication layer is appropriate for nonpublic documents.
- **Other container platforms.** Build the Dockerfile, expose only the Streamlit port, mount persistent storage, and configure secrets and network access for the chosen provider.

## Tests and evaluation

```bash
OMP_NUM_THREADS=2 .venv/bin/python -m pytest -q
HF_HUB_DISABLE_XET=1 TEST_MINILM=sentence-transformers/all-MiniLM-L6-v2 \
  OMP_NUM_THREADS=2 .venv/bin/python -m pytest -q
.venv/bin/python -m evaluation.evaluate_retrieval
.venv/bin/python -m evaluation.evaluate_generation
.venv/bin/python -m evaluation.evaluate_generation --reviewed evaluation/results/generation_review.csv
```

The offline suite exercises API, format parsing, chunking, session isolation, persistence, FAISS recovery, and citation guards. Its offline API integration uses a Sentence Transformers bag-of-words module instead of pretrained MiniLM. The second command enables the two tests that use pretrained MiniLM. GitHub Actions enables them by default.

The retrieval benchmark uses six annotated questions about three public documentation notes. It compares requested chunk sizes, overlaps, and top-k settings and reports precision, recall, hit rate, MRR, and latency. Each case has one annotated passage. Repeated overlapping hits count once. Results are written to `evaluation/results/` as CSV and a Matplotlib chart.

Generation evaluation records real LLM responses with and without retrieval. The review CSV includes reference answers, actual excerpts, latency, an identifier check, and context precision and recall calculated against the annotated passage. Complete the remaining review fields using values from 0 to 1. Rate answer relevance against the question, faithfulness against the supplied excerpts or reference evidence, hallucination by the presence of unsupported factual claims, and citation correctness by whether cited passages support the attached claims. The aggregation command rejects incomplete reviews. Baseline citation and context metrics are inapplicable.

The initial cloud run passed 17 tests with two pretrained-model tests skipped. Chromium verified document upload, search, source inspection, regeneration, and deletion through Streamlit and FastAPI with the offline test encoder. The cloud proxy denied access to the pretrained model, so no MiniLM benchmark scores or generation scores are reported.

## Scope and limitations

- This is a CPU-friendly, single-instance MVP. Use a private deployment for real documents. Public service operation needs authentication, quotas, retention controls, and isolation beyond per-session bearer tokens.
- Streamlit conversations and its token live in server-side browser-session state. Keep an API token to access a knowledge base across sessions. Uploaded excerpts and embeddings are persisted and should be treated as sensitive data.
- Scanned PDFs require OCR first. DOCX and TXT have no reliable pagination. Retrieval quality varies with domain, query phrasing, file extraction quality, and threshold.
- Small local language models can misread evidence. Verify consequential claims against the passages. Exact FAISS search and full snapshot rebuilds are designed for smaller collections.
- Potential follow-on work includes OCR, cross-encoder reranking, hybrid lexical/semantic retrieval, streaming, and a labeled dataset with multiple relevant passages per question.

The project uses AGPL-3.0 to align with its PyMuPDF dependency. See [LICENSE](LICENSE).
