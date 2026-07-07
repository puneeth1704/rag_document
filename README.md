# RAG Document Q&A Service

A retrieval-augmented generation (RAG) service built with FastAPI: ingest
documents, retrieve the most relevant chunks via FAISS similarity search,
and generate source-grounded answers with a swappable LLM backend.

## Why this design

Most RAG demos hardcode an OpenAI key and a hosted embedding model, which
means the demo can't run offline, in CI, or without a bill. This project
instead treats **embeddings** and **the LLM** as swappable providers behind
a small interface:

- `EMBEDDING_PROVIDER=local` (default) — deterministic feature-hashing
  embeddings, no model download, no API key. Good enough to demonstrate
  correct retrieval behavior and to run fully offline in CI.
- `EMBEDDING_PROVIDER=huggingface` — `sentence-transformers` models
  (e.g. `all-MiniLM-L6-v2`) for real semantic embeddings.
- `EMBEDDING_PROVIDER=openai` — OpenAI's embedding API.

- `LLM_PROVIDER=extractive` (default) — returns the most relevant retrieved
  passage directly; no API key needed, fully deterministic.
- `LLM_PROVIDER=openai` — generates a free-form, source-grounded answer via
  GPT-4o-mini (or any configured model).

Swap providers with an env var — no code changes needed. This mirrors how a
production system evolves: start cheap and offline, upgrade to hosted
models once budgets/API keys are in place.

## Features

- **FastAPI** async API for document ingestion and querying
- **FAISS** (`IndexFlatIP` on normalized vectors = cosine similarity) as the
  vector store
- **Sentence-boundary-aware chunking** with configurable size/overlap
- **Swappable embeddings and LLM** (local/offline, HuggingFace, OpenAI)
- **Answer validation** — flags ungrounded or low-vocabulary-overlap
  answers before they'd be surfaced to a user (a lightweight
  hallucination check)
- **Redis-backed query caching** (with automatic in-memory fallback if
  Redis isn't reachable) to avoid recomputing embeddings/LLM calls for
  repeated questions
- **Retrieval evaluation harness** (`app/rag/eval.py`) — scores hit@k
  against a labeled question set, the kind of check that should gate a
  RAG deploy
- **Docker Compose** (API + Redis)
- **GitHub Actions CI** — ruff, black, mypy, pytest

## Project structure

```
app/
  api/routes/        # documents.py (ingest/list/delete), query.py (ask)
  core/
    config.py         # pydantic-settings; all providers configured here
  rag/
    chunking.py        # sentence-aware text splitter
    embeddings.py       # EmbeddingProvider: local / huggingface / openai
    llm.py              # LLMProvider: extractive / openai
    prompts.py          # RAG prompt template + grounding validation
    vectorstore.py       # FAISS wrapper (add / search / delete)
    cache.py             # Redis + in-memory query cache
    pipeline.py           # orchestrates ingest() and query()
    eval.py               # hit@k retrieval evaluation harness
  schemas.py           # Pydantic request/response models
  main.py              # app factory, routers
tests/
  test_ingestion.py
  test_query.py
  test_eval.py
data/sample_docs/       # sample .txt file for manual testing
```

## Getting started

### Local (Docker)

```bash
docker compose up --build
```

API available at `http://localhost:8000`. Interactive docs at `/docs`.
Runs fully offline by default (local embeddings + extractive answers).

### Local (without Docker)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Redis is optional — if it's not running, the cache falls back to an
in-memory store automatically.

### Enabling real embeddings / a real LLM

```bash
pip install sentence-transformers   # for EMBEDDING_PROVIDER=huggingface
pip install openai                  # for LLM_PROVIDER=openai / EMBEDDING_PROVIDER=openai
```
Then set in `.env`:
```
EMBEDDING_PROVIDER=huggingface
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...
```

### Running tests

```bash
pytest -v
```

### Running the retrieval eval harness

```bash
python -m app.rag.eval
```

## API overview

| Method | Endpoint                     | Description                          |
|--------|-------------------------------|----------------------------------------|
| POST   | `/api/v1/documents/text`      | Ingest raw text                        |
| POST   | `/api/v1/documents/file`      | Ingest a `.txt` file upload             |
| GET    | `/api/v1/documents/`          | List ingested documents                |
| DELETE | `/api/v1/documents/{doc_id}`  | Remove a document from the index       |
| POST   | `/api/v1/query/`              | Ask a question, get a grounded answer  |

### Example

```bash
curl -X POST localhost:8000/api/v1/documents/text \
  -H "Content-Type: application/json" \
  -d '{"text": "FAISS is a library for efficient similarity search.", "source": "faiss_intro.txt"}'

curl -X POST localhost:8000/api/v1/query/ \
  -H "Content-Type: application/json" \
  -d '{"question": "What is FAISS used for?"}'
```

## Scaling notes

This template keeps the FAISS index and cache in-process for simplicity.
For a production, multi-instance deployment:

- Move the vector store to a managed service (Pinecone, Weaviate, pgvector)
  or a FAISS index backed by shared storage with `IndexIDMap` + IVF/HNSW
  for larger corpora
- Move document metadata (currently an in-memory dict) to Postgres
- Add authentication (JWT, matching the companion FastAPI production
  template) and per-user document scoping
- Add request-level rate limiting and streaming responses for longer LLM
  generations

## License

MIT
