from fastapi import FastAPI

from app.api.routes import documents, query
from app.core.config import settings

app = FastAPI(
    title=settings.PROJECT_NAME,
    version="1.0.0",
    description="RAG-powered document Q&A service: ingest text, retrieve "
    "relevant chunks via FAISS similarity search, and generate "
    "source-grounded answers with a swappable LLM backend.",
)

app.include_router(documents.router, prefix="/api/v1/documents", tags=["documents"])
app.include_router(query.router, prefix="/api/v1/query", tags=["query"])


@app.get("/health", tags=["health"])
async def health_check():
    return {"status": "ok"}
