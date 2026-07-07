import pytest_asyncio
from httpx import AsyncClient, ASGITransport

from app.main import app
from app.rag.pipeline import pipeline


@pytest_asyncio.fixture(autouse=True)
def reset_pipeline():
    # Each test gets a clean in-memory index/cache/doc registry so tests
    # don't leak state into one another.
    pipeline.vector_store.__init__(dim=pipeline.embedding_provider.dim)
    pipeline.documents.clear()
    yield


@pytest_asyncio.fixture
async def client():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac
