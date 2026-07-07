import pytest


@pytest.mark.asyncio
async def test_ingest_text(client):
    response = await client.post(
        "/api/v1/documents/text",
        json={
            "text": "The mitochondria is the powerhouse of the cell.",
            "source": "biology.txt",
        },
    )
    assert response.status_code == 201
    data = response.json()
    assert data["source"] == "biology.txt"
    assert data["chunk_count"] >= 1
    assert "doc_id" in data


@pytest.mark.asyncio
async def test_ingest_empty_text_rejected(client):
    response = await client.post(
        "/api/v1/documents/text", json={"text": "   ", "source": "empty.txt"}
    )
    assert response.status_code in (400, 422)


@pytest.mark.asyncio
async def test_list_documents(client):
    await client.post(
        "/api/v1/documents/text",
        json={"text": "Some sample content here.", "source": "a.txt"},
    )
    response = await client.get("/api/v1/documents/")
    assert response.status_code == 200
    assert len(response.json()) == 1


@pytest.mark.asyncio
async def test_delete_document(client):
    ingest_resp = await client.post(
        "/api/v1/documents/text",
        json={"text": "Some sample content here.", "source": "a.txt"},
    )
    doc_id = ingest_resp.json()["doc_id"]

    delete_resp = await client.delete(f"/api/v1/documents/{doc_id}")
    assert delete_resp.status_code == 200
    assert delete_resp.json()["deleted"] is True

    list_resp = await client.get("/api/v1/documents/")
    assert len(list_resp.json()) == 0


@pytest.mark.asyncio
async def test_delete_nonexistent_document(client):
    response = await client.delete("/api/v1/documents/does-not-exist")
    assert response.status_code == 404


@pytest.mark.asyncio
async def test_ingest_file(client):
    file_content = b"Redis is an in-memory data structure store."
    response = await client.post(
        "/api/v1/documents/file",
        files={"file": ("redis.txt", file_content, "text/plain")},
    )
    assert response.status_code == 201
    assert response.json()["source"] == "redis.txt"
