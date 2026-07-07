import pytest


@pytest.mark.asyncio
async def test_query_returns_relevant_source(client):
    await client.post(
        "/api/v1/documents/text",
        json={
            "text": "The Great Wall of China is over 13,000 miles long and was built over centuries.",
            "source": "great_wall.txt",
        },
    )
    await client.post(
        "/api/v1/documents/text",
        json={
            "text": "Mount Everest is the tallest mountain above sea level, located in the Himalayas.",
            "source": "everest.txt",
        },
    )

    response = await client.post(
        "/api/v1/query/", json={"question": "How long is the Great Wall of China?"}
    )
    assert response.status_code == 200
    data = response.json()
    assert len(data["sources"]) > 0
    assert data["sources"][0]["source"] == "great_wall.txt"
    assert "validation" in data


@pytest.mark.asyncio
async def test_query_with_no_documents(client):
    response = await client.post("/api/v1/query/", json={"question": "Anything?"})
    assert response.status_code == 200
    data = response.json()
    assert data["sources"] == []
    assert "couldn't find" in data["answer"].lower()


@pytest.mark.asyncio
async def test_query_cache_hit_on_repeat(client):
    await client.post(
        "/api/v1/documents/text",
        json={
            "text": "Saturn has the most extensive ring system of any planet.",
            "source": "saturn.txt",
        },
    )

    first = await client.post(
        "/api/v1/query/", json={"question": "Tell me about Saturn's rings"}
    )
    assert first.json()["cache_hit"] is False

    second = await client.post(
        "/api/v1/query/", json={"question": "Tell me about Saturn's rings"}
    )
    assert second.json()["cache_hit"] is True
    assert second.json()["answer"] == first.json()["answer"]


@pytest.mark.asyncio
async def test_query_respects_top_k(client):
    for i in range(5):
        await client.post(
            "/api/v1/documents/text",
            json={
                "text": f"This is filler document number {i} about oceans.",
                "source": f"doc{i}.txt",
            },
        )

    response = await client.post(
        "/api/v1/query/", json={"question": "oceans", "top_k": 2, "use_cache": False}
    )
    assert len(response.json()["sources"]) <= 2
