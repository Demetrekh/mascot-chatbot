import httpx
from qdrant_client import AsyncQdrantClient


_client: httpx.AsyncClient | None = None

def _get_client() -> httpx.AsyncClient:
    global _client
    if _client is None:
        _client = httpx.AsyncClient(timeout=30.0)
    assert _client is not None
    return _client

async def embed(text: str, api_key: str) -> list[float]:
    resp = await _get_client().post(
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-2:embedContent",
        params={"key": api_key},
        json={"content": {"parts": [{"text": text}]},
              "outputDimensionality": 768,
              },
    )
    data = resp.json()
    return data["embedding"]["values"]
    ##return resp.json()["embedding"]["values"]


async def retrieve(query: str, client: AsyncQdrantClient, api_key: str, collection: str, top_k: int = 5) -> list[dict]:
    vector = await embed(query, api_key)
    results = await client.query_points(
        collection_name=collection,
        query=vector,
        using="dense",
        limit=top_k,
        with_payload=True,
    )
    return [
        {"title": p.payload.get("title", ""), "content": p.payload.get("content", ""), "category": p.payload.get("category", "")}
        for p in results.points
    ]