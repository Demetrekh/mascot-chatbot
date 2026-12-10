from qdrant_client import AsyncQdrantClient

from app.config import settings

qdrant_client = AsyncQdrantClient(
    host=settings.qdrant.qdrant_host,
    api_key=settings.qdrant.api_key,
)