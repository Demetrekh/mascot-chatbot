from qdrant_client import AsyncQdrantClient

from app.config import settings

_api_key = settings.qdrant.api_key

qdrant_client = AsyncQdrantClient(
    url=settings.qdrant.host,  # full https://... address, or just a host name
    api_key=_api_key.get_secret_value() if _api_key else None,
)
