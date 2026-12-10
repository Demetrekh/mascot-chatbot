import asyncio
import logging
import time
from functools import lru_cache

from google import genai
from google.genai import types
from langchain_core.tools import ArgsSchema, BaseTool
from pydantic import BaseModel, Field

from app.config import settings
from app.dependencies import qdrant_client
from app.logs import log_event, quote

logger = logging.getLogger(__name__)


@lru_cache
def get_gemini() -> genai.Client:
    """Created on first use, so echo mode and tests need no Gemini key."""
    if settings.gemini.api_key is None:
        raise ValueError("GEMINI_API_KEY is not set")
    return genai.Client(api_key=settings.gemini.api_key.get_secret_value())


class SearchInput(BaseModel):
    query: str = Field(description="What to search for, as a full question or phrase")


class DataRetriever(BaseTool):
    name: str = "search_documents"  # no spaces: LLM providers reject them in tool names
    description: str = "Search the knowledge base for facts needed to answer the user."
    args_schema: ArgsSchema = SearchInput
    top_k: int = 3
    # Model and dimensions must match the ones the collection was built with
    embeddings_model: str = "gemini-embedding-2"
    dimensions: int = 768
    timeout_s: float = 4.0  # the user is waiting for a spoken reply

    def _run(self, query: str):
        raise NotImplementedError("DataRetriever is async only")

    async def _arun(self, query: str):
        """Search; on failure tell the model instead of failing the whole reply."""
        started = time.perf_counter()
        try:
            found = await asyncio.wait_for(self._search(query), self.timeout_s)
            note = f"{len(found)} docs · {time.perf_counter() - started:.2f} s"
            log_event(logger, "APP.RAG", f"search {quote(query)}", note)
            return found
        except TimeoutError:
            logger.error("document search failed: no answer within %.1f s", self.timeout_s)
            return "Search is unavailable right now."
        except Exception:
            logger.exception("document search failed")
            return "Search is unavailable right now."

    async def _search(self, query: str) -> list[dict]:
        gemini_res = await get_gemini().aio.models.embed_content(
            model=self.embeddings_model,
            contents=query,
            config=types.EmbedContentConfig(output_dimensionality=self.dimensions),
        )
        search_result = await qdrant_client.query_points(
            collection_name=settings.qdrant.collection,
            query=gemini_res.embeddings[0].values,
            limit=self.top_k,
            with_payload=True,
        )
        return [
            {"title": p.payload.get("title"), "content": p.payload.get("content")}
            for p in search_result.points
        ]


STARTUP_CHECK_TIMEOUT_S = 5.0


async def check_rag() -> None:
    """Log at startup whether document search can work. Never fails: the app runs without it."""
    if settings.gemini.api_key is None:
        logger.warning("document search won't work: GEMINI_API_KEY is not set")
        return
    tool, name = DataRetriever(), settings.qdrant.collection
    started = time.perf_counter()
    try:
        info = await asyncio.wait_for(qdrant_client.get_collection(name), STARTUP_CHECK_TIMEOUT_S)
    except Exception as exc:
        reason = type(exc).__name__
        logger.warning("document search won't work: can't open collection %s (%s)", name, reason)
        logger.debug("collection check failed", exc_info=True)
        return
    size = getattr(info.config.params.vectors, "size", None)  # None: named vectors
    if size != tool.dimensions:
        logger.warning(
            "document search won't work: collection %s has vector size %s, we search with %d",
            name,
            size or "unknown (named vectors)",
            tool.dimensions,
        )
        return
    message = f"ready · {name} · {info.points_count} chunks · top {tool.top_k}"
    note = f"{tool.embeddings_model} · {time.perf_counter() - started:.2f} s"
    log_event(logger, "APP.RAG", message, note)
