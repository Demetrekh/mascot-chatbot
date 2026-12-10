import logging
import time
import uuid
from collections.abc import AsyncGenerator
from contextlib import aclosing
from functools import lru_cache
from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import AIMessageChunk, RemoveMessage
from langchain_openrouter import ChatOpenRouter
from langgraph.checkpoint.memory import InMemorySaver
from qdrant_client import AsyncQdrantClient
from app.services.rag.retriever import retrieve

from app.config import LLMProvider, LLMSettings, OpenRouterSettings, settings
from app.services.llm.echo import EchoAgent
from app.services.llm.emotion import Emotion

logger = logging.getLogger(__name__)
_qdrant: AsyncQdrantClient | None = None

SYSTEM_PROMPT = f"""You are a friendly mascot talking with a person by voice.

Rules:
- Start EVERY reply with exactly one emotion tag, <emotion>X</emotion>, where X is one of:
  {", ".join(Emotion)}. Choose the emotion that fits your reply. Then write the reply.
- Always reply in the same language the person last spoke, even if earlier messages were in
  another language. Keep the emotion tag in English exactly as listed.
- Your reply is spoken aloud. Keep it short (1-3 sentences) and conversational.
- No markdown, lists, emojis, code or URLs.
- If relevant knowledge is provided with the user's message, use it to answer accurately.
  If the knowledge doesn't help, ignore it and answer naturally.
"""


@lru_cache
def get_agent() -> Any:
    """The configured agent (created once)."""
    return build_agent(settings.llm, settings.openrouter)


def build_agent(llm_cfg: LLMSettings, openrouter_cfg: OpenRouterSettings) -> Any:
    """Real agent: conversation memory is kept per thread_id, in memory. Echo: offline stand-in."""
    if llm_cfg.provider is LLMProvider.ECHO:
        return EchoAgent(delay_ms=llm_cfg.echo_delay_ms)
    if openrouter_cfg.api_key is None:
        raise ValueError("OPENROUTER_API_KEY is not set (required when LLM_PROVIDER=openrouter)")
    llm = ChatOpenRouter(
        model=openrouter_cfg.text_model,
        api_key=openrouter_cfg.api_key,
        reasoning=(
            {"effort": openrouter_cfg.reasoning_effort} if openrouter_cfg.reasoning_effort else None
        ),
        openrouter_provider=(
            {"sort": openrouter_cfg.provider_sort} if openrouter_cfg.provider_sort else None
        ),
    )
    return create_agent(
        model=llm,
        tools=[],
        system_prompt=SYSTEM_PROMPT,
        checkpointer=InMemorySaver(),
    )


def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


async def memory_ids(agent: Any, thread_id: str) -> set[str] | None:
    """Ids of the messages in the thread's memory (None if the agent keeps no memory)."""
    if not hasattr(agent, "aget_state"):
        return None
    state = await agent.aget_state(_config(thread_id))
    return {m.id for m in state.values.get("messages", [])}


async def forget_since(agent: Any, thread_id: str, keep: set[str] | None) -> None:
    """Remove every message not in *keep* from the thread's memory: undoes what a cancelled
    reply added (its user message and any partial answer). Must run after that reply stopped."""
    if keep is None or not hasattr(agent, "aget_state"):
        return
    state = await agent.aget_state(_config(thread_id))
    added = [m for m in state.values.get("messages", []) if m.id not in keep]
    if added:
        remove = [RemoveMessage(id=m.id) for m in added]
        await agent.aupdate_state(_config(thread_id), {"messages": remove}, as_node="model")


async def warm_up(agent: Any) -> None:
    """Run one throwaway request (stopped at its first token, then forgotten): the first request
    after start is ~0.9 s slower (lazy setup), so it should not be a real reply.
    (Keeping the connection open between turns doesn't work: the OpenRouter SDK closes each
    stream before reading it to the end, so httpx can't reuse the connection.)"""
    if getattr(agent, "checkpointer", None) is None:
        return  # echo agent: nothing to warm
    thread_id = f"warmup-{uuid.uuid4().hex}"
    t0 = time.perf_counter()
    try:
        async with aclosing(stream_reply(agent, "Hi", thread_id)) as tokens:
            async for _ in tokens:
                break
    finally:
        await agent.checkpointer.adelete_thread(thread_id)
    logger.info("warm-up: LLM ready in %.0f ms", (time.perf_counter() - t0) * 1000)


def get_qdrant() -> AsyncQdrantClient:
    global _qdrant
    if _qdrant is None:
        _qdrant = AsyncQdrantClient(
            url=settings.qdrant.url,
            api_key=settings.qdrant.api_key.get_secret_value() if settings.qdrant.api_key else None,
        )
    assert _qdrant is not None
    return _qdrant


def _needs_rag(text: str) -> bool:
    words = text.strip().split()
    if len(words) <= 2:
        return False
    lower = text.lower().strip().rstrip("!?.")
    skip = {
        "hello", "hi", "hey", "thanks", "thank you", "ok", "okay", "yes", "no",
        "bye", "goodbye", "good", "great", "sure", "yeah", "yep", "nope",
        "all right", "alright", "got it", "understood", "cool", "nice",
    }
    return lower not in skip


async def stream_reply(agent: Any, text: str, thread_id: str) -> AsyncGenerator[str, None]:
    # RAG: retrieve relevant context (skipped for greetings / short acks)
    context_parts = []
    if _needs_rag(text):
        try:
            chunks = await retrieve(
                query=text,
                client=get_qdrant(),
                api_key=settings.gemini.api_key.get_secret_value(),
                collection=settings.qdrant.collection,
                top_k=settings.qdrant.top_k,
            )
            for c in chunks:
                context_parts.append(f"[{c['title']}] {c['content']}")
        except Exception:
            logger.warning("RAG retrieval failed, continuing without context", exc_info=True)

    user_msg = text
    logger.info("RAG context: %d chunks", len(context_parts))
    if context_parts:
        user_msg = "Relevant knowledge:\n" + "\n".join(context_parts) + "\n\nUser: " + text

    async for chunk, meta in agent.astream(
        {"messages": [{"role": "user", "content": user_msg}]},
        config=_config(thread_id),
        stream_mode="messages",
    ):
        is_model_text = meta.get("langgraph_node") == "model" and isinstance(chunk, AIMessageChunk)
        if is_model_text and (piece := chunk.text):
            yield piece