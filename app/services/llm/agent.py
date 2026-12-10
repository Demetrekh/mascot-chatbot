import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import aclosing
from functools import lru_cache
from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import AIMessageChunk, RemoveMessage
from langchain_openrouter import ChatOpenRouter
from langgraph.checkpoint.memory import InMemorySaver

from app.config import LLMProvider, LLMSettings, OpenRouterSettings, settings
from app.services.llm.echo import EchoAgent
from app.services.llm.emotion import Emotion

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = f"""You are a friendly mascot talking with a person by voice.

Rules:
- Start EVERY reply with exactly one emotion tag, <emotion>X</emotion>, where X is one of:
  {", ".join(Emotion)}. Choose the emotion that fits your reply. Then write the reply.
- Always reply in the same language the person last spoke, even if earlier messages were in
  another language. Keep the emotion tag in English exactly as listed.
- Your reply is spoken aloud. Keep it short (1-3 sentences) and conversational.
- No markdown, lists, emojis, code or URLs.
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


async def stream_reply(agent: Any, text: str, thread_id: str) -> AsyncIterator[str]:
    """Stream the reply text token by token. Only text from the model node is yielded
    (not tool-call arguments or tool output)."""
    async for chunk, meta in agent.astream(
        {"messages": [{"role": "user", "content": text}]},
        config=_config(thread_id),
        stream_mode="messages",
    ):
        is_model_text = meta.get("langgraph_node") == "model" and isinstance(chunk, AIMessageChunk)
        if is_model_text and (piece := chunk.text):
            yield piece
