from collections.abc import AsyncIterator
from functools import lru_cache
from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import AIMessageChunk
from langchain_openrouter import ChatOpenRouter
from langgraph.checkpoint.memory import InMemorySaver

from app.config import LLMSettings, OpenRouterSettings, settings
from app.services.llm.echo import EchoAgent
from app.services.llm.emotion import Emotion

SYSTEM_PROMPT = f"""You are a friendly mascot talking with a person by voice.

Rules:
- Start EVERY reply with exactly one emotion tag, <emotion>X</emotion>, where X is one of:
  {", ".join(Emotion)}. Choose the emotion that fits your reply. Then write the reply.
- Your reply is spoken aloud. Keep it short (1-3 sentences) and conversational.
- No markdown, lists, emojis, code or URLs.
"""

ECHO = "echo"


@lru_cache
def get_agent() -> Any:
    """The configured agent (created once)."""
    return build_agent(settings.llm, settings.openrouter)


def build_agent(llm_cfg: LLMSettings, openrouter_cfg: OpenRouterSettings) -> Any:
    """Real agent: conversation memory is kept per thread_id, in memory. Echo: offline stand-in."""
    if llm_cfg.provider == ECHO:
        return EchoAgent(delay_ms=llm_cfg.echo_delay_ms)
    if openrouter_cfg.openrouter_api_key is None:
        raise ValueError("OPENROUTER_API_KEY is not set (required when LLM_PROVIDER=openrouter)")
    sort = openrouter_cfg.provider_sort
    llm = ChatOpenRouter(
        model=openrouter_cfg.text_model,
        api_key=openrouter_cfg.openrouter_api_key,
        openrouter_provider={"sort": sort} if sort else None,
    )
    return create_agent(
        model=llm,
        tools=[],
        system_prompt=SYSTEM_PROMPT,
        checkpointer=InMemorySaver(),
    )


async def stream_reply(agent: Any, text: str, thread_id: str) -> AsyncIterator[str]:
    """Stream the reply text token by token. Only text from the model node is yielded
    (not tool-call arguments or tool output)."""
    async for chunk, meta in agent.astream(
        {"messages": [{"role": "user", "content": text}]},
        config={"configurable": {"thread_id": thread_id}},
        stream_mode="messages",
    ):
        is_model_text = meta.get("langgraph_node") == "model" and isinstance(chunk, AIMessageChunk)
        if is_model_text and (piece := chunk.text):
            yield piece
