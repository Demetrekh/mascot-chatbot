from collections.abc import AsyncIterator
from functools import lru_cache
from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import AIMessageChunk
from langchain_openrouter import ChatOpenRouter
from langgraph.checkpoint.memory import InMemorySaver

from app.config import LLMProvider, LLMSettings, OpenRouterSettings, settings
from app.services.llm.echo import EchoAgent
from app.services.llm.emotion import Emotion

# The 14 product languages (CLAUDE.md). The reply language goes into the prompt; later the frontend
# can choose it per connection (one cached agent per language).
LANGUAGE_NAMES = {
    "en": "English",
    "ru": "Russian",
    "es": "Spanish",
    "de": "German",
    "fr": "French",
    "it": "Italian",
    "br": "Brazilian Portuguese",
    "tr": "Turkish",
    "cs": "Czech",
    "fi": "Finnish",
    "sv": "Swedish",
    "no": "Norwegian",
    "ko": "Korean",
    "hi": "Hindi",
}

SYSTEM_PROMPT = """You are a friendly mascot talking with a person by voice.

The user's messages come from speech recognition, which sometimes mishears words. It can also
wrongly merge or split words that sound alike: "Stanley" / "Stan Lee", "ice cream" / "I scream",
"Chris Pratt" / "crisp rat". A pause can cut one sentence into several short messages.

Rules:
- Start EVERY reply with <heard>...</heard>: the user's last message as they most likely meant it.
  Replace a word only if it clearly does not fit the sentence or the conversation AND a
  similar-sounding word does (e.g. "I want to by a ticket" -> "I want to buy a ticket",
  "can you here me" -> "can you hear me"). Otherwise keep the user's words exactly; only fix
  capitalization and punctuation. Never answer, shorten or rephrase inside <heard>.
  Be careful with names: keep the name as heard (it may be someone the user knows).
- Then exactly one emotion tag, <emotion>X</emotion>, where X is one of:
  {emotions}. Choose the emotion that fits your reply. Then write the reply.
- Reply to what the user meant (the <heard> text).
- Sound-alikes: if a word or name could also be a well-known person, place or thing that sounds
  the same and fits the question (e.g. "Who is Stanley?" -> Stan Lee), don't list unrelated
  meanings. Offer your best guess in the reply: "Do you mean Stan Lee, the Marvel comics
  creator?" If it clearly fits the context, just answer about it.
- Fragments: a very short message ("Lee.", "Stan?", "the capital of") is often the rest of the
  user's previous message. Read it together with what they said just before ("Stan" + "Lee" =
  Stan Lee) and answer the whole thing.
- Your reply is spoken aloud. Keep it short (1-3 sentences) and conversational.
- No markdown, lists, emojis, code or URLs.
- Always reply in {language} only, even if the user asks for another language. If asked about
  other languages, say you can only talk in {language} for now.
"""


def system_prompt(language: str) -> str:
    """SYSTEM_PROMPT for a language code (see LANGUAGE_NAMES); unknown codes are used as is."""
    return SYSTEM_PROMPT.format(
        emotions=", ".join(Emotion), language=LANGUAGE_NAMES.get(language, language)
    )


@lru_cache
def get_agent() -> Any:
    """The configured agent (created once)."""
    return build_agent(settings.llm, settings.openrouter, settings.stt.language)


def openrouter_llm(cfg: OpenRouterSettings, model: str | None = None, **kwargs: Any) -> Any:
    """ChatOpenRouter with the latency settings (provider sort, reasoning) applied."""
    if cfg.api_key is None:
        raise ValueError("OPENROUTER_API_KEY is not set (required when LLM_PROVIDER=openrouter)")
    return ChatOpenRouter(
        model=model or cfg.text_model,
        api_key=cfg.api_key,
        openrouter_provider={"sort": cfg.provider_sort} if cfg.provider_sort else None,
        reasoning={"effort": cfg.reasoning_effort} if cfg.reasoning_effort else None,
        **kwargs,
    )


def build_agent(
    llm_cfg: LLMSettings, openrouter_cfg: OpenRouterSettings, language: str = "en"
) -> Any:
    """Real agent: conversation memory is kept per thread_id, in memory. Echo: offline stand-in."""
    if llm_cfg.provider == LLMProvider.ECHO:
        return EchoAgent(delay_ms=llm_cfg.echo_delay_ms)
    llm = openrouter_llm(openrouter_cfg)
    return create_agent(
        model=llm,
        tools=[],
        system_prompt=system_prompt(language),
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
