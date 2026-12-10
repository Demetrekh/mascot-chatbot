from collections.abc import AsyncIterator
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import ModelRequest, dynamic_prompt, wrap_model_call
from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage
from langchain_openrouter import ChatOpenRouter
from langgraph.checkpoint.memory import InMemorySaver

from app.config import LLMProvider, LLMSettings, OpenRouterSettings, settings
from app.services.llm.echo import EchoAgent
from app.services.llm.emotion import Emotion
from app.services.tools.retriever import DataRetriever

# The 14 product languages (CLAUDE.md), plus Georgian (the team can test it). The frontend chooses
# one per connection, or "auto"; it goes into the system prompt per request (one agent for all).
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
    "ka": "Georgian",
}
AUTO_LANGUAGE = "auto"  # reply in whatever language the user speaks

SYSTEM_PROMPT = """You are a friendly mascot talking with a person by voice.

The user's messages come from speech recognition, which sometimes mishears words. It can also
wrongly merge or split words that sound alike ("ice cream" / "I scream", "an aim" / "a name"),
and garble unusual names into ordinary-looking words. A pause can cut one sentence into several
short messages.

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
- Clear names: if the user names a person, place or thing you recognize, just answer. Don't
  ask "Do you mean...?" then.
- Unclear names: if the words don't match anything you know or don't make sense where a name
  should be, think about what well-known name they could be a garbled sound-alike of (e.g.
  "Leo Nardo the Vinci" -> Leonardo da Vinci) and offer your best guess in the reply ("Do you
  mean Leonardo da Vinci, the painter?") instead of saying you don't know it.
- Spelling: if the user corrects the same name or word and it still comes out the same (or
  "not X, X"), speech recognition can't tell the versions apart. Suggest the other way it could
  be split or joined (one word vs. two words), or ask them to spell it letter by letter. Spelled
  letters ("L, E, O") form the word.
- Fragments: a very short message ("Nardo.", "the capital of") is often the rest of the user's
  previous message. Read it together with what they said just before and answer the whole
  thing.
- If you need facts from the knowledge base, call search_documents first, without writing any
  text or tags before the call. Write the tags and the reply only after you get the results.
- Your reply is spoken aloud. Keep it short (1-3 sentences) and conversational.
- Never write your reasoning or notes: output only the two tags and the reply. If the message
  is unclear or garbled, just ask the user to repeat it.
- No markdown, lists, emojis, code or URLs.
{language_rule}
"""

FIXED_LANGUAGE_RULE = """- Always reply in {language} only, even if the user asks for another language. If asked about
  other languages, say you can only talk in {language} for now."""

AUTO_LANGUAGE_RULE = """- Reply in the language the user speaks (the language of their last message). If the user
  switches language, switch with them. If it's unclear, reply in English."""


def is_supported_language(code: str) -> bool:
    return code == AUTO_LANGUAGE or code in LANGUAGE_NAMES


@lru_cache
def system_prompt(language: str) -> str:
    """SYSTEM_PROMPT for a language code (see LANGUAGE_NAMES) or "auto"; unknown codes are used
    as is."""
    if language == AUTO_LANGUAGE:
        rule = AUTO_LANGUAGE_RULE
    else:
        rule = FIXED_LANGUAGE_RULE.format(language=LANGUAGE_NAMES.get(language, language))
    return SYSTEM_PROMPT.format(emotions=", ".join(Emotion), language_rule=rule)


@dataclass(frozen=True)
class ReplyContext:
    """Per-request settings for the reply agent (LangGraph runtime context)."""

    language: str = ""  # a LANGUAGE_NAMES code, "auto", or "" (the default language)


def _language_prompt(default_language: str) -> Any:
    """Middleware: the system prompt is built per request, for the connection's language. The
    memory (thread) is shared, so switching language mid-conversation keeps the history."""

    @dynamic_prompt
    def reply_prompt(request: ModelRequest) -> str:
        context = request.runtime.context
        return system_prompt(getattr(context, "language", "") or default_language)

    return reply_prompt


@wrap_model_call
async def drop_unanswered_tool_calls(request: ModelRequest, handler: Any) -> Any:
    """Middleware: a reply cancelled during a search (interrupt, hold + merge) leaves a tool call
    without a result in the memory. Providers reject such a history, so don't send it."""
    answered = {m.tool_call_id for m in request.messages if isinstance(m, ToolMessage)}
    messages = [
        m
        for m in request.messages
        if not (isinstance(m, AIMessage) and any(c["id"] not in answered for c in m.tool_calls))
    ]
    return await handler(request.override(messages=messages))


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
    """Real agent: conversation memory is kept per thread_id, in memory. Echo: offline stand-in.
    `language`: reply language when a request doesn't set one (see ReplyContext)."""
    if llm_cfg.provider == LLMProvider.ECHO:
        return EchoAgent(delay_ms=llm_cfg.echo_delay_ms)
    llm = openrouter_llm(openrouter_cfg)
    return create_agent(
        model=llm,
        tools=[DataRetriever()],
        middleware=[_language_prompt(language), drop_unanswered_tool_calls],
        context_schema=ReplyContext,
        checkpointer=InMemorySaver(),
    )


async def stream_reply(
    agent: Any, text: str, thread_id: str, language: str = ""
) -> AsyncIterator[str]:
    """Stream the reply text token by token. Only text from the model node is yielded
    (not tool-call arguments or tool output). `language`: see ReplyContext."""
    async for chunk, meta in agent.astream(
        {"messages": [{"role": "user", "content": text}]},
        config={"configurable": {"thread_id": thread_id}},
        context=ReplyContext(language=language),
        stream_mode="messages",
    ):
        is_model_text = meta.get("langgraph_node") == "model" and isinstance(chunk, AIMessageChunk)
        if is_model_text and (piece := chunk.text):
            yield piece
