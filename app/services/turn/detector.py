"""detect_sentence agent: decides from a live transcript whether the user finished their turn."""

import re
from contextlib import aclosing
from functools import lru_cache
from typing import Any, Protocol

from langchain.agents import create_agent
from langchain_core.messages import AIMessageChunk
from langchain_openrouter import ChatOpenRouter

from app.config import LLMProvider, LLMSettings, OpenRouterSettings, TurnSettings, settings

DETECT_SENTENCE_PROMPT = """You are an end-of-turn detector for a voice assistant (a friendly mascot).
You receive a live speech-to-text transcript of what the user has said SO FAR. The user may still
be talking: the transcript can lack punctuation, contain recognition errors or stop mid-phrase.

Decide whether the user has finished their turn, i.e. a listener would now naturally reply.
- COMPLETE: a full question, request, statement or answer.
  Examples: "what's your name", "tell me a joke", "I'm fine thanks", "yes", "hello there".
- INCOMPLETE: stops mid-thought or mid-phrase.
  Examples: "I want to", "can you tell me about the", "so my question is", "and then",
  "because", "um", "well".

Answer with exactly one word: COMPLETE or INCOMPLETE. No punctuation, no explanation."""


class TurnDetector(Protocol):
    async def is_complete(self, transcript: str) -> bool: ...


class LLMTurnDetector:
    """Streams the detector agent's answer and decides on the first letter (C/I), then stops
    the stream, so the decision costs only the time to the first token."""

    def __init__(self, agent: Any) -> None:
        self._agent = agent

    async def is_complete(self, transcript: str) -> bool:
        answer = ""
        stream = self._agent.astream(
            {"messages": [{"role": "user", "content": transcript}]}, stream_mode="messages"
        )
        async with aclosing(stream):  # breaking out closes the HTTP stream
            async for chunk, meta in stream:
                if meta.get("langgraph_node") != "model" or not isinstance(chunk, AIMessageChunk):
                    continue
                answer += chunk.text
                head = answer.strip().upper()
                if head.startswith("C"):
                    return True
                if head.startswith("I"):
                    return False
        return answer.strip().upper().startswith("C")


_INCOMPLETE_ENDINGS = frozenset(
    [
        "and",
        "or",
        "but",
        "so",
        "because",
        "the",
        "a",
        "an",
        "to",
        "of",
        "with",
        "about",
        "for",
        "if",
        "that",
        "my",
        "your",
        "um",
        "uh",
        "well",
    ]
)


class HeuristicTurnDetector:
    """Offline stand-in (used with LLM_PROVIDER=echo): punctuation and trailing-word rules."""

    async def is_complete(self, transcript: str) -> bool:
        text = transcript.strip()
        if not text:
            return False
        words = re.findall(r"[\w']+", text.lower())
        if not words or words[-1] in _INCOMPLETE_ENDINGS:
            return False
        return text[-1] in ".?!" or len(words) >= 4


def build_turn_detector(
    turn_cfg: TurnSettings, llm_cfg: LLMSettings, openrouter_cfg: OpenRouterSettings
) -> TurnDetector | None:
    if not turn_cfg.detector:
        return None
    if llm_cfg.provider == LLMProvider.ECHO:
        return HeuristicTurnDetector()
    if openrouter_cfg.api_key is None:
        raise ValueError(
            "OPENROUTER_API_KEY is not set (required for TURN_DETECTOR with openrouter)"
        )
    llm = ChatOpenRouter(
        model=turn_cfg.model or openrouter_cfg.text_model,
        api_key=openrouter_cfg.api_key,
        temperature=0,
        max_tokens=5,  # one word; use a non-reasoning model for TURN_MODEL
    )
    agent = create_agent(model=llm, tools=[], system_prompt=DETECT_SENTENCE_PROMPT)
    return LLMTurnDetector(agent)


@lru_cache
def get_turn_detector() -> TurnDetector | None:
    """The configured detect_sentence agent, or None when TURN_DETECTOR is off (created once)."""
    return build_turn_detector(settings.turn, settings.llm, settings.openrouter)
