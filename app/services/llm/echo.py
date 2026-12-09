import asyncio
import itertools
import re

from langchain_core.messages import AIMessageChunk

from app.services.llm.emotion import Emotion


def _tidy(text: str) -> str:
    """Capitalize and end with punctuation (e.g. raw Vosk output), so echo mode exercises the
    corrected-transcript path."""
    text = text.strip()
    if not text:
        return text
    text = text[0].upper() + text[1:]
    return text if text[-1] in ".?!" else text + "."


class EchoAgent:
    """Offline stand-in for the real agent (LLM_PROVIDER=echo): no network, no cost.

    Has the same `astream(..., stream_mode="messages")` interface as the LangGraph agent, so
    /talk behaves exactly as with a real LLM: heard tag, emotion tag, then the reply word by word.
    Cycles through all emotions so the frontend sees each one.
    """

    def __init__(self, delay_ms: int = 50) -> None:
        self._delay = delay_ms / 1000
        self._emotions = itertools.cycle(Emotion)

    async def astream(self, input, config=None, stream_mode=None, context=None):
        text = input["messages"][-1]["content"]
        heard = _tidy(text)  # stands in for the LLM's mishearing correction
        reply = f"<heard>{heard}</heard><emotion>{next(self._emotions)}</emotion> You said: {heard}"
        for piece in re.findall(r"\S+\s*", reply):  # words, keeping their trailing spaces
            await asyncio.sleep(self._delay)
            yield AIMessageChunk(content=piece), {"langgraph_node": "model"}
