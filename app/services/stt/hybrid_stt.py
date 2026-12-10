import asyncio
import logging
import time

from app.logs import quote
from app.services.stt.base import STT, BatchSTT, STTSession

logger = logging.getLogger(__name__)


class HybridSTT(STT):
    """Streaming model for live partials (and turn checks) while the user speaks, a batch model
    for the final transcript: e.g. Vosk (fast, light, weaker) + Whisper (slower, accurate).

    The final model gets the conversation context as prompt; the live model only shows progress.
    """

    def __init__(self, live: STT, final: BatchSTT) -> None:
        self._live = live
        self._final = final

    @property
    def serialize(self) -> bool:  # type: ignore[override]
        return self._final.serialize

    def warm_up(self) -> None:
        self._final.warm_up()

    def create_session(self, context: str = "") -> STTSession:
        return _HybridSession(self._live.create_session(), self._final, context)


class _HybridSession(STTSession):
    def __init__(self, live: STTSession, final: BatchSTT, context: str) -> None:
        self._live = live
        self._final = final
        self.context = context
        self._buffer = bytearray()

    async def feed(self, chunk: bytes) -> str | None:
        self._buffer.extend(chunk)
        return await self._live.feed(chunk)

    async def finish(self) -> str:
        live_text = await self._live.finish()  # cheap; frees the live recognizer
        started = time.perf_counter()
        text = await asyncio.to_thread(
            self._final.run, bytes(self._buffer), prompt=self.context, language=self.language
        )
        logger.debug(
            "hybrid STT: final %.2f s | live heard %s | final heard %s",
            time.perf_counter() - started,
            quote(live_text, 60),
            quote(text, 60),
        )
        return text or ""
