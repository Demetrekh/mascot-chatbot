import asyncio
import logging
import time
from collections.abc import Awaitable, Callable

from app.services.turn.detector import TurnDetector

logger = logging.getLogger(__name__)


class TurnTracker:
    """One per utterance. Cuts incoming audio into fixed windows (e.g. 2 s) on a queue, so no
    audio is lost while the worker is busy. After each window the worker transcribes everything
    heard so far (no words cut at window edges) and asks the detector whether the turn is
    complete. On COMPLETE, `on_complete(text)` is awaited once and the tracker stops.

    Audio after the last full window stays in `_pending`; the VAD's speech_end path still
    covers it if the detector never fires.
    """

    def __init__(
        self,
        transcribe: Callable[[bytes], Awaitable[str]],
        detector: TurnDetector,
        window_bytes: int,
        on_complete: Callable[[str], Awaitable[None]],
    ) -> None:
        self._transcribe = transcribe
        self._detector = detector
        self._window = window_bytes
        self._on_complete = on_complete
        self._queue: asyncio.Queue[bytes] = asyncio.Queue()
        self._pending = bytearray()
        self._heard = bytearray()
        self._done = False
        self._worker = asyncio.create_task(self._run())

    def add(self, chunk: bytes) -> None:
        if self._done:
            return
        self._pending.extend(chunk)
        while len(self._pending) >= self._window:
            self._queue.put_nowait(bytes(self._pending[: self._window]))
            del self._pending[: self._window]

    def close(self) -> None:
        self._done = True
        if not self._worker.done():
            self._worker.cancel()

    async def _run(self) -> None:
        last_text = ""
        try:
            while True:
                self._heard.extend(await self._queue.get())
                while not self._queue.empty():  # catch up on windows queued while busy
                    self._heard.extend(self._queue.get_nowait())
                t0 = time.perf_counter()
                text = await self._transcribe(bytes(self._heard))
                t1 = time.perf_counter()
                if not text or text == last_text:
                    continue
                last_text = text
                complete = await self._detector.is_complete(text)
                logger.info(
                    "turn check: transcribe %.2f s, detector %.2f s -> %s (%r)",
                    t1 - t0,
                    time.perf_counter() - t1,
                    "COMPLETE" if complete else "incomplete",
                    text[:60],
                )
                if complete:
                    self._done = True
                    await self._on_complete(text)
                    return
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("turn detection failed; falling back to VAD speech_end")
