import asyncio
import logging
import time
from collections.abc import Awaitable, Callable

from app.logs import quote
from app.services.turn.detector import TurnDetector

logger = logging.getLogger(__name__)

# transcribe(pcm, wanted) -> text, or None if skipped because `wanted()` turned False
Transcribe = Callable[[bytes, Callable[[], bool]], Awaitable[str | None]]


def _retrieve(future: asyncio.Future) -> None:
    if not future.cancelled():
        future.exception()


class TurnTracker:
    """One per utterance. Cuts incoming audio into fixed windows (e.g. 2 s) on a queue, so no
    audio is lost while the worker is busy. After each window the worker transcribes everything
    heard so far (no words cut at window edges) and asks the detector whether the turn is
    complete. On COMPLETE, `on_complete(text)` is awaited once and the tracker stops.

    Audio after the last full window stays in `_pending`; the VAD's speech_end path still
    covers it if the detector never fires. On speech_end, `text_covering()` hands over a
    background transcription that already covers (almost) all audio, so it isn't decoded twice.
    """

    def __init__(
        self,
        transcribe: Transcribe,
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
        self._covered = (0, "")  # (bytes, text) of the last finished transcription
        self._inflight: tuple[int, asyncio.Future[str | None]] | None = None
        self._worker = asyncio.create_task(self._run())

    def add(self, chunk: bytes) -> None:
        if self._done:
            return
        self._pending.extend(chunk)
        while len(self._pending) >= self._window:
            self._queue.put_nowait(bytes(self._pending[: self._window]))
            del self._pending[: self._window]

    def close(self) -> None:
        """Stop; a transcription waiting for the model is skipped, a running one is ignored."""
        self._done = True
        if not self._worker.done():
            self._worker.cancel()

    async def text_covering(self, min_bytes: int) -> str | None:
        """Text of a transcription (finished or running) of at least `min_bytes` of audio,
        or None if there is none. Call before close()."""
        if self._inflight is not None and self._inflight[0] >= min_bytes:
            try:
                return await asyncio.shield(self._inflight[1])
            except Exception:
                logger.exception("turn-check transcription failed; decoding the final instead")
                return None
        covered_bytes, text = self._covered
        return text if covered_bytes and covered_bytes >= min_bytes else None

    async def _run(self) -> None:
        last_text = ""
        try:
            while True:
                self._heard.extend(await self._queue.get())
                while not self._queue.empty():  # catch up on windows queued while busy
                    self._heard.extend(self._queue.get_nowait())
                t0 = time.perf_counter()
                size = len(self._heard)
                job = asyncio.ensure_future(
                    self._transcribe(bytes(self._heard), lambda: not self._done)
                )
                job.add_done_callback(_retrieve)  # no "exception never retrieved" after close
                self._inflight = (size, job)
                # shield: close() must not cancel a job that text_covering() may be awaiting
                text = await asyncio.shield(job)
                self._inflight = None
                t1 = time.perf_counter()
                if text is None:  # skipped: utterance ended while waiting for the model
                    return
                self._covered = (size, text)
                if not text or text == last_text:
                    continue
                last_text = text
                complete = await self._detector.is_complete(text)
                logger.debug(
                    "turn check: transcribe %.2f s, detector %.2f s -> %s: %s",
                    t1 - t0,
                    time.perf_counter() - t1,
                    "COMPLETE" if complete else "incomplete",
                    quote(text, 60),
                )
                if complete:
                    self._done = True
                    await self._on_complete(text)
                    return
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("turn detection failed; falling back to VAD speech_end")
