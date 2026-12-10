"""STT interfaces. Two kinds of providers:

- Streaming (e.g. Vosk, Deepgram): subclass `STT` and implement your own `STTSession`,
  returning partial transcripts from `feed()`.
- Batch (e.g. faster-whisper, Whisper APIs): subclass `BatchSTT` and implement only
  `transcribe(pcm, fast=...)`; buffering and optional partials are handled here.

All audio is PCM16, 16 kHz, mono.
"""

import asyncio
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass

from app.config import STT_SAMPLE_RATE, settings
from app.services.audio import is_speech, reduce_noise

logger = logging.getLogger(__name__)

BYTES_PER_MS = STT_SAMPLE_RATE * 2 // 1000  # PCM16 mono


class STTSession(ABC):
    """One utterance."""

    @abstractmethod
    async def feed(self, chunk: bytes) -> str | None:
        """Add audio. Return the current partial transcript, or None if there is none (yet)."""

    @abstractmethod
    async def finish(self) -> str:
        """Speech ended: return the final transcript."""

    def cancel(self) -> None:
        """Utterance dropped without finish() (VAD misfire, replaced): release resources."""


class STT(ABC):
    """A loaded STT model. Shared across connections; each utterance gets its own session."""

    @abstractmethod
    def create_session(self) -> STTSession: ...

    async def warm_up(self) -> None:
        """A client connected: prepare for its first utterance (e.g. open a connection)."""


@dataclass(frozen=True)
class PartialConfig:
    interval_ms: int  # new audio needed between partial runs
    min_audio_ms: int  # no partial before this much audio


class BatchSTT(STT):
    """Base for providers that transcribe a complete utterance at once.

    With `partials` set, the growing buffer is re-transcribed in the background (fast mode)
    while the user speaks; at most one partial run per utterance is in flight.
    """

    def __init__(self, partials: PartialConfig | None = None) -> None:
        self.partials = partials

    @abstractmethod
    def transcribe(self, pcm: bytes, *, fast: bool = False) -> str:
        """Transcribe audio. Blocking; runs in a worker thread.
        fast=True is used for partials: trade accuracy for speed."""

    def create_session(self) -> STTSession:
        return _BatchSession(self)


def _log_partial_failure(task: asyncio.Task) -> None:
    if not task.cancelled() and (exc := task.exception()) is not None:
        logger.warning("partial transcription failed: %r", exc)


class _BatchSession(STTSession):
    def __init__(self, stt: BatchSTT) -> None:
        self._stt = stt
        self._buffer = bytearray()
        self._task: asyncio.Task[str] | None = None
        cfg = stt.partials
        self._next_partial_at = cfg.min_audio_ms * BYTES_PER_MS if cfg else 0

    async def feed(self, chunk: bytes) -> str | None:
        self._buffer.extend(chunk)
        cfg = self._stt.partials
        if cfg is None:
            return None

        partial = None
        if self._task is not None and self._task.done():
            task, self._task = self._task, None
            if not task.cancelled() and task.exception() is None:
                partial = task.result() or None

        if self._task is None and len(self._buffer) >= self._next_partial_at:
            self._next_partial_at = len(self._buffer) + cfg.interval_ms * BYTES_PER_MS
            self._task = asyncio.create_task(
                asyncio.to_thread(self._stt.transcribe, bytes(self._buffer), fast=True)
            )
            self._task.add_done_callback(_log_partial_failure)

        return partial

    async def finish(self) -> str:
        self._task = None  # a still-running partial is ignored; its result is dropped
        pcm = bytes(self._buffer)
        if settings.stt.audio_filter:
            if not is_speech(pcm):
                return ""
            pcm = await asyncio.to_thread(reduce_noise, pcm)
        return await asyncio.to_thread(self._stt.transcribe, pcm)
