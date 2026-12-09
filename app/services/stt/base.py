"""STT interfaces. Two kinds of providers:

- Streaming (e.g. Vosk, Deepgram): subclass `STT` and implement your own `STTSession`,
  returning partial transcripts from `feed()`.
- Batch (e.g. faster-whisper, Whisper APIs): subclass `BatchSTT` and implement only
  `transcribe(pcm, fast=...)`; buffering and optional partials are handled here.

All audio is PCM16, 16 kHz, mono.
"""

import asyncio
import logging
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass

from app.config import STT_SAMPLE_RATE

logger = logging.getLogger(__name__)

BYTES_PER_MS = STT_SAMPLE_RATE * 2 // 1000  # PCM16 mono

AUTO_LANGUAGE = "auto"  # the model detects the spoken language
_WHISPER_CODES = {"br": "pt"}  # product code -> Whisper code (Whisper's "br" is Breton)


def whisper_language(requested: str, default: str) -> str | None:
    """Language for Whisper: "" -> the configured default; "auto" -> None (Whisper detects)."""
    code = requested or default
    if code == AUTO_LANGUAGE:
        return None
    return _WHISPER_CODES.get(code, code)


class STTSession(ABC):
    """One utterance."""

    # Conversation text before this utterance (bot's last reply, plus the user's unfinished
    # previous part). May be updated until finish(); providers that support prompting use it.
    context: str = ""
    # Spoken language chosen for this connection: a code, "auto", or "" (configured default).
    # Multilingual providers (Whisper, OpenRouter) use it; English-only ones ignore it.
    language: str = ""

    @abstractmethod
    async def feed(self, chunk: bytes) -> str | None:
        """Add audio. Return the current partial transcript, or None if there is none (yet)."""

    @abstractmethod
    async def finish(self) -> str:
        """Speech ended: return the final transcript."""


class STT(ABC):
    """A loaded STT model. Shared across connections; each utterance gets its own session."""

    # One decode at a time (local models share the CPU). Hosted APIs set False: users don't wait
    # for each other, and a connection's queued utterances are transcribed in parallel.
    serialize = True

    def warm_up(self) -> None:
        """Called once at startup (blocking, in a thread). Local models warm up when loaded;
        hosted ones override this to open the connection before the first real utterance."""

    @abstractmethod
    def create_session(self, context: str = "") -> STTSession:
        """`context`: initial `STTSession.context` (see there)."""


@dataclass(frozen=True)
class PartialConfig:
    interval_ms: int  # new audio needed between partial runs
    min_audio_ms: int  # no partial before this much audio


class BatchSTT(STT):
    """Base for providers that transcribe a complete utterance at once.

    With `partials` set, the growing buffer is re-transcribed in the background (fast mode)
    while the user speaks; at most one partial run per utterance is in flight.
    """

    # Model only knows English: a chosen non-English language can't be transcribed by it.
    english_only = False

    def __init__(self, partials: PartialConfig | None = None) -> None:
        self.partials = partials
        # One decode at a time: parallel decodes on the same CPU slow each other down, so the
        # final transcript would compete with background runs (partials, turn checks).
        self._lock = threading.Lock()

    @abstractmethod
    def transcribe(
        self, pcm: bytes, *, fast: bool = False, prompt: str = "", language: str = ""
    ) -> str:
        """Transcribe audio. Blocking; runs in a worker thread.
        fast=True is used for partials: trade accuracy for speed.
        prompt: preceding conversation text to bias recognition (empty = none).
        language: see `STTSession.language`."""

    def run(
        self,
        pcm: bytes,
        *,
        fast: bool = False,
        wanted: Callable[[], bool] | None = None,
        prompt: str = "",
        language: str = "",
    ) -> str | None:
        """`transcribe` under the model lock. Blocking; call via asyncio.to_thread.

        `wanted` is checked once the lock is acquired: background jobs that became stale while
        waiting (utterance already ended) return None instead of delaying the final transcript.
        """
        with self._lock if self.serialize else nullcontext():
            if wanted is not None and not wanted():
                return None
            return self.transcribe(pcm, fast=fast, prompt=prompt, language=language)

    def create_session(self, context: str = "") -> STTSession:
        return _BatchSession(self, context)


def _log_partial_failure(task: asyncio.Task) -> None:
    if not task.cancelled() and (exc := task.exception()) is not None:
        logger.warning("partial transcription failed: %r", exc)


class _BatchSession(STTSession):
    def __init__(self, stt: BatchSTT, context: str = "") -> None:
        self._stt = stt
        self.context = context  # prompt for the final transcript only
        self._buffer = bytearray()
        self._task: asyncio.Task[str | None] | None = None
        self._finished = False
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
                asyncio.to_thread(
                    self._stt.run,
                    bytes(self._buffer),
                    fast=True,
                    wanted=lambda: not self._finished,
                    language=self.language,
                )
            )
            self._task.add_done_callback(_log_partial_failure)

        return partial

    async def finish(self) -> str:
        # A running partial is ignored (its result is dropped); one not started yet is skipped.
        self._finished = True
        self._task = None
        return (
            await asyncio.to_thread(
                self._stt.run, bytes(self._buffer), prompt=self.context, language=self.language
            )
            or ""
        )
