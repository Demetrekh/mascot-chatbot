"""STT interfaces. Two kinds of providers:

- Streaming (e.g. Vosk, Deepgram): subclass `STT` and implement your own `STTSession`,
  returning partial transcripts from `feed()`.
- Batch (e.g. faster-whisper, Whisper APIs): subclass `BatchSTT` and implement only
  `transcribe(pcm)`; buffering per utterance is handled here.

All audio is PCM16, 16 kHz, mono.
"""

import asyncio
from abc import ABC, abstractmethod


class STTSession(ABC):
    """One utterance."""

    @abstractmethod
    async def feed(self, chunk: bytes) -> str | None:
        """Add audio. Return the current partial transcript, or None if the provider has none."""

    @abstractmethod
    async def finish(self) -> str:
        """Speech ended: return the final transcript."""


class STT(ABC):
    """A loaded STT model. Shared across connections; each utterance gets its own session."""

    @abstractmethod
    def create_session(self) -> STTSession: ...


class BatchSTT(STT):
    """Base for providers that transcribe a complete utterance at once."""

    @abstractmethod
    def transcribe(self, pcm: bytes) -> str:
        """Transcribe a full utterance. Blocking; runs in a worker thread."""

    def create_session(self) -> STTSession:
        return _BatchSession(self)


class _BatchSession(STTSession):
    def __init__(self, stt: BatchSTT) -> None:
        self._stt = stt
        self._buffer = bytearray()

    async def feed(self, chunk: bytes) -> str | None:
        self._buffer.extend(chunk)
        return None  # TODO (optional): periodic re-transcription for partials

    async def finish(self) -> str:
        return await asyncio.to_thread(self._stt.transcribe, bytes(self._buffer))
