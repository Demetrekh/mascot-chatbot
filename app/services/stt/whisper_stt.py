import asyncio

import numpy as np
from faster_whisper import WhisperModel

from app.services.stt.base import STT, STTSession


def pcm16_to_float32(pcm: bytes) -> np.ndarray:
    pcm = pcm[: len(pcm) // 2 * 2]  # drop a dangling odd byte
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0


class FasterWhisperSTT(STT):
    """Not streaming: buffers the utterance and transcribes it on finish()."""

    def __init__(
        self, model_size: str, device: str, compute_type: str, language: str, download_root: str
    ) -> None:
        self._model = WhisperModel(
            model_size, device=device, compute_type=compute_type, download_root=download_root
        )
        self._language = language

    def create_session(self) -> STTSession:
        return _WhisperSession(self)

    def transcribe(self, pcm: bytes) -> str:
        """Blocking; call from a worker thread."""
        audio = pcm16_to_float32(pcm)
        if audio.size == 0:
            return ""
        segments, _ = self._model.transcribe(audio, language=self._language, beam_size=5)
        return " ".join(segment.text.strip() for segment in segments).strip()


class _WhisperSession(STTSession):
    def __init__(self, stt: FasterWhisperSTT) -> None:
        self._stt = stt
        self._buffer = bytearray()

    async def feed(self, chunk: bytes) -> str | None:
        self._buffer.extend(chunk)
        return None

    async def finish(self) -> str:
        return await asyncio.to_thread(self._stt.transcribe, bytes(self._buffer))
