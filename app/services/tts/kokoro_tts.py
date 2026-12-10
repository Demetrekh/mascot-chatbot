"""Kokoro TTS: local 82M model, no network on the critical path. Output: PCM16, 24 kHz, mono.

Needs espeak-ng installed on the system for words outside Kokoro's dictionary (otherwise those
words are skipped, with a warning at startup).
"""

import asyncio
import logging

import numpy as np
import spacy
from kokoro import KPipeline

from app.services.tts.base import TTS

logger = logging.getLogger(__name__)

_REPO_ID = "hexgrad/Kokoro-82M"
_CHUNK_BYTES = 9_600  # ~200 ms at 24 kHz 16-bit mono
_SPACY_MODEL = "en_core_web_sm"  # used by misaki's English G2P


class KokoroTTS(TTS):
    def __init__(self, voice: str, lang_code: str, speed: float, device: str) -> None:
        # misaki would otherwise try to pip-install the spaCy model during startup (hangs/fails).
        if lang_code in ("a", "b") and not spacy.util.is_package(_SPACY_MODEL):
            raise RuntimeError(
                f"Kokoro needs the spaCy model {_SPACY_MODEL!r}: run `uv sync` (it is in pyproject)."
            )
        logger.info("kokoro: loading model (first run downloads ~330 MB from Hugging Face)")
        self._pipeline = KPipeline(lang_code=lang_code, repo_id=_REPO_ID, device=device or None)
        self._voice = voice
        self._speed = speed
        # One inference at a time: parallel requests from /talk would only compete for the same
        # CPU/GPU. asyncio.Lock wakes waiters in order, so chunks are synthesized in reply order.
        self._lock = asyncio.Lock()
        self._synthesize("Hi.")  # load the voice and warm up the model before the first turn
        logger.info("kokoro: ready (voice=%s, device=%s)", voice, self._pipeline.model.device)

    def _synthesize(self, text: str) -> bytes:
        """Blocking: text -> PCM16 bytes."""
        pieces = []
        for result in self._pipeline(text, voice=self._voice, speed=self._speed):
            if result.audio is not None:
                pieces.append(result.audio.detach().cpu().numpy())
        if not pieces:
            return b""
        audio = np.concatenate(pieces)
        return (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16).tobytes()

    async def synthesize_stream(self, text: str):
        async with self._lock:
            pcm = await asyncio.to_thread(self._synthesize, text)
        for i in range(0, len(pcm), _CHUNK_BYTES):
            yield pcm[i : i + _CHUNK_BYTES]
