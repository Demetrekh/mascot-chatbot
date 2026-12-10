"""Speaker lock: remember the user's voice, ignore utterances from other people nearby.

A speaker-embedding model (sherpa-onnx) turns an utterance into a "voiceprint" (a few hundred
numbers describing the voice, not the words: works for any language). The first long-enough utterance of a connection
enrolls the user; later utterances are compared with it (cosine similarity). Accepted utterances
refine the voiceprint. Voiceprints live in memory only, per connection (biometric data: never
saved).
"""

import logging
import threading
import time
from dataclasses import KW_ONLY, dataclass, field, replace
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Protocol

import httpx
import numpy as np

from app.config import STT_SAMPLE_RATE, SpeakerSettings, settings

logger = logging.getLogger(__name__)

BYTES_PER_MS = STT_SAMPLE_RATE * 2 // 1000  # PCM16 mono
REFINE_MARGIN = 0.1  # score above the threshold needed to update the voiceprint


class Encoder(Protocol):
    def speech(self, pcm: bytes) -> bytes:
        """Only the speech parts of PCM16 16 kHz mono audio (b"" if none). Blocking."""
        ...

    def embed(self, pcm: bytes) -> np.ndarray:
        """L2-normalized voiceprint of PCM16 16 kHz mono audio. Blocking."""
        ...


def download_model(url: str, directory: str) -> Path:
    """The model file in `directory`, downloaded from `url` the first time."""
    path = Path(directory) / url.rsplit("/", 1)[-1]
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")  # an interrupted download isn't used
    logger.info("downloading speaker model %s ...", path.name)
    with httpx.stream("GET", url, follow_redirects=True, timeout=120) as response:
        response.raise_for_status()
        with partial.open("wb") as file:
            for chunk in response.iter_bytes():
                file.write(chunk)
    partial.replace(path)
    return path


class SherpaEncoder:
    """Speaker embeddings via sherpa-onnx, which also computes the model's audio features
    (Kaldi fbank) itself: no hand-written feature code to get subtly wrong."""

    def __init__(self, cfg: SpeakerSettings) -> None:
        import sherpa_onnx

        started = time.perf_counter()
        path = download_model(cfg.model_url, cfg.model_dir)
        config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(path), num_threads=cfg.threads, debug=False, provider="cpu"
        )
        if not config.validate():
            raise ValueError(f"invalid speaker model config: {config}")
        self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)
        self._lock = threading.Lock()  # one extraction at a time (they take a few ms)
        self.embed(bytes(STT_SAMPLE_RATE * 2))  # warm-up (1 s of silence)
        logger.debug(
            "speaker model %s loaded in %.2f s (dim %d)",
            path.name,
            time.perf_counter() - started,
            self._extractor.dim,
        )

    def speech(self, pcm: bytes) -> bytes:
        from app.services.speaker.speech import speech_only  # Silero VAD, loaded when used

        return speech_only(pcm)

    def embed(self, pcm: bytes) -> np.ndarray:
        samples = np.frombuffer(pcm[: len(pcm) // 2 * 2], dtype=np.int16)
        waveform = np.ascontiguousarray(samples, dtype=np.float32) / 32768.0  # -1..1
        with self._lock:
            stream = self._extractor.create_stream()
            stream.accept_waveform(sample_rate=STT_SAMPLE_RATE, waveform=waveform)
            stream.input_finished()
            if not self._extractor.is_ready(stream):
                raise ValueError("audio too short for a voiceprint")
            embedding = self._extractor.compute(stream)
        return _normalize(np.array(embedding))


def _normalize(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32)
    return vector / max(float(np.linalg.norm(vector)), 1e-9)


@lru_cache
def get_speaker_encoder() -> Encoder | None:
    """The voiceprint model, or None when SPEAKER_LOCK is off (created once)."""
    return SherpaEncoder(settings.speaker) if settings.speaker.lock else None


class Verdict(StrEnum):
    SHORT = "short"  # too short to judge: let through
    WAITING = "waiting"  # no voice enrolled yet, too short to enroll: let through
    ENROLLED = "enrolled"  # no voice yet: becomes the user's voice (once learned)
    MATCH = "match"
    OTHER = "other"  # someone else: ignore


@dataclass(frozen=True)
class Check:
    verdict: Verdict
    _: KW_ONLY  # the rest by name only (adding a field must not shift positional ones)
    score: float | None = None  # similarity to the user's voice (MATCH / OTHER)
    speech_ms: int = 0  # speech in the utterance (silence and noise cut away)
    took_ms: int = 0  # how long the check took (speech detection + voiceprint)
    embedding: np.ndarray | None = field(default=None, repr=False, compare=False)

    @property
    def accepted(self) -> bool:
        return self.verdict != Verdict.OTHER


class SpeakerLock:
    """Per connection. Two steps, so noise never becomes the user's voice:

    1. `check(pcm)`: is this the user? Blocking (VAD + model): call via asyncio.to_thread.
       Runs while the utterance is transcribed. Changes nothing.
    2. `learn(check)`: once the transcript shows it was real speech, enroll / refine the voice.

    Enrollment is provisional until ENROLL_TOTAL_MS of the user's speech has been collected:
    until then every matching utterance refines the voiceprint, so a weak first one ("Hello",
    0.6 s) improves quickly. After that only clearly matching ones do.
    """

    def __init__(self, encoder: Encoder, cfg: SpeakerSettings) -> None:
        self._encoder = encoder
        self._cfg = cfg
        self._voice: np.ndarray | None = None  # sum of accepted voiceprints, weighted by ms
        self._voice_ms = 0  # speech the voiceprint is built from

    @property
    def enrolled(self) -> bool:
        return self._voice is not None

    def reset(self) -> None:
        """Forget the voice: the next long-enough utterance enrolls again."""
        self._voice, self._voice_ms = None, 0

    def check(self, pcm: bytes) -> Check:
        started = time.perf_counter()
        result = self._check(pcm)
        return replace(result, took_ms=round((time.perf_counter() - started) * 1000))

    def _check(self, pcm: bytes) -> Check:
        speech = self._encoder.speech(pcm)
        ms = len(speech) // BYTES_PER_MS
        if ms < self._cfg.min_audio_ms:
            return Check(Verdict.SHORT, speech_ms=ms)
        if self._voice is None and ms < self._cfg.enroll_min_ms:
            return Check(Verdict.WAITING, speech_ms=ms)
        embedding = self._encoder.embed(speech)
        if self._voice is None:
            return Check(Verdict.ENROLLED, speech_ms=ms, embedding=embedding)
        score = self._score(embedding)
        verdict = Verdict.MATCH if score >= self._cfg.threshold else Verdict.OTHER
        return Check(verdict, score=score, speech_ms=ms, embedding=embedding)

    def learn(self, check: Check) -> bool:
        """Use an accepted, real (non-noise) utterance for the voiceprint. True if this
        enrolled the voice (first time since start/reset)."""
        if check.embedding is None or not check.accepted:
            return False
        weighted = check.embedding * check.speech_ms
        if self._voice is None:
            self._voice, self._voice_ms = weighted, check.speech_ms
            return True
        provisional = self._voice_ms < self._cfg.enroll_total_ms
        # After enrollment, only long, clearly matching utterances refine the voiceprint, so a
        # borderline other voice can't slowly pull it towards itself.
        needed = self._cfg.threshold + (0.0 if provisional else REFINE_MARGIN)
        if check.speech_ms >= self._cfg.enroll_min_ms and self._score(check.embedding) >= needed:
            self._voice, self._voice_ms = self._voice + weighted, self._voice_ms + check.speech_ms
        return False

    def _score(self, embedding: np.ndarray) -> float:
        return float(np.dot(_normalize(self._voice), embedding))
