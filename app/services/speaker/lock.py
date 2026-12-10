"""Speaker lock: remember the user's voice, ignore utterances from other people nearby.

A speaker-embedding model turns an utterance into a "voiceprint" (256 numbers describing the
voice, not the words: works for any language). The first long-enough utterance of a connection
enrolls the user; later utterances are compared with it (cosine similarity). Accepted utterances
refine the voiceprint. Voiceprints live in memory only, per connection (biometric data: never
saved).
"""

import logging
import time
from dataclasses import dataclass, field
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Protocol

import numpy as np

from app.config import STT_SAMPLE_RATE, SpeakerSettings, settings
from app.services.speaker.fbank import fbank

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


class WeSpeakerEncoder:
    """WeSpeaker ResNet34 (ONNX): fbank features [1, T, 80] -> 256-dim embedding."""

    def __init__(self, cfg: SpeakerSettings) -> None:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download

        started = time.perf_counter()
        path = Path(cfg.model_dir) / cfg.model_file
        if not path.exists():
            logger.info("downloading speaker model %s (~27 MB)...", cfg.model_repo)
            path = Path(hf_hub_download(cfg.model_repo, cfg.model_file, local_dir=cfg.model_dir))
        self._session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self._input = self._session.get_inputs()[0].name  # "feats"
        self.embed(bytes(STT_SAMPLE_RATE * 2))  # warm-up (1 s of silence)
        logger.info("speaker model loaded in %.2f s", time.perf_counter() - started)

    def speech(self, pcm: bytes) -> bytes:
        from app.services.speaker.speech import speech_only  # Silero VAD, loaded when used

        return speech_only(pcm)

    def embed(self, pcm: bytes) -> np.ndarray:
        samples = np.frombuffer(pcm[: len(pcm) // 2 * 2], dtype=np.int16)
        feats = fbank(samples)
        feats = feats - feats.mean(axis=0)  # mean normalization (CMN), as in WeSpeaker
        (embedding,) = self._session.run(None, {self._input: feats[None, :, :]})
        return _normalize(embedding[0])


def _normalize(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32)
    return vector / max(float(np.linalg.norm(vector)), 1e-9)


@lru_cache
def get_speaker_encoder() -> Encoder | None:
    """The voiceprint model, or None when SPEAKER_LOCK is off (created once)."""
    return WeSpeakerEncoder(settings.speaker) if settings.speaker.lock else None


class Verdict(StrEnum):
    SHORT = "short"  # too short to judge: let through
    WAITING = "waiting"  # no voice enrolled yet, too short to enroll: let through
    ENROLLED = "enrolled"  # no voice yet: becomes the user's voice (once learned)
    MATCH = "match"
    OTHER = "other"  # someone else: ignore


@dataclass(frozen=True)
class Check:
    verdict: Verdict
    score: float | None = None  # similarity to the user's voice (MATCH / OTHER)
    speech_ms: int = 0  # speech in the utterance (silence and noise cut away)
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
        return Check(verdict, score, ms, embedding)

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
