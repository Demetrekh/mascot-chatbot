import logging
import time

import numpy as np
from faster_whisper import WhisperModel

from app.logs import quote
from app.services.stt.base import BatchSTT, PartialConfig, whisper_language

logger = logging.getLogger(__name__)


def pcm16_to_float32(pcm: bytes) -> np.ndarray:
    pcm = pcm[: len(pcm) // 2 * 2]  # drop a dangling odd byte
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0


# Whisper only uses the last ~224 prompt tokens; keep the end of the text (most relevant).
PROMPT_MAX_CHARS = 400


def _prompt_tail(prompt: str) -> str:
    prompt = " ".join(prompt.split())
    if len(prompt) <= PROMPT_MAX_CHARS:
        return prompt
    cut = prompt[-PROMPT_MAX_CHARS:]
    return cut[cut.find(" ") + 1 :]  # don't start mid-word


class FasterWhisperSTT(BatchSTT):
    """Not streaming: the utterance is buffered and transcribed on speech_end."""

    def __init__(
        self,
        model_size: str,
        device: str,
        compute_type: str,
        language: str,
        download_root: str,
        partials: PartialConfig | None = None,
        vad_filter: bool = True,
        beam_size: int = 1,
        cpu_threads: int = 0,
    ) -> None:
        super().__init__(partials)
        self._model = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
            download_root=download_root,
            cpu_threads=cpu_threads,
        )
        self._language = language
        self._vad_filter = vad_filter
        self._beam_size = beam_size
        ct2 = self._model.model  # the underlying CTranslate2 model: what was actually chosen
        logger.debug(
            "faster-whisper loaded: model=%s device=%s compute_type=%s cpu_threads=%s beam=%s "
            "vad_filter=%s",
            model_size,
            ct2.device,
            ct2.compute_type,
            cpu_threads or "default(4)",
            beam_size,
            vad_filter,
        )
        self._warm_up()

    def _warm_up(self) -> None:
        """Run one tiny decode at startup so the first real sentence isn't slowed by lazy init."""
        started = time.perf_counter()
        segments, _ = self._model.transcribe(
            np.zeros(16_000, dtype=np.float32),
            language=whisper_language("", self._language),
            beam_size=1,
            vad_filter=False,  # silence would be cut away and nothing would be decoded
            without_timestamps=True,
        )
        list(segments)  # segments are lazy; consume to actually run the model
        logger.debug("faster-whisper warmed up in %.2f s", time.perf_counter() - started)

    def transcribe(
        self, pcm: bytes, *, fast: bool = False, prompt: str = "", language: str = ""
    ) -> str:
        audio = pcm16_to_float32(pcm)
        if audio.size == 0:
            return ""
        started = time.perf_counter()
        text = self._decode(audio, fast, prompt, language)
        logger.debug(
            "whisper %s [%s]: %.2f s for %.1f s of audio -> %s",
            "fast" if fast else "final",
            whisper_language(language, self._language) or "auto",
            time.perf_counter() - started,
            audio.size / 16_000,
            quote(text, 60),
        )
        return text

    def _decode(self, audio: np.ndarray, fast: bool, prompt: str = "", language: str = "") -> str:
        segments, _ = self._model.transcribe(
            audio,
            # None: detect (English-only ".en" models always use English)
            language=whisper_language(language, self._language),
            beam_size=1 if fast else self._beam_size,
            # One decode only. The default retries at 5 higher temperatures when the result looks
            # unreliable (typical on noisy audio) -> up to 6x the time.
            temperature=0.0,
            without_timestamps=True,  # we only need the text; fewer tokens to decode
            # Whisper invents text ("Thank you.") on non-speech audio. vad_filter cuts
            # non-speech parts before decoding (second Silero pass, server side).
            vad_filter=self._vad_filter,
            condition_on_previous_text=False,  # avoids repetition/hallucination loops
            # Context (the bot's last reply): biases decoding toward words that fit the
            # conversation, e.g. "capital of Georgia" over "month or of Georgia".
            initial_prompt=_prompt_tail(prompt) or None,
        )
        return " ".join(segment.text.strip() for segment in segments).strip()
