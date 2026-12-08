import numpy as np
from faster_whisper import WhisperModel

from app.services.stt.base import BatchSTT, PartialConfig


def pcm16_to_float32(pcm: bytes) -> np.ndarray:
    pcm = pcm[: len(pcm) // 2 * 2]  # drop a dangling odd byte
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0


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
        local_only: bool = False,
        beam_size: int = 5,
        cpu_threads: int = 0,
        initial_prompt: str = "",
    ) -> None:
        super().__init__(partials)
        self._model = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
            download_root=download_root,
            local_files_only=local_only,
            cpu_threads=cpu_threads,
        )
        self._language = language
        self._vad_filter = vad_filter
        self._beam_size = beam_size
        self._initial_prompt = initial_prompt or None

    def transcribe(self, pcm: bytes, *, fast: bool = False) -> str:
        audio = pcm16_to_float32(pcm)
        if audio.size == 0:
            return ""
        segments, _ = self._model.transcribe(
            audio,
            language=self._language,
            beam_size=1 if fast else self._beam_size,
            initial_prompt=self._initial_prompt,
            # Whisper invents text ("Thank you.") on non-speech audio. vad_filter cuts
            # non-speech parts before decoding (second Silero pass, server side).
            vad_filter=self._vad_filter,
            condition_on_previous_text=False,  # avoids repetition/hallucination loops
            # One decode only. The default retries at 5 higher temperatures when the result
            # looks unreliable (typical on noisy audio) -> up to 6x the time (seen: 12 s).
            temperature=0.0,
        )
        return " ".join(segment.text.strip() for segment in segments).strip()
