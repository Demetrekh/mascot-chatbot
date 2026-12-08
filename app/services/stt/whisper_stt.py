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
    ) -> None:
        super().__init__(partials)
        self._model = WhisperModel(
            model_size, device=device, compute_type=compute_type, download_root=download_root
        )
        self._language = language

    def transcribe(self, pcm: bytes, *, fast: bool = False) -> str:
        audio = pcm16_to_float32(pcm)
        if audio.size == 0:
            return ""
        segments, _ = self._model.transcribe(
            audio, language=self._language, beam_size=1 if fast else 5
        )
        return " ".join(segment.text.strip() for segment in segments).strip()
