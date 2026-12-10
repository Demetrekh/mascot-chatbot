import logging
import time
from pathlib import Path

import numpy as np
import onnx_asr
import onnxruntime as ort

from app.logs import quote
from app.services.stt.base import BatchSTT
from app.services.stt.whisper_stt import pcm16_to_float32

logger = logging.getLogger(__name__)


class ParakeetSTT(BatchSTT):
    """NVIDIA Parakeet TDT (ONNX via onnx-asr). Transcribes the utterance on speech_end.

    Unlike Whisper there is no fixed 30 s window and no word-by-word decoding loop, so short
    sentences are cheap on CPU. Outputs punctuation and capitalization. No prompting: the
    conversation context is ignored (the LLM's <heard> correction still uses it).
    """

    english_only = True  # parakeet-tdt-0.6b-v2

    def __init__(self, model: str, path: str, quantization: str, cpu_threads: int = 0) -> None:
        super().__init__(partials=None)
        options = ort.SessionOptions()
        if cpu_threads:
            options.intra_op_num_threads = cpu_threads
        started = time.perf_counter()
        # onnx-asr downloads into `path` if it doesn't exist yet, else loads it from there.
        # (A direct folder avoids a known Hugging Face cache issue with ONNX external data.)
        downloading = not Path(path).is_dir()
        if downloading:
            logger.info("downloading %s (%s) into %s ...", model, quantization or "fp32", path)
        self._model = onnx_asr.load_model(
            model,
            path,
            quantization=quantization or None,
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        logger.debug(
            "parakeet loaded: model=%s quantization=%s cpu_threads=%s in %.1f s",
            model,
            quantization or "fp32",
            cpu_threads or "default",
            time.perf_counter() - started,
        )
        self._warm_up()

    def _warm_up(self) -> None:
        started = time.perf_counter()
        self._model.recognize(np.zeros(16_000, dtype=np.float32), sample_rate=16_000)
        logger.debug("parakeet warmed up in %.2f s", time.perf_counter() - started)

    def transcribe(
        self, pcm: bytes, *, fast: bool = False, prompt: str = "", language: str = ""
    ) -> str:
        audio = pcm16_to_float32(pcm)
        if audio.size == 0:
            return ""
        started = time.perf_counter()
        text = str(self._model.recognize(audio, sample_rate=16_000)).strip()
        logger.debug(
            "parakeet %s: %.2f s for %.1f s of audio -> %s",
            "fast " if fast else "final",
            time.perf_counter() - started,
            audio.size / 16_000,
            quote(text, 60),
        )
        return text
