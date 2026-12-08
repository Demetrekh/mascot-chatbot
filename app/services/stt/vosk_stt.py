import asyncio
import json
from pathlib import Path

from vosk import KaldiRecognizer, Model, SetLogLevel

from app.services.stt.base import STT, STTSession


class VoskSTT(STT):
    """True streaming: returns partial transcripts while audio arrives."""

    def __init__(self, model_path: str, sample_rate: int) -> None:
        if not Path(model_path).is_dir():
            raise FileNotFoundError(
                f"Vosk model not found at '{model_path}'. Download one from "
                "https://alphacephei.com/vosk/models, unzip it into models/ and set VOSK_MODEL_PATH."
            )
        SetLogLevel(-1)
        self._model = Model(model_path)
        self._sample_rate = sample_rate

    def create_session(self, context: str = "") -> STTSession:  # no prompting in Vosk
        return _VoskSession(KaldiRecognizer(self._model, self._sample_rate))


class _VoskSession(STTSession):
    def __init__(self, recognizer: KaldiRecognizer) -> None:
        self._rec = recognizer
        self._done: list[str] = []  # segments Vosk already finalized inside this utterance

    async def feed(self, chunk: bytes) -> str | None:
        return await asyncio.to_thread(self._feed, chunk)

    def _feed(self, chunk: bytes) -> str:
        if self._rec.AcceptWaveform(chunk):
            self._add(json.loads(self._rec.Result()).get("text", ""))
            return self._join()
        return self._join(json.loads(self._rec.PartialResult()).get("partial", ""))

    async def finish(self) -> str:
        final = await asyncio.to_thread(self._rec.FinalResult)
        self._add(json.loads(final).get("text", ""))
        return self._join()

    def _add(self, text: str) -> None:
        if text:
            self._done.append(text)

    def _join(self, tail: str = "") -> str:
        return " ".join(part for part in (*self._done, tail) if part)
