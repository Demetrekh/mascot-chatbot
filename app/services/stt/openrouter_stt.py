import base64
import io
import logging
import time
import wave

import httpx

from app.config import STT_SAMPLE_RATE
from app.services.stt.base import BatchSTT, whisper_language

logger = logging.getLogger(__name__)

TRANSCRIPTIONS_URL = "https://openrouter.ai/api/v1/audio/transcriptions"


def pcm16_to_wav(pcm: bytes) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(STT_SAMPLE_RATE)
        wav.writeframes(pcm)
    return buffer.getvalue()


def parse_language_models(text: str) -> dict[str, str]:
    """ "ka=openai/whisper-large-v3, hi=..." (STT_OPENROUTER_LANGUAGE_MODELS) -> {"ka": ...}."""
    pairs = (item.split("=", 1) for item in text.split(",") if "=" in item)
    return {code.strip(): model.strip() for code, model in pairs if code.strip() and model.strip()}


class OpenRouterSTT(BatchSTT):
    """Hosted transcription via OpenRouter (e.g. openai/whisper-large-v3-turbo).

    The utterance is uploaded as WAV on speech_end; nothing runs on the local CPU. Calls run in
    parallel (no model lock). `prompt` (conversation context) is sent along; some providers
    honour it (OpenAI, Groq), others ignore it.
    """

    serialize = False

    def __init__(
        self,
        api_key: str,
        model: str,
        language: str,
        provider: str = "",
        timeout_s: float = 15.0,
        language_models: dict[str, str] | None = None,
    ) -> None:
        super().__init__(partials=None)
        self._model = model
        self._language = language
        self._provider = provider
        # Per-language model overrides, e.g. {"ka": "<a model better at Georgian>"}
        self._language_models = language_models or {}
        # One client for the app's lifetime: keeps the TLS connection open between utterances.
        self._client = httpx.Client(
            headers={"Authorization": f"Bearer {api_key}"}, timeout=timeout_s
        )
        logger.info(
            "openrouter STT: model=%s provider=%s per-language=%s",
            model,
            provider or "OpenRouter default",
            self._language_models or "none",
        )

    def warm_up(self) -> None:
        """One tiny request (0.5 s of silence, ~$0.0000015): opens the TLS connection and lets
        OpenRouter pick a provider, so the first real sentence isn't the slow one."""
        started = time.perf_counter()
        self.transcribe(bytes(16_000))
        logger.info("openrouter STT warmed up in %.2f s", time.perf_counter() - started)

    def transcribe(
        self, pcm: bytes, *, fast: bool = False, prompt: str = "", language: str = ""
    ) -> str:
        if not pcm:
            return ""
        code = whisper_language(language, self._language)  # None: Whisper detects it
        model = self._language_models.get(language or self._language, self._model)
        body: dict = {
            "model": model,
            "input_audio": {
                "data": base64.b64encode(pcm16_to_wav(pcm)).decode("ascii"),
                "format": "wav",
            },
            "temperature": 0,
        }
        if code:
            body["language"] = code
        if prompt:
            body["prompt"] = prompt[-400:]  # recent context only (Groq: 224-token limit)
        if self._provider and model == self._model:  # the provider may not serve the others
            body["provider"] = {"order": [self._provider]}
        started = time.perf_counter()
        response = self._client.post(TRANSCRIPTIONS_URL, json=body)
        if response.status_code >= 400:
            # Body only (never the request headers): it holds the error message, not the key.
            raise RuntimeError(f"OpenRouter STT {response.status_code}: {response.text[:300]}")
        text = (response.json().get("text") or "").strip()
        logger.info(
            "openrouter STT [%s, %s]: %.2f s for %.1f s of audio -> %r",
            code or "auto",
            model,
            time.perf_counter() - started,
            len(pcm) / (STT_SAMPLE_RATE * 2),
            text[:60],
        )
        return text
