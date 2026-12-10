"""OpenRouter STT — sends audio to OpenRouter's transcription API."""

import base64
import io
import logging
import wave

import httpx

from app.config import settings
from app.services.stt.base import BatchSTT, PartialConfig

logger = logging.getLogger(__name__)

_ENDPOINT = "https://openrouter.ai/api/v1/audio/transcriptions"


def _pcm_to_wav(pcm: bytes, sample_rate: int = 16000) -> bytes:
    """Wrap raw PCM16 mono in a WAV header."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


class OpenRouterSTT(BatchSTT):
    """Batch STT via OpenRouter's Whisper API."""

    def __init__(
        self,
        model: str,
        language: str,
        partials: PartialConfig | None = None,
    ) -> None:
        super().__init__(partials)
        self._model = model
        self._language = language
        key = settings.openrouter.api_key
        if key is None:
            raise ValueError("OPENROUTER_API_KEY is required for OpenRouter STT")
        self._client = httpx.Client(
            headers={
                "Authorization": f"Bearer {key.get_secret_value()}",
                "Content-Type": "application/json",
            },
            timeout=30.0,
            # httpx drops idle connections after 5 s by default, so every turn re-did TLS.
            limits=httpx.Limits(keepalive_expiry=120),
        )

    def transcribe(self, pcm: bytes, *, fast: bool = False) -> str:
        if len(pcm) < 100:
            return ""

        wav_bytes = _pcm_to_wav(pcm)
        audio_b64 = base64.b64encode(wav_bytes).decode("ascii")

        model = "openai/whisper-large-v3-turbo" if fast else self._model

        resp = self._client.post(
            _ENDPOINT,
            json={
                "provider": {"order": ["prime-intellect"]},
                "model": model,
                "input_audio": {"data": audio_b64, "format": "wav"},
                **({"language": self._language} if self._language else {}),
            },
        )
        resp.raise_for_status()
        return (resp.json().get("text") or "").strip()
