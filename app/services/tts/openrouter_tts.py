import httpx

from app.config import settings
from app.services.tts.base import TTS

_ENDPOINT = "https://openrouter.ai/api/v1/audio/speech"


class OpenRouterTTS(TTS):
    def __init__(self, model: str, voice: str) -> None:
        key = settings.openrouter.api_key
        if key is None:
            raise ValueError("OPENROUTER_API_KEY is required for OpenRouter TTS")
        self._api_key = key.get_secret_value()
        self._model = model
        self._voice = voice

    def synthesize(self, text: str) -> bytes:
        resp = httpx.post(
            _ENDPOINT,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self._model,
                "input": text,
                "voice": self._voice,
                "response_format": "pcm",
            },
            timeout=30.0,
        )
        resp.raise_for_status()
        print(f"TTS response: {len(resp.content)} bytes, headers: {dict(resp.headers)}")
        return resp.content