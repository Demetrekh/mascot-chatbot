import httpx

from app.config import settings
from app.services.tts.base import TTS

_ENDPOINT = "https://openrouter.ai/api/v1/audio/speech"
_WARM_UP_URL = "https://openrouter.ai/api/v1/key"  # small authenticated GET: opens the connection
CHUNK_SIZE = 9_600  # ~200ms at 24 kHz 16-bit mono


class OpenRouterTTS(TTS):
    # ~1.8 s per request (Gemini), short or long: short pieces gain nothing, only vary the voice.
    whole_sentences = True
    short_first = False

    def __init__(self, model: str, voice: str) -> None:
        key = settings.openrouter.api_key
        if key is None:
            raise ValueError("OPENROUTER_API_KEY is required for OpenRouter TTS")
        self._model = model
        self._voice = voice
        self._aclient = httpx.AsyncClient(
            headers={
                "Authorization": f"Bearer {key.get_secret_value()}",
                "Content-Type": "application/json",
            },
            timeout=30.0,
            # httpx drops idle connections after 5 s by default, so every turn re-did TLS.
            limits=httpx.Limits(keepalive_expiry=120),
        )

    async def warm_up(self) -> None:
        await self._aclient.get(_WARM_UP_URL)

    async def synthesize_stream(self, text: str):

        async with self._aclient.stream(
            "POST",
            _ENDPOINT,
            json={
                "model": self._model,
                "input": text,
                "voice": self._voice,
                "response_format": "pcm",
            },
        ) as resp:
            resp.raise_for_status()
            async for chunk in resp.aiter_bytes(CHUNK_SIZE):
                yield chunk
