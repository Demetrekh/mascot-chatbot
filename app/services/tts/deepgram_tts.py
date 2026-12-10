"""Deepgram Aura TTS over REST: audio is streamed back while it is generated, so the first bytes
arrive long before the clip is complete (unlike OpenRouter/Gemini, which sends the whole clip)."""

import httpx

from app.services.tts.base import TTS

_ENDPOINT = "https://api.deepgram.com/v1/speak"
_WARM_UP_URL = (
    "https://api.deepgram.com/v1/projects"  # small authenticated GET: opens the connection
)
CHUNK_SIZE = 12_000  # 250 ms at 24 kHz 16-bit mono


class DeepgramTTS(TTS):
    # Streams audio as it is generated, so a short first chunk starts playback sooner; after it,
    # whole sentences (each request is intoned on its own: phrase-sized chunks sounded choppy).
    whole_sentences = True
    short_first = True
    # Measured: first byte ~270 ms for a request on its own, 570-820 ms with 3-4 at once. Aura
    # generates ~2-3x faster than real time, so 2 at a time keeps ahead of playback.
    max_parallel = 2

    def __init__(self, *, api_key: str, model: str) -> None:
        # Raw PCM16 24 kHz mono (no WAV header): the format the browser plays.
        self._params = {
            "model": model,
            "encoding": "linear16",
            "container": "none",
            "sample_rate": "24000",
        }
        self._aclient = httpx.AsyncClient(
            headers={"Authorization": f"Token {api_key}"},
            timeout=30.0,
            limits=httpx.Limits(keepalive_expiry=120),  # default 5 s: most turns re-did TLS
        )

    async def warm_up(self) -> None:
        await self._aclient.get(_WARM_UP_URL)

    async def synthesize_stream(self, text: str):
        async with self._aclient.stream(
            "POST", _ENDPOINT, params=self._params, json={"text": text}
        ) as resp:
            if resp.is_error:
                await resp.aread()  # error details come back as JSON
                raise RuntimeError(f"Deepgram TTS {resp.status_code}: {resp.text[:200]}")
            async for chunk in resp.aiter_bytes(CHUNK_SIZE):
                yield chunk
