"""Cartesia Sonic TTS over REST (/tts/bytes): raw PCM streamed back while it is generated."""

import httpx

from app.services.tts.base import TTS

_ENDPOINT = "https://api.cartesia.ai/tts/bytes"
_API_VERSION = "2026-08-14"  # Cartesia-Version header
CHUNK_SIZE = 12_000  # 250 ms at 24 kHz 16-bit mono


class CartesiaTTS(TTS):
    whole_sentences = True
    short_first = True
    max_parallel = 2

    def __init__(self, *, api_key: str, model: str, voice: str, language: str) -> None:
        self._body = {
            "model_id": model,
            "voice": {"mode": "id", "id": voice},
            "language": language,
            "output_format": {"container": "raw", "encoding": "pcm_s16le", "sample_rate": 24000},
        }
        self._aclient = httpx.AsyncClient(
            headers={"X-API-Key": api_key, "Cartesia-Version": _API_VERSION},
            timeout=30.0,
            limits=httpx.Limits(keepalive_expiry=120),
        )

    async def synthesize_stream(self, text: str):
        body = {**self._body, "transcript": text}
        async with self._aclient.stream("POST", _ENDPOINT, json=body) as resp:
            if resp.is_error:
                await resp.aread()
                raise RuntimeError(f"Cartesia TTS {resp.status_code}: {resp.text[:200]}")
            async for chunk in resp.aiter_bytes(CHUNK_SIZE):
                yield chunk