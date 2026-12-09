from collections.abc import AsyncIterator
import re
from functools import lru_cache

from app.config import TTSProvider, settings
from app.services.tts.base import TTS

__all__ = ["TTS", "get_tts"]


@lru_cache
def get_tts() -> TTS:
    cfg = settings.tts
    match cfg.provider:
        case TTSProvider.OPENROUTER:
            from app.services.tts.openrouter_tts import OpenRouterTTS

            return OpenRouterTTS(model=cfg.model, voice=cfg.voice)
    raise ValueError(f"Unknown TTS provider: {cfg.provider}")


