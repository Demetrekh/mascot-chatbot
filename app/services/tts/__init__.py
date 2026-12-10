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
        case TTSProvider.KOKORO:
            from app.services.tts.kokoro_tts import KokoroTTS

            return KokoroTTS(
                voice=cfg.kokoro_voice,
                lang_code=cfg.kokoro_lang,
                speed=cfg.kokoro_speed,
                device=cfg.kokoro_device,
            )
        case TTSProvider.DEEPGRAM:
            from app.services.tts.deepgram_tts import DeepgramTTS

            key = settings.deepgram.api_key
            if key is None:
                raise ValueError("DEEPGRAM_API_KEY is required when TTS_PROVIDER=deepgram")
            return DeepgramTTS(api_key=key.get_secret_value(), model=cfg.deepgram_model)

        case TTSProvider.CARTESIA:
            from app.services.tts.cartesia_tts import CartesiaTTS

            key = settings.cartesia.api_key
            if key is None:
                raise ValueError("CARTESIA_API_KEY is required when TTS_PROVIDER=cartesia")

            if not cfg.cartesia_voice:
                raise ValueError("TTS_CARTESIA_VOICE is required when TTS_PROVIDER=cartesia")

            return CartesiaTTS(
                api_key=key.get_secret_value(),
                model=cfg.cartesia_model,
                voice=cfg.cartesia_voice,
                language=cfg.cartesia_language,
            )
    raise ValueError(f"Unknown TTS provider: {cfg.provider}")
