from functools import lru_cache

from app.config import STT_SAMPLE_RATE, STTProvider, settings
from app.services.stt.base import STT, BatchSTT, PartialConfig, STTSession

__all__ = ["STT", "BatchSTT", "PartialConfig", "STTSession", "get_stt"]


@lru_cache
def get_stt() -> STT:
    """Return the configured STT provider (loaded once). Imports are lazy so unused providers
    don't need their packages or models."""
    cfg = settings.stt
    partials = (
        PartialConfig(interval_ms=cfg.partial_interval_ms, min_audio_ms=cfg.partial_min_audio_ms)
        if cfg.partials
        else None
    )
    match cfg.provider:
        case STTProvider.FASTER_WHISPER:
            from app.services.stt.whisper_stt import FasterWhisperSTT

            return FasterWhisperSTT(
                model_size=cfg.whisper_model,
                device=cfg.whisper_device,
                compute_type=cfg.whisper_compute_type,
                language=cfg.language,
                download_root=cfg.whisper_download_root,
                partials=partials,
            )
        case STTProvider.VOSK:
            from app.services.stt.vosk_stt import VoskSTT

            return VoskSTT(model_path=cfg.vosk_model_path, sample_rate=STT_SAMPLE_RATE)
        case STTProvider.OPENROUTER:
            from app.services.stt.openrouter_stt import OpenRouterSTT

            return OpenRouterSTT(
                model=cfg.openrouter_stt_model,
                language=cfg.language,
                partials=partials,
            )
        case STTProvider.DEEPGRAM:
            from app.services.stt.deepgram_stt import DeepgramSTT

            key = settings.deepgram.api_key
            if key is None:
                raise ValueError("DEEPGRAM_API_KEY is required when STT_PROVIDER=deepgram")
            return DeepgramSTT(
                api_key=key.get_secret_value(),
                model=cfg.deepgram_model,
                language=cfg.language,
            )

    raise ValueError(f"Unknown STT provider: {cfg.provider}")
