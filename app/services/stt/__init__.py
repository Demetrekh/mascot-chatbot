from functools import lru_cache

from app.config import STT_SAMPLE_RATE, STTProvider, STTSettings, settings
from app.services.stt.base import STT, BatchSTT, PartialConfig, STTSession

__all__ = ["STT", "BatchSTT", "PartialConfig", "STTSession", "get_stt"]


@lru_cache
def get_stt() -> STT:
    """Return the configured STT provider (loaded once). Imports are lazy so unused providers
    don't need their packages or models."""
    cfg = settings.stt
    match cfg.provider:
        case STTProvider.FASTER_WHISPER:
            partials = (
                PartialConfig(
                    interval_ms=cfg.partial_interval_ms, min_audio_ms=cfg.partial_min_audio_ms
                )
                if cfg.partials
                else None
            )
            return _whisper(cfg, partials)
        case STTProvider.VOSK:
            return _vosk(cfg)
        case STTProvider.PARAKEET:
            return _parakeet(cfg)
        case STTProvider.OPENROUTER:
            return _openrouter(cfg)
        case STTProvider.HYBRID:
            from app.services.stt.hybrid_stt import HybridSTT

            match cfg.hybrid_final:
                case "parakeet":
                    final = _parakeet(cfg)
                case "whisper":
                    final = _whisper(cfg, partials=None)
                case "openrouter":
                    final = _openrouter(cfg)
                case other:
                    raise ValueError(
                        f"Unknown STT_HYBRID_FINAL: {other!r} (whisper | parakeet | openrouter)"
                    )
            return HybridSTT(live=_vosk(cfg), final=final)
    raise ValueError(f"Unknown STT provider: {cfg.provider}")


def _openrouter(cfg: STTSettings, with_fallback: bool = True) -> BatchSTT:
    """OpenRouter STT, wrapped with a local fallback model (STT_OPENROUTER_FALLBACK)."""
    from app.services.stt.openrouter_stt import OpenRouterSTT, parse_language_models

    key = settings.openrouter.api_key
    if key is None:
        raise ValueError("OPENROUTER_API_KEY is not set (required for OpenRouter STT)")
    hosted = OpenRouterSTT(
        api_key=key.get_secret_value(),
        model=cfg.openrouter_model,
        language=cfg.language,
        provider=cfg.openrouter_provider,
        timeout_s=cfg.openrouter_timeout_s,
        language_models=parse_language_models(cfg.openrouter_language_models),
    )
    if not with_fallback:
        return hosted
    match cfg.openrouter_fallback:
        case "parakeet":
            fallback = _parakeet(cfg)
        case "whisper":
            fallback = _whisper(cfg, partials=None)
        case "none" | "":
            return hosted
        case other:
            raise ValueError(f"Unknown STT_OPENROUTER_FALLBACK: {other!r} (parakeet|whisper|none)")
    from app.services.stt.fallback_stt import FallbackSTT

    return FallbackSTT(hosted, fallback, cooldown_s=cfg.openrouter_fallback_cooldown_s)


def _parakeet(cfg: STTSettings) -> BatchSTT:
    from app.services.stt.parakeet_stt import ParakeetSTT

    return ParakeetSTT(
        model=cfg.parakeet_model,
        path=cfg.parakeet_path,
        quantization=cfg.parakeet_quantization,
        cpu_threads=cfg.parakeet_cpu_threads,
    )


def _whisper(cfg: STTSettings, partials: PartialConfig | None) -> BatchSTT:
    from app.services.stt.whisper_stt import FasterWhisperSTT

    return FasterWhisperSTT(
        model_size=cfg.whisper_model,
        device=cfg.whisper_device,
        compute_type=cfg.whisper_compute_type,
        language=cfg.language,
        download_root=cfg.whisper_download_root,
        partials=partials,
        vad_filter=cfg.whisper_vad_filter,
        beam_size=cfg.whisper_beam_size,
        cpu_threads=cfg.whisper_cpu_threads,
    )


def _vosk(cfg: STTSettings) -> STT:
    from app.services.stt.vosk_stt import VoskSTT

    return VoskSTT(model_path=cfg.vosk_model_path, sample_rate=STT_SAMPLE_RATE)
