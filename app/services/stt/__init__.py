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
                vad_filter=cfg.whisper_vad_filter,
                local_only=cfg.whisper_local_only,
                beam_size=cfg.whisper_beam_size,
                cpu_threads=cfg.whisper_cpu_threads,
                initial_prompt=cfg.whisper_initial_prompt,
            )
        case STTProvider.VOSK:
            from app.services.stt.vosk_stt import VoskSTT

            return VoskSTT(model_path=cfg.vosk_model_path, sample_rate=STT_SAMPLE_RATE)
    raise ValueError(f"Unknown STT provider: {cfg.provider}")
