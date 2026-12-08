import os
from enum import StrEnum

from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# Audio format the client (browser VAD) sends to /talk: PCM16, mono.
STT_SAMPLE_RATE = 16_000

# Which .env file to load. Tests set MASCOT_ENV_FILE="" so the real .env (with keys) is never read.
ENV_FILE = os.getenv("MASCOT_ENV_FILE", ".env") or None


def _group(prefix: str) -> SettingsConfigDict:
    """Each settings group reads env vars / .env named `<PREFIX><FIELD>` (case-insensitive)."""
    return SettingsConfigDict(env_prefix=prefix, env_file=ENV_FILE, extra="ignore")


class STTProvider(StrEnum):
    FASTER_WHISPER = "faster_whisper"  # batch: transcribes on speech_end (optional partials)
    VOSK = "vosk"  # true streaming, partial transcripts while the user speaks


class LLMProvider(StrEnum):
    OPENROUTER = "openrouter"  # real agent (network, costs money)
    ECHO = "echo"  # offline test stand-in: streams back "You said: ...", no network


class STTSettings(BaseSettings):
    model_config = _group("STT_")

    provider: STTProvider = STTProvider.FASTER_WHISPER  # STT_PROVIDER
    language: str = "en"  # STT_LANGUAGE

    # Partials for batch providers (re-transcribe the growing buffer). Streaming providers ignore these.
    partials: bool = False  # STT_PARTIALS
    partial_interval_ms: int = 700  # STT_PARTIAL_INTERVAL_MS: new audio needed between runs
    partial_min_audio_ms: int = 500  # STT_PARTIAL_MIN_AUDIO_MS: avoids hallucinations

    whisper_model: str = "small"  # STT_WHISPER_MODEL: tiny | base | small | medium | large-v3
    whisper_device: str = "auto"  # STT_WHISPER_DEVICE: auto | cpu | cuda
    whisper_compute_type: str = "default"  # STT_WHISPER_COMPUTE_TYPE: default | int8 | float16
    whisper_download_root: str = "models/whisper"  # STT_WHISPER_DOWNLOAD_ROOT
    whisper_vad_filter: bool = True  # STT_WHISPER_VAD_FILTER: cut non-speech before decoding

    # STT_DROP_HALLUCINATIONS: ignore final transcripts like "Thank you." that STT invents on noise
    drop_hallucinations: bool = True

    vosk_model_path: str = "models/vosk-model-small-en-us-0.15"  # STT_VOSK_MODEL_PATH


class LLMSettings(BaseSettings):
    model_config = _group("LLM_")

    provider: LLMProvider = LLMProvider.OPENROUTER  # LLM_PROVIDER
    echo_delay_ms: int = 50  # LLM_ECHO_DELAY_MS: pause between streamed words in echo mode


class OpenRouterSettings(BaseSettings):
    model_config = _group("OPENROUTER_")

    text_model: str = "deepseek/deepseek-v4.1-flash"  # OPENROUTER_TEXT_MODEL
    api_key: SecretStr | None = None  # OPENROUTER_API_KEY (required when LLM_PROVIDER=openrouter)
    # OPENROUTER_PROVIDER_SORT: route to the fastest/cheapest provider of the model.
    # latency = fastest first token (best for live talk) | throughput | price | unset = default
    provider_sort: str | None = None


class QdrantSettings(BaseSettings):
    model_config = _group("QDRANT_")

    host: str = "localhost"  # QDRANT_HOST
    api_key: SecretStr | None = None  # QDRANT_API_KEY (not needed for local Qdrant)


class Settings(BaseModel):
    """Groups the settings; each group loads its own `<GROUP>_*` variables from env / .env."""

    stt: STTSettings = Field(default_factory=STTSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    openrouter: OpenRouterSettings = Field(default_factory=OpenRouterSettings)
    qdrant: QdrantSettings = Field(default_factory=QdrantSettings)


settings = Settings()
