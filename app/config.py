import os
from enum import StrEnum

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# Audio format the client (browser VAD) sends to /talk: PCM16, mono.
STT_SAMPLE_RATE = 16_000

# Which .env file to load. Tests set MASCOT_ENV_FILE="" so the real .env (with keys) is never read.
ENV_FILE = os.getenv("MASCOT_ENV_FILE", ".env") or None


class STTProvider(StrEnum):
    FASTER_WHISPER = "faster_whisper"
    VOSK = "vosk"


class STTSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ENV_FILE, extra="ignore")

    provider: str = Field(default="faster_whisper", alias="stt_provider")
    language: str = "en"

    # Partials for batch providers (re-transcribe the growing buffer). Streaming providers ignore these.
    partials: bool = False
    partial_interval_ms: int = 700  # new audio needed between partial runs
    partial_min_audio_ms: int = 500  # no partial before this much audio (avoids hallucinations)

    whisper_model: str = "large-v3-turbo"  # tiny | base | small | medium | large-v3 ...
    whisper_device: str = "auto"  # auto | cpu | cuda
    whisper_compute_type: str = "default"  # default | int8 | float16 ...
    whisper_download_root: str = "models/whisper"
    # true = load only from download_root, no Hugging Face requests (model must be downloaded once)
    whisper_local_only: bool = False
    whisper_vad_filter: bool = True  # STT_WHISPER_VAD_FILTER: cut non-speech before decoding
    whisper_beam_size: int = 5  # final transcript only (partials always use 1); 1 = fastest
    whisper_cpu_threads: int = 0  # 0 = faster-whisper default (4); try your physical core count
    # Text Whisper conditions on: steers short clips ("Hello" -> not "Hulu"). Empty = no prompt.
    whisper_initial_prompt: str = "Hi! Hello, how are you?"

    # STT_DROP_HALLUCINATIONS: ignore final transcripts like "Thank you." that STT invents on noise
    drop_hallucinations: bool = True

    vosk_model_path: str = "models/vosk-model-small-en-us-0.15"


class LLMSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ENV_FILE, extra="ignore")

    provider: str = Field(default="openrouter", alias="llm_provider")  # LLM_PROVIDER
    echo_delay_ms: int = 50  # LLM_ECHO_DELAY_MS: pause between streamed words in echo mode


class OpenRouterSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ENV_FILE, extra="ignore")

    text_model: str = Field(default="deepseek/deepseek-v4.1-flash", alias="text_model") # OPENROUTER_TEXT_MODEL
    openrouter_api_key: SecretStr | None = Field(default=None, alias="openrouter_api_key")  # OPENROUTER_API_KEY (required when LLM_PROVIDER=openrouter)
    # latency = fastest first token (best for live talk) | throughput | price | unset = default
    provider_sort: str | None = Field(default=None, alias="openrouter_provider_sort")


class QdrantSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ENV_FILE, extra="ignore")

    host: str = "localhost"  # QDRANT_HOST
    api_key: SecretStr | None = None  # QDRANT_API_KEY (not needed for local Qdrant)


class Settings(BaseSettings):
    """Read from environment variables / .env (case-insensitive).

    Nested groups use `<GROUP>_<FIELD>`, split on the first underscore only:
      STT_PROVIDER=vosk            -> settings.stt.provider
      STT_WHISPER_MODEL=base       -> settings.stt.whisper_model
      LLM_PROVIDER=echo            -> settings.llm.provider
      OPENROUTER_API_KEY=...       -> settings.openrouter.api_key
      QDRANT_HOST=...              -> settings.qdrant.host
    """

    stt: STTSettings = Field(default_factory=STTSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    openrouter: OpenRouterSettings = Field(default_factory=OpenRouterSettings)
    qdrant: QdrantSettings = Field(default_factory=QdrantSettings)


settings = Settings()
