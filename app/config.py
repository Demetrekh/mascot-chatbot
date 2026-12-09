import os
from enum import StrEnum

from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# Audio format the client (browser VAD) sends to /talk: PCM16, mono.
STT_SAMPLE_RATE = 16_000

# Which .env file to load. Tests set MASCOT_ENV_FILE="" so the real .env (with keys) is never read.
ENV_FILE = os.getenv("MASCOT_ENV_FILE", ".env") or None


class STTProvider(StrEnum):
    FASTER_WHISPER = "faster_whisper"  # batch: transcribes on speech_end (optional partials)
    VOSK = "vosk"  # true streaming, partial transcripts while the user speaks
    OPENROUTER = "openrouter"


class STTSettings(BaseModel):
    provider: STTProvider = STTProvider.FASTER_WHISPER
    language: str = ""

    # Partials for batch providers (re-transcribe the growing buffer). Streaming providers ignore these.
    partials: bool = False
    partial_interval_ms: int = 700  # new audio needed between partial runs
    partial_min_audio_ms: int = 500  # no partial before this much audio (avoids hallucinations)

    whisper_model: str = "small"  # tiny | base | small | medium | large-v3 ...
    whisper_device: str = "auto"  # auto | cpu | cuda
    whisper_compute_type: str = "default"  # default | int8 | float16 ...
    whisper_download_root: str = "models/whisper"

    vosk_model_path: str = "models/vosk-model-small-en-us-0.15"
    openrouter_stt_model: str = "openai/whisper-large-v3-turbo"


class LLMProvider(StrEnum):
    OPENROUTER = "openrouter"  # real agent (network, costs money)
    ECHO = "echo"  # offline test stand-in: streams back "You said: ...", no network


class LLMSettings(BaseModel):
    provider: LLMProvider = LLMProvider.OPENROUTER  # LLM_PROVIDER
    echo_delay_ms: int = 50  # LLM_ECHO_DELAY_MS: pause between streamed words in echo mode


class TTSProvider(StrEnum):
    OPENROUTER = "openrouter"

class TTSSettings(BaseModel):
    provider: TTSProvider = TTSProvider.OPENROUTER
    model: str = "google/gemini-3.8-flash-lite-tts"
    voice: str = "Kore"

class OpenRouterSettings(BaseModel):
    text_model: str = "deepseek/deepseek-v4.1-flash"  # OPENROUTER_TEXT_MODEL
    api_key: SecretStr | None = None  # OPENROUTER_API_KEY (required when LLM_PROVIDER=openrouter)


class QdrantSettings(BaseModel):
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

    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_nested_delimiter="_",
        env_nested_max_split=1,
        extra="ignore",
    )

    stt: STTSettings = Field(default_factory=STTSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    tts: TTSSettings = Field(default_factory=TTSSettings)
    openrouter: OpenRouterSettings = Field(default_factory=OpenRouterSettings)
    qdrant: QdrantSettings = Field(default_factory=QdrantSettings)


settings = Settings()
