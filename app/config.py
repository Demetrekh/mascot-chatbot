from enum import StrEnum

from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# Audio format the client (browser VAD) sends to /talk: PCM16, mono.
STT_SAMPLE_RATE = 16_000


class STTProvider(StrEnum):
    FASTER_WHISPER = "faster_whisper"  # buffers the utterance, transcribes on speech_end
    VOSK = "vosk"  # true streaming, partial transcripts while the user speaks

class OpenRouterSettings(BaseSettings):
    api_key: SecretStr = Field(alias="openrouter_api_key")

class QdrantSettings(BaseSettings):
    host: str = Field(alias="qdrant_host")
    api_key: str = Field(alias="qdrant_api_key")

class STTSettings(BaseModel):
    provider: STTProvider = STTProvider.FASTER_WHISPER
    language: str = "en"

    whisper_model: str = "small"  # tiny | base | small | medium | large-v3 ...
    whisper_device: str = "auto"  # auto | cpu | cuda
    whisper_compute_type: str = "default"  # default | int8 | float16 ...
    whisper_download_root: str = "models/whisper"

    vosk_model_path: str = "models/vosk-model-small-en-us-0.15"


class Settings(BaseSettings):
    """Read from environment variables / .env (case-insensitive).

    Nested groups use `<GROUP>_<FIELD>`, split on the first underscore only:
      STT_PROVIDER=vosk            -> settings.stt.provider
      STT_WHISPER_MODEL=base       -> settings.stt.whisper_model
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_nested_delimiter="_",
        env_nested_max_split=1,
        extra="ignore",
    )

    stt: STTSettings = Field(default_factory=STTSettings)

    openrouter: OpenRouterSettings = Field(default_factory=OpenRouterSettings)

    qdrant: QdrantSettings = Field(default_factory=QdrantSettings)


settings = Settings()
