from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Audio format the client (browser VAD) sends to /talk: PCM16, mono.
STT_SAMPLE_RATE = 16_000


class STTProvider(BaseSettings):
    stt_provider: str = Field(alias="stt_provider")
    # FASTER_WHISPER = "faster_whisper"  buffers the utterance, transcribes on speech_end
    # VOSK = "vosk"  true streaming, partial transcripts while the user speaks


class Settings(BaseSettings):
    """Values come from environment variables / .env (case-insensitive), e.g. STT_PROVIDER=vosk."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    stt_provider: STTProvider = Field(default_factory=STTProvider)
    stt_language: str = "en"

    whisper_model: str = "small"  # tiny | base | small | medium | large-v3 ...
    whisper_device: str = "auto"  # auto | cpu | cuda
    whisper_compute_type: str = "default"  # default | int8 | float16 ...
    whisper_download_root: str = "models/whisper"

    vosk_model_path: str = "models/vosk-model-small-en-us-0.15"


settings = Settings()
