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
    DEEPGRAM = "deepgram"  # true streaming via WebSocket (Nova-2)


class STTSettings(BaseModel):
    provider: STTProvider = STTProvider.FASTER_WHISPER
    language: str = ""  # STT_LANGUAGE: "" = auto-detect (slower, can pick the wrong language)
    audio_filter: bool = True  # STT_AUDIO_FILTER: False = skip server-side noise gate / is_speech / reduce_noise
    # STT_FINISH_TIMEOUT_S: give up on a final transcript after this long (then the speculative
    # reply is kept if there is one, else the turn ends with an error). Measured tail: ~9 s.
    finish_timeout_s: float = 6.0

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
    deepgram_model: str = "nova-3"


class LLMProvider(StrEnum):
    OPENROUTER = "openrouter"  # real agent (network, costs money)
    ECHO = "echo"  # offline test stand-in: streams back "You said: ...", no network


class LLMSettings(BaseModel):
    provider: LLMProvider = LLMProvider.OPENROUTER  # LLM_PROVIDER
    echo_delay_ms: int = 50  # LLM_ECHO_DELAY_MS: pause between streamed words in echo mode


class TTSProvider(StrEnum):
    OPENROUTER = "openrouter"  # cloud; ~2 s per request, whole clip at once (measured)
    KOKORO = "kokoro"  # local (82M model, CPU ok); model downloads from Hugging Face on first start
    DEEPGRAM = "deepgram"  # cloud (Aura); streams audio as it is generated; uses DEEPGRAM_API_KEY\
    CARTESIA= "cartesia"


class TTSSettings(BaseModel):
    provider: TTSProvider = TTSProvider.OPENROUTER  # TTS_PROVIDER
    model: str = "google/gemini-3.8-flash-lite-tts"  # OpenRouter only
    voice: str = "Kore"  # OpenRouter only

    kokoro_voice: str = "af_heart"  # TTS_KOKORO_VOICE (see hexgrad/Kokoro-82M voices/)
    kokoro_lang: str = "a"  # TTS_KOKORO_LANG: a = American English, b = British English
    kokoro_speed: float = 1.0
    kokoro_device: str = ""  # "" = cuda if available else cpu

    cartesia_model: str = "sonic-3"
    cartesia_voice: str = ""
    cartesia_language: str = ""

    deepgram_model: str = (
        "aura-2-aurora-en"  # TTS_DEEPGRAM_MODEL (voice + language, e.g. aura-2-apollo-en)
    )


class DeepgramSettings(BaseModel):
    api_key: SecretStr | None = None  # DEEPGRAM_API_KEY (required for Deepgram STT or TTS)


class CartesiaSettings(BaseModel):
    api_key: SecretStr | None = None


class OpenRouterSettings(BaseModel):
    text_model: str = "deepseek/deepseek-v4.1-flash"  # OPENROUTER_TEXT_MODEL
    api_key: SecretStr | None = None  # OPENROUTER_API_KEY (required when LLM_PROVIDER=openrouter)
    # Latency: hidden reasoning delays the first spoken token, so it is off by default.
    # OPENROUTER_REASONING_EFFORT: none | minimal | low | medium | high; "" = model default.
    reasoning_effort: str = "none"
    # OPENROUTER_PROVIDER_SORT: route to the provider with the lowest latency | throughput | price;
    # "" = OpenRouter's default routing.
    provider_sort: str = "latency"


class QdrantSettings(BaseModel):
    url: str = "localhost"  # QDRANT_HOST
    api_key: SecretStr | None = None  # QDRANT_API_KEY (not needed for local Qdrant)
    collection: str = "aimascot_gemini_embedding_2"
    top_k: int = 3
    embedding_model: str = "google/gemini-embedding-2"

class GeminiSettings(BaseModel):
    api_key: SecretStr | None = None  # GOOGLE_API_KEY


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
    deepgram: DeepgramSettings = Field(default_factory=DeepgramSettings)
    openrouter: OpenRouterSettings = Field(default_factory=OpenRouterSettings)
    qdrant: QdrantSettings = Field(default_factory=QdrantSettings)
    cartesia: CartesiaSettings = Field(default_factory=CartesiaSettings)
    gemini: GeminiSettings = Field(default_factory=GeminiSettings)

settings = Settings()
