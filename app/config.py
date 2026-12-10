import os
from encodings import aliases
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# Audio format the client (browser VAD) sends to /talk: PCM16, mono.
STT_SAMPLE_RATE = 16_000

# Which .env file to load. Tests set MASCOT_ENV_FILE="" so the real .env (with keys) is never read.
ENV_FILE = os.getenv("MASCOT_ENV_FILE", ".env") or None


class STTProvider(StrEnum):
    FASTER_WHISPER = "faster_whisper"  # batch: transcribes on speech_end (optional partials)
    VOSK = "vosk"  # true streaming, partial transcripts while the user speaks
    # Vosk for live partials/turn checks + a batch model for the final text (STT_HYBRID_FINAL)
    HYBRID = "hybrid"
    PARAKEET = "parakeet"  # batch: NVIDIA Parakeet TDT via onnx-asr (fast + accurate on CPU)
    OPENROUTER = "openrouter"  # batch, hosted: STT_OPENROUTER_MODEL; uses OPENROUTER_API_KEY


class STTSettings(BaseModel):
    provider: STTProvider = STTProvider.FASTER_WHISPER
    # STT_LANGUAGE: default for connections that don't choose one (the frontend can, per
    # connection). A code from LANGUAGE_NAMES (app/services/llm/agent.py) or "auto": Whisper
    # detects the language and the bot replies in it. Parakeet and Vosk are English only.
    language: str = "en"

    # Partials for batch providers (re-transcribe the growing buffer). Streaming providers ignore these.
    partials: bool = False
    partial_interval_ms: int = 700  # new audio needed between partial runs
    partial_min_audio_ms: int = 500  # no partial before this much audio (avoids hallucinations)

    whisper_model: str = "small"  # tiny | base | small | medium | large-v3 ...
    whisper_device: str = "auto"  # auto | cpu | cuda
    # STT_WHISPER_COMPUTE_TYPE: auto = fastest type for the device (int8 on CPU, ~2-4x faster
    # than float32 "default"). Other: int8 | int8_float16 | float16 | float32 | default
    whisper_compute_type: str = "auto"
    whisper_beam_size: int = 1  # STT_WHISPER_BEAM_SIZE: final transcript; 1 = fastest, 5 = slower
    whisper_cpu_threads: int = 0  # STT_WHISPER_CPU_THREADS: 0 = default (4); try physical cores
    whisper_download_root: str = "models/whisper"
    whisper_vad_filter: bool = True  # STT_WHISPER_VAD_FILTER: cut non-speech before decoding

    # STT_DROP_HALLUCINATIONS: ignore final transcripts like "Thank you." that STT invents on noise
    drop_hallucinations: bool = True

    vosk_model_path: str = "models/vosk-model-small-en-us-0.15"

    # STT_HYBRID_FINAL: final-text model for hybrid: whisper | parakeet | openrouter
    hybrid_final: str = "whisper"

    # Hosted STT via OpenRouter (STT_PROVIDER=openrouter or STT_HYBRID_FINAL=openrouter)
    openrouter_model: str = "openai/whisper-large-v3-turbo"  # STT_OPENROUTER_MODEL
    # STT_OPENROUTER_LANGUAGE_MODELS: other models for some languages (turbo is weak on rare ones),
    # as JSON: {"ka": "openai/whisper-large-v3"}. Compare first with scripts/bench_stt.py.
    openrouter_language_models: dict[str, str] = {}
    # STT_OPENROUTER_PROVIDER: e.g. groq (honours the context prompt); empty = OpenRouter's choice
    openrouter_provider: str = ""
    # STT_OPENROUTER_TIMEOUT_S: a few seconds of audio normally take ~1 s; after this the
    # fallback takes over (keep it short, the user is waiting)
    openrouter_timeout_s: float = 5.0
    # STT_OPENROUTER_FALLBACK: local model used when OpenRouter fails: parakeet | whisper | none
    openrouter_fallback: str = "parakeet"
    openrouter_fallback_cooldown_s: float = 30.0  # STT_OPENROUTER_FALLBACK_COOLDOWN_S

    parakeet_model: str = "nemo-parakeet-tdt-0.6b-v2"  # STT_PARAKEET_MODEL (v2 = English only)
    parakeet_quantization: str = "int8"  # STT_PARAKEET_QUANTIZATION: int8 (CPU) | empty = fp32
    # STT_PARAKEET_PATH: downloaded here on first start; loaded from here afterwards. If a download
    # was interrupted, delete this folder so it downloads again.
    parakeet_path: str = "models/parakeet-tdt-0.6b-v2"
    parakeet_cpu_threads: int = 0  # STT_PARAKEET_CPU_THREADS: 0 = onnxruntime default

    # STT_SAVE_AUDIO: save each utterance as WAV + a .txt with what STT heard, for benchmarks
    # (scripts/bench_stt.py). Correct the .txt to what you actually said.
    save_audio: bool = False
    save_audio_dir: str = "recordings"


class LLMProvider(StrEnum):
    OPENROUTER = "openrouter"  # real agent (network, costs money)
    ECHO = "echo"  # offline test stand-in: streams back "You said: ...", no network


class LLMSettings(BaseModel):
    provider: LLMProvider = LLMProvider.OPENROUTER  # LLM_PROVIDER
    echo_delay_ms: int = 50  # LLM_ECHO_DELAY_MS: pause between streamed words in echo mode


class OpenRouterSettings(BaseModel):
    text_model: str = "deepseek/deepseek-v4.1-flash"  # OPENROUTER_TEXT_MODEL
    api_key: SecretStr | None = None  # OPENROUTER_API_KEY (required when LLM_PROVIDER=openrouter)
    # OPENROUTER_PROVIDER_SORT: latency | throughput | price; empty = OpenRouter's default routing
    provider_sort: str | None = None
    # OPENROUTER_REASONING_EFFORT: none = no "thinking" before the first token (fastest).
    # minimal | low | medium | high | xhigh; empty = the model's default
    reasoning_effort: str = "none"


class TurnSettings(BaseModel):
    # TURN_DETECTOR: while the user speaks, an LLM decides whether the sentence is complete,
    # so the reply can start before the VAD's speech_end.
    detector: bool = False
    window_ms: int = 2000  # TURN_WINDOW_MS: audio per window; checked after each window
    model: str = ""  # TURN_MODEL: OpenRouter model for the detector; empty = OPENROUTER_TEXT_MODEL
    # TURN_HOLD_MS: after speech_end the reply starts at once, but if the detector finds the
    # sentence incomplete ("can you tell me"), the reply is shown only after this much silence;
    # if the user continues meanwhile, both parts are answered as one. 0 = off.
    hold_ms: int = 1200
    # TURN_TRAILING_HOLD_MS: longer hold when the transcript ends with "..." (Whisper writes that
    # when the speaker trails off mid-sentence: they are very likely to continue)
    trailing_hold_ms: int = 2500


class SpeakerSettings(BaseModel):
    # SPEAKER_LOCK: remember the voice of whoever speaks first (automatic enrollment) and ignore
    # utterances from other voices (people talking nearby). Reset from the frontend.
    lock: bool = False
    # SPEAKER_THRESHOLD: voice similarity (cosine, -1..1) needed to count as the user. Each
    # utterance logs its score: raise it if other people get through, lower it if you get
    # ignored. Typical: same person ~0.5-0.8, different people ~0.0-0.3.
    threshold: float = 0.4
    # Durations count speech only (silence and noise around the words are cut away first).
    # SPEAKER_MIN_AUDIO_MS: shorter utterances ("yes", "no") give unreliable voiceprints: they
    # are always let through (and not used for enrollment).
    min_audio_ms: int = 500
    # SPEAKER_ENROLL_MIN_MS: the first real (non-noise) utterance with at least this much speech
    # becomes the user's voice; also the minimum for refining it later.
    enroll_min_ms: int = 700
    # SPEAKER_ENROLL_TOTAL_MS: until this much of the user's speech is collected, every matching
    # utterance refines the voiceprint (a weak first "Hello" improves quickly).
    enroll_total_ms: int = 3000
    # SPEAKER_MODEL_URL: speaker-embedding model for sherpa-onnx (which also computes its audio
    # features). Default: 3D-Speaker CAM++ trained on VoxCeleb (English, ~30 MB). Other models
    # from the same sherpa-onnx release ("speaker-recongition-models") work too, e.g. WeSpeaker.
    model_url: str = (
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/"
        "3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx"
    )
    model_dir: str = "models/speaker"  # SPEAKER_MODEL_DIR: downloaded here on first start
    threads: int = 1  # SPEAKER_THREADS: one utterance takes a few ms; keep CPU for STT


class QdrantSettings(BaseModel):
    host: str = "localhost"  # QDRANT_HOST: host name or full https://... address
    api_key: SecretStr | None = None  # QDRANT_API_KEY (not needed for local Qdrant)
    collection: str = "aimascot_gemini_embedding_2"  # QDRANT_COLLECTION
    # QDRANT_VECTOR_NAME: which of the collection's named vectors to search; empty = unnamed
    vector_name: str = "dense"


class GeminiSettings(BaseModel):
    api_key: SecretStr | None = SecretStr(
        Field(alias="gemini_api_key")
    )  # GEMINI_API_KEY (embeddings for document search)


class LogSettings(BaseModel):
    # LOG_LEVEL: DEBUG adds details: each transcription, turn checks, model settings
    level: Annotated[Literal["DEBUG", "INFO", "WARNING", "ERROR"], BeforeValidator(str.upper)] = (
        "INFO"
    )
    color: Literal["auto", "always", "never"] = "auto"  # LOG_COLOR: auto = not into files
    # LOG_TEXT: show what users and the bot say. Set false when real users connect.
    text: bool = True


class Settings(BaseSettings):
    """Read from environment variables / .env (case-insensitive).

    Nested groups use `<GROUP>_<FIELD>`, split on the first underscore only:
      STT_PROVIDER=vosk            -> settings.stt.provider
      STT_WHISPER_MODEL=base       -> settings.stt.whisper_model
      LLM_PROVIDER=echo            -> settings.llm.provider
      TURN_DETECTOR=true           -> settings.turn.detector
      OPENROUTER_API_KEY=...       -> settings.openrouter.api_key
      QDRANT_HOST=...              -> settings.qdrant.host
      GEMINI_API_KEY=...           -> settings.gemini.api_key
      LOG_LEVEL=DEBUG              -> settings.log.level
    """

    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_nested_delimiter="_",
        env_nested_max_split=1,
        extra="ignore",
    )

    stt: STTSettings = Field(default_factory=STTSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    openrouter: OpenRouterSettings = Field(default_factory=OpenRouterSettings)
    turn: TurnSettings = Field(default_factory=TurnSettings)
    speaker: SpeakerSettings = Field(default_factory=SpeakerSettings)
    qdrant: QdrantSettings = Field(default_factory=QdrantSettings)
    gemini: GeminiSettings = Field(default_factory=GeminiSettings)
    log: LogSettings = Field(default_factory=LogSettings)


settings = Settings()
