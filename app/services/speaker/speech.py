"""Keep only the speech in an utterance before making a voiceprint.

Utterances contain silence, pre-roll and background noise around the words; mixed into the
voiceprint, they make the same person look less similar to themselves. Silero VAD (the copy that
ships with faster-whisper, ONNX, already installed) finds the speech parts.
"""

import numpy as np
from faster_whisper.vad import VadOptions, get_speech_timestamps

from app.config import STT_SAMPLE_RATE

_OPTIONS = VadOptions(
    threshold=0.5,
    min_speech_duration_ms=100,
    min_silence_duration_ms=150,  # cut pauses between words too
    speech_pad_ms=30,
)


def speech_only(pcm: bytes) -> bytes:
    """The speech parts of PCM16 16 kHz mono audio, joined; b"" if there is no speech."""
    samples = np.frombuffer(pcm[: len(pcm) // 2 * 2], dtype=np.int16)
    if samples.size == 0:
        return b""
    audio = samples.astype(np.float32) / 32768.0
    segments = get_speech_timestamps(audio, _OPTIONS, sampling_rate=STT_SAMPLE_RATE)
    return b"".join(samples[s["start"] : s["end"]].tobytes() for s in segments)
